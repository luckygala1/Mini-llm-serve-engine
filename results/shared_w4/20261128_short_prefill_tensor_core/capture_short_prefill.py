"""Collect warmed 49- and 97-token Prefill timelines in one model process."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.ops.int4_linear import Int4Linear, gemm_kernel_for_rows
from mini_llm.sampling_params import SamplingParams
from shared_w4 import load_linears_and_dense
from workload import CONFIG_SHA, MODEL_SHA, verified_inputs


@torch.inference_mode()
def main(args):
    model_file, _ = verified_inputs(args.model, args.prompt_artifact)
    config = Qwen35Config.from_path(args.model)
    with torch.device("meta"):
        model = Qwen35ForCausalLM(config, GraphPagedAttentionBackend())
    loaded = load_linears_and_dense(
        model, model_file, "cuda", expected_linears=496,
        linear_backend="cuda", gemm_backend="ordered_prefill_gdn_ab",
    )
    assert loaded == dict(packed_linears=496, dense_parameters=355, consumed_tensor_keys=1843)
    for module in model.modules():
        if isinstance(module, MLP):
            module.prepare_stacked_gate_up()
            module.fuse_gate_up = True
        if isinstance(module, GatedDeltaNet):
            module.fuse_decode_conv = True
        if isinstance(module, RMSNorm):
            module.fuse_decode_norm = module.fuse_gdn_norm = True

    engine = assemble_hybrid_engine(model, config, max_num_batched_tokens=128)
    params = SamplingParams(temperature=0)
    with np.load(args.corpus, allow_pickle=False) as corpus:
        prompts = {
            "math49": corpus["math"].reshape(-1)[128:177].tolist(),
            "wiki97": corpus["wikitext2"].reshape(-1)[512:609].tolist(),
        }
    assert list(map(len, prompts.values())) == [49, 97]

    def prefill(seq_id, prompt):
        seq = Sequence(seq_id, "profile prefill", prompt.copy(), max_new_tokens=1)
        engine.add_request(seq)
        engine.step(params)
        torch.cuda.synchronize()
        runner = engine.model_runner
        assert seq.is_finished and len(seq.output_token_ids) == 1
        assert not (seq.block_table or runner.gdn_states.seq_to_slot
                    or engine.scheduler.block_manager.used_block_ids)
        return seq.output_token_ids[0]

    expected = {name: prefill(i, prompt) for i, (name, prompt) in enumerate(prompts.items())}
    observed = {}
    active_prompt = None

    def enter(name, module, inputs):
        rows = inputs[0].numel() // module.in_features
        backend = (gemm_kernel_for_rows(module.gemm_backend, rows)
                   if isinstance(module, Int4Linear) else "dense")
        label = f"projection/{active_prompt}/{name}/{backend}"
        observed[label] = dict(rows=rows, n=module.out_features, k=module.in_features)
        torch.cuda.nvtx.range_push(label)

    def leave(*_):
        torch.cuda.nvtx.range_pop()

    handles = []
    for name, module in model.named_modules():
        if isinstance(module, (Int4Linear, torch.nn.Linear)):
            handles.append(module.register_forward_pre_hook(
                lambda module, inputs, name=name: enter(name, module, inputs)))
            handles.append(module.register_forward_hook(leave))
    torch.cuda.cudart().cudaProfilerStart()
    try:
        for i, (name, prompt) in enumerate(prompts.items(), start=2):
            active_prompt = name
            with torch.cuda.nvtx.range(f"prefill/{name}"):
                assert prefill(i, prompt) == expected[name]
    finally:
        torch.cuda.cudart().cudaProfilerStop()
        for handle in handles:
            handle.remove()
    assert len(observed) == 2 * 497
    assert all(not m.reference_calls for m in model.modules() if isinstance(m, Int4Linear))
    Path("manifest.json").write_text(json.dumps(dict(
        model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA,
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
        prompts=prompts, tokens=expected, projections=observed,
    ), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("model", "prompt-artifact", "corpus"):
        parser.add_argument("--" + flag, type=Path, required=True)
    main(parser.parse_args())
