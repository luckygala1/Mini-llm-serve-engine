"""Warmed GPU trace or matched real-context logits for short Prefill MLP."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.ops.int4_linear import Int4Linear, gemm_kernel_for_rows
from mini_llm.sampling_params import SamplingParams
from shared_w4 import load_linears_and_dense
from workload import CONFIG_SHA, MODEL_SHA, sha256, verified_inputs
from unpack import unpack


class Experiment:
    def __init__(self, args):
        weights, _ = verified_inputs(args.model, args.prompt_artifact)
        self.cfg = Qwen35Config.from_path(args.model)
        with torch.device("meta"):
            self.model = Qwen35ForCausalLM(self.cfg, GraphPagedAttentionBackend())
        loaded = load_linears_and_dense(
            self.model, weights, "cuda", expected_linears=496,
            linear_backend="cuda", gemm_backend="ordered_prefill_gdn_ab",
        )
        assert loaded == dict(packed_linears=496, dense_parameters=355, consumed_tensor_keys=1843)
        self.targets = set()
        for module in self.model.modules():
            if isinstance(module, MLP):
                module.prepare_stacked_gate_up()
                module.fuse_gate_up = True
                self.targets.update((module.gate_proj, module.up_proj, module.down_proj))
            if isinstance(module, GatedDeltaNet):
                module.fuse_decode_conv = True
            if isinstance(module, RMSNorm):
                module.fuse_decode_norm = module.fuse_gdn_norm = True
        assert len(self.targets) == 192 and all(isinstance(m, Int4Linear) for m in self.targets)
        for layer in self.targets:
            original = layer.forward
            layer.forward = lambda x, layer=layer, original=original, **kwargs: self.forward(
                layer, original, x, **kwargs)
        self.enabled = False
        self.applied = 0
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        self.engine = assemble_hybrid_engine(self.model, self.cfg, max_num_batched_tokens=128)
        self.params = SamplingParams(temperature=0)
        self.seq_id = 0
        self.report = dict(model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA,
            corpus_sha256=sha256(args.corpus), torch=str(torch.__version__),
            gpu=torch.cuda.get_device_name(), loaded=loaded)

    def forward(self, layer, original, x, **kwargs):
        rows = x.numel() // layer.in_features
        if not self.enabled or rows not in (49, 97):
            return original(x, **kwargs)
        assert layer.bias is None and x.dtype == torch.bfloat16 and not kwargs.get("raw_gemv")
        out = F.linear(x.reshape(rows, layer.in_features),
                       unpack(layer.qweight, layer.scale, layer.minimum))
        self.applied += 1
        layer.gemm_calls += 1
        return out.reshape(*x.shape[:-1], layer.out_features)

    def request(self, prompt, count):
        self.applied = 0
        seq = Sequence(self.seq_id, "short prefill", prompt.copy(), max_new_tokens=count)
        self.seq_id += 1
        self.engine.add_request(seq)
        for _ in range(count):
            self.engine.step(self.params)
        torch.cuda.synchronize()
        runner = self.engine.model_runner
        assert seq.is_finished and len(seq.output_token_ids) == count
        assert not (seq.block_table or runner.gdn_states.seq_to_slot
                    or self.engine.scheduler.block_manager.used_block_ids)
        assert self.applied == 192 * self.enabled
        assert all(not m.reference_calls for m in self.model.modules() if isinstance(m, Int4Linear))
        return seq.output_token_ids


def write(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def profile(run, args):
    with np.load(args.corpus, allow_pickle=False) as corpus:
        prompts = {
            "math49": corpus["math"].reshape(-1)[128:177].tolist(),
            "wiki97": corpus["wikitext2"].reshape(-1)[512:609].tolist(),
        }
    assert [len(ids) for ids in prompts.values()] == [49, 97]
    run.enabled = True
    expected = {name: run.request(prompt, 1)[0] for name, prompt in prompts.items()}
    observed = {}
    active_prompt = None

    def enter(name, module, inputs):
        rows = inputs[0].numel() // module.in_features
        if module in run.targets:
            backend = "unpack_bf16"
        elif isinstance(module, Int4Linear):
            backend = gemm_kernel_for_rows(module.gemm_backend, rows)
        else:
            backend = "dense"
        label = f"projection/{active_prompt}/{name}/{backend}"
        observed[label] = dict(rows=rows, n=module.out_features, k=module.in_features)
        torch.cuda.nvtx.range_push(label)

    def leave(*_):
        torch.cuda.nvtx.range_pop()

    handles = []
    for name, module in run.model.named_modules():
        if isinstance(module, (Int4Linear, torch.nn.Linear)):
            handles.append(module.register_forward_pre_hook(
                lambda module, inputs, name=name: enter(name, module, inputs)))
            handles.append(module.register_forward_hook(leave))
    torch.cuda.cudart().cudaProfilerStart()
    try:
        for active_prompt, prompt in prompts.items():
            with torch.cuda.nvtx.range(f"prefill/{active_prompt}"):
                assert run.request(prompt, 1) == [expected[active_prompt]]
    finally:
        torch.cuda.cudart().cudaProfilerStop()
        for handle in handles:
            handle.remove()
    assert len(observed) == 994
    write(args.output, dict(run.report, prompts=prompts, tokens=expected, projections=observed))


def teacher_force(run, args):
    cases = []
    with np.load(args.corpus, allow_pickle=False) as corpus:
        for source in ("wikitext2", "code", "math"):
            data = corpus[source]
            # Assign disjoint source halves to the two prompt lengths. Keep each
            # prompt plus continuation entirely within one original corpus row.
            assert data.ndim == 2 and np.issubdtype(data.dtype, np.integer)
            midpoint = data.shape[1] // 2
            for count, offset, end in ((49, 0, midpoint), (97, midpoint, data.shape[1])):
                span = count + 20
                windows = [(row, start) for row in range(data.shape[0])
                           for start in range(offset, end - span + 1, span)]
                assert len(windows) >= 12
                for index in np.linspace(0, len(windows) - 1, 12, dtype=int):
                    row, start = windows[index]
                    ids = data[row, start:start+span].tolist()
                    assert len(ids) == span and 0 <= min(ids) and max(ids) < run.cfg.vocab_size
                    cases.append((source, row, start, ids[:count], ids[count:]))
    assert len(cases) == 72
    assert len({tuple(ids) for _, _, _, ids, _ in cases}) == 72
    logits = []
    labels = []

    class TeacherSampler:
        def sample(self, values, params):
            assert values.shape == (1, run.cfg.vocab_size)
            logits.append(values[0].float().cpu())
            return torch.tensor([labels[len(logits) - 1]], dtype=torch.int64)

    run.engine.sampler = TeacherSampler()
    run.engine.model_runner.check_finite = True
    result = dict(run.report, complete=False, cases=[])
    for i, (source, row, start, ids, labels) in enumerate(cases):
        outputs = {}
        for run.enabled in (bool(i % 2), not bool(i % 2)):
            logits.clear()
            assert run.request(ids, 20) == labels and len(logits) == 20
            assert all(torch.isfinite(x).all() for x in logits)
            outputs[run.enabled] = list(logits)
        steps = []
        for target, a, b in zip(labels, outputs[False], outputs[True], strict=True):
            a, b = a.double(), b.double()
            delta = b - a
            la, lb = a.log_softmax(-1), b.log_softmax(-1)
            steps.append(dict(nll_baseline=-la[target].item(), nll_candidate=-lb[target].item(),
                kl=(la.exp() * (la-lb)).sum().item(), relative_l2=(delta.norm()/a.norm()).item(),
                max_abs=delta.abs().max().item(), argmax=[a.argmax().item(), b.argmax().item()]))
        result["cases"].append(dict(source=source, row=row, offset=start,
                                    input_ids=ids, labels=labels, steps=steps))
        print(f"COMPLETED {i+1}/72 {source} {len(ids)}", flush=True)
        write(args.output, result)
    result["complete"] = True
    write(args.output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("profile", "teacher"))
    for flag in ("model", "prompt-artifact", "corpus", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    with torch.inference_mode():
        torch.set_num_threads(4)
        runner = Experiment(args)
        (profile if args.mode == "profile" else teacher_force)(runner, args)
