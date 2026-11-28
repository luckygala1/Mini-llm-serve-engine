"""Teacher-forced comparison on real corpus continuations and two greedy branch points."""
import argparse
import hashlib
import numpy as np
import json
from pathlib import Path
import time

import torch

from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.ops.int4_linear import Int4Linear
from mini_llm.sampling_params import SamplingParams
from shared_w4 import load_linears_and_dense

from workload import CONFIG_SHA, MODEL_SHA, sha256, verified_inputs
from unpack import unpack
from torch.nn import functional as F


@torch.inference_mode()
def run(model_dir, prompt_artifact, output, gemm_backend="bn32"):
    file, prompt = verified_inputs(model_dir, prompt_artifact)
    cfg = Qwen35Config.from_path(model_dir)
    torch.set_num_threads(4)
    corpus = Path("/workspace/reference/token-rush/data/quality/chunks.npz")
    prompts = []
    prior = json.loads(Path("greedy_cases.json").read_text())
    dataset_sha256 = sha256(corpus)
    source_shapes = {}
    with np.load(corpus, allow_pickle=False) as data:
        dataset_tokenizer = str(data["meta_tokenizer"].item())
        for source in ("wikitext2", "code", "math"):
            values = data[source]
            assert np.issubdtype(values.dtype, np.integer)
            source_shapes[source] = list(values.shape)
            flat = values.reshape(-1)
            # Non-overlapping 128-token prompts with 20 actual continuation IDs.
            blocks = flat[:flat.size//148*148].reshape(-1,148)
            assert len(blocks) >= 12
            for i in np.linspace(0, len(blocks)-1, 12, dtype=int):
                ids = blocks[i].tolist()
                assert 0 <= min(ids) and max(ids) < cfg.vocab_size
                prompts.append(("corpus", source, int(i), ids[:128], ids[128:]))
            if source == "wikitext2":
                for case in prior:
                    row = case["row"]
                    ids = flat[row*128:(row+1)*128].tolist()
                    assert hashlib.sha256(json.dumps(ids).encode()).hexdigest() == case["prompt_sha256"]
                    teacher = case["tokens"]
                    assert len(teacher) == 20 and 0 <= min(teacher) and max(teacher) < cfg.vocab_size
                    prompts.append(("old_cuda_continuation", source, row, ids, teacher))
    assert len(prompts) == 38 and len({tuple(ids) for _,_,_,ids,_ in prompts}) == 38
    with torch.device("meta"):
        model = Qwen35ForCausalLM(cfg, GraphPagedAttentionBackend())
    loaded = load_linears_and_dense(model,file,"cuda",expected_linears=496,linear_backend="cuda",gemm_backend=gemm_backend)
    if loaded != {"packed_linears":496,"dense_parameters":355,"consumed_tensor_keys":1843}:
        raise RuntimeError(f"Incomplete public checkpoint mapping: {loaded}")
    ordered_count = sum(isinstance(m, Int4Linear) and m.gemm_backend in {"ordered_bn32", "ordered_mlp_tiled", "ordered_down_tiled", "ordered_qkv_tiled", "ordered_out_tiled", "ordered_gate_up_tiled"} for m in model.modules())
    if ordered_count != (336 if gemm_backend in {"ordered_prefill","ordered_prefill_tiled","ordered_prefill_down64", "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64"} else 0):
        raise RuntimeError(f"Unexpected ordered Prefill module count: {ordered_count}")
    tiled_count = sum(isinstance(m, Int4Linear) and m.gemm_backend in {"ordered_mlp_tiled", "ordered_down_tiled", "ordered_gate_up_tiled"} for m in model.modules())
    if gemm_backend in {"ordered_prefill_tiled", "ordered_prefill_down64", "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64"} and torch.cuda.get_device_capability() == (12, 0) and tiled_count != 192:
        raise RuntimeError(f"Unexpected tiled MLP module count: {tiled_count}")
    down64_count = sum(isinstance(m, Int4Linear) and m.gemm_backend == "ordered_down_tiled" for m in model.modules())
    if down64_count != (64 if gemm_backend in {"ordered_prefill_down64", "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64"} and torch.cuda.get_device_capability() == (12, 0) else 0):
        raise RuntimeError(f"Unexpected BM64-eligible modules: {down64_count}")
    qkv_count = sum(isinstance(m, Int4Linear) and m.gemm_backend == "ordered_qkv_tiled" for m in model.modules())
    if qkv_count != (48 if gemm_backend in {"ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64"} and torch.cuda.get_device_capability() == (12, 0) else 0):
        raise RuntimeError(f"Unexpected tiled QKV modules: {qkv_count}")
    out_count = sum(isinstance(m, Int4Linear) and m.gemm_backend == "ordered_out_tiled" for m in model.modules())
    if out_count != (48 if gemm_backend in {"ordered_prefill_gdn_out", "ordered_prefill_gate_up64"} and torch.cuda.get_device_capability() == (12, 0) else 0):
        raise RuntimeError(f"Unexpected tiled GDN output modules: {out_count}")
    gate_up_count = sum(isinstance(m, Int4Linear) and m.gemm_backend == "ordered_gate_up_tiled" for m in model.modules())
    if gate_up_count != (128 if gemm_backend == "ordered_prefill_gate_up64" and torch.cuda.get_device_capability() == (12, 0) else 0):
        raise RuntimeError(f"Unexpected tiled gate/up modules: {gate_up_count}")
    for m in model.modules():
        if isinstance(m, MLP):
            m.prepare_stacked_gate_up()
            m.fuse_gate_up = True
        if isinstance(m, GatedDeltaNet):
            m.fuse_decode_conv = True
        if isinstance(m, RMSNorm):
            m.fuse_decode_norm = m.fuse_gdn_norm = True
    engine = assemble_hybrid_engine(model,cfg,max_num_batched_tokens=128)
    runner = engine.model_runner
    sample = SamplingParams(temperature=0)
    result = dict(model_sha256=MODEL_SHA,config_sha256=CONFIG_SHA,prompt_ids=prompt,
                  torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),loaded=loaded,gemm_backend=gemm_backend,ordered_linears=ordered_count,tiled_linears=tiled_count,down64_linears=down64_count,qkv_tiled_linears=qkv_count,out_tiled_linears=out_count,gate_up64_linears=gate_up_count,trials=[])
    targets = [proj for module in model.modules() if isinstance(module, MLP)
               for proj in (module.gate_proj, module.up_proj, module.down_proj)]
    assert len(targets) == 192 and all(isinstance(proj, Int4Linear) for proj in targets)
    gdn_shapes = {"in_proj_qkv": (10240, 5120), "in_proj_z": (6144, 5120),
                  "out_proj": (5120, 6144)}
    gdn_targets = {}
    for name, layer in model.named_modules():
        parent, _, role = name.rpartition(".")
        if parent.endswith(".linear_attn") and role in gdn_shapes:
            assert isinstance(layer, Int4Linear) and (layer.out_features, layer.in_features) == gdn_shapes[role]
            gdn_targets[layer] = int(name.split(".")[1])
    assert len(gdn_targets) == 144
    applied = 0
    mlp_enabled = False
    first_enabled_layer = 64
    logits = []
    teacher = []

    class TeacherSampler:
        def sample(self, values, params):
            assert values.shape == (1, cfg.vocab_size)
            logits.append(values[0].float().cpu())
            return torch.tensor([teacher[len(logits)-1]], dtype=torch.int64, device="cpu")

    engine.sampler = TeacherSampler()

    def candidate_forward(original, layer, x, **kwargs):
        nonlocal applied
        if x.numel() != 128 * layer.in_features:
            return original(x, **kwargs)
        if layer in gdn_targets:
            enabled = gdn_targets[layer] >= first_enabled_layer
        else:
            enabled = mlp_enabled
        if not enabled:
            return original(x, **kwargs)
        assert kwargs.get("raw_gemv", False) is False and layer.bias is None and x.dtype == torch.bfloat16
        result = F.linear(x.reshape(128, layer.in_features),
                          unpack(layer.qweight, layer.scale, layer.minimum))
        applied += 1
        layer.gemm_calls += 1
        return result.reshape(*x.shape[:-1], layer.out_features)

    for proj in [*targets, *gdn_targets]:
        original = proj.forward
        proj.forward = lambda x, layer=proj, fn=original, **kw: candidate_forward(fn, layer, x, **kw)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    def compare_outputs(base, candidate):
        steps = []
        for target, a, b in zip(teacher, base, candidate):
            a, b = a.double(), b.double()
            delta = b - a
            la, lb = a.log_softmax(dim=-1), b.log_softmax(dim=-1)
            steps.append(dict(nll_baseline=-la[target].item(), nll_candidate=-lb[target].item(),
                kl=(la.exp()*(la-lb)).sum().item(), relative_l2=(delta.norm()/a.norm()).item(),
                same_argmax=a.argmax().item()==b.argmax().item()))
        return steps

    result.update(dataset_sha256=dataset_sha256, dataset_tokenizer=dataset_tokenizer,
                  source_shapes=source_shapes)
    result.pop("trials")
    result["cases"] = []
    for case, (kind, source, row, input_ids, teacher) in enumerate(prompts):
        outputs = {}
        for mode, mlp_enabled, first_enabled_layer in (
            ("cuda", False, 64), ("mlp", True, 64), ("late32", True, 32), ("full_gdn", True, 0),
        ):
            logits.clear()
            applied = 0
            seq = Sequence(case*4+len(outputs),source,input_ids.copy(),max_new_tokens=20)
            runner.check_finite = True
            before = runner.decode_graph_stats.copy()
            engine.add_request(seq)
            for _ in range(20):
                engine.step(sample)
            torch.cuda.synchronize()
            delta = {k:v-before[k] for k,v in runner.decode_graph_stats.items()}
            assert seq.is_finished and len(seq.output_token_ids)==20 and len(logits)==20
            assert tuple(delta[k] for k in ("captures","replays","eager_fallbacks"))==(0,0,0)
            assert not (seq.block_table or runner._graph_sessions or runner.gdn_states.seq_to_slot or
                        engine.scheduler.block_manager.used_block_ids)
            assert all(m.reference_calls==0 for m in model.modules() if isinstance(m,Int4Linear))
            assert applied == 192*mlp_enabled + sum(layer >= first_enabled_layer for layer in gdn_targets.values())
            assert seq.output_token_ids == teacher and all(torch.isfinite(x).all() for x in logits)
            outputs[mode] = list(logits)
        result["cases"].append(dict(kind=kind, source=source, row=row,
            prompt_sha256=hashlib.sha256(json.dumps(input_ids).encode()).hexdigest(),
            teacher_ids=teacher,
            comparisons={f"{base}_vs_{mode}": compare_outputs(outputs[base],outputs[mode])
                         for base,mode in (("cuda","mlp"),("cuda","late32"),
                                           ("cuda","full_gdn"),("mlp","late32"))}))
        print(f"COMPLETED {case+1}/38 {kind} {source} {row}", flush=True)
        output.write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for name in ("model","prompt-artifact","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--gemm-backend", choices=["bn32", "ordered_prefill", "ordered_prefill_tiled", "ordered_prefill_down64", "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64"], default="bn32")
    args=parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new result path")
    run(args.model,args.prompt_artifact,args.output,args.gemm_backend)
