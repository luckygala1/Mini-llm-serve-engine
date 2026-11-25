"""Paired single-request engine comparison. Run from the checkout that built the extensions."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mini_llm.engine.hybrid_factory import build_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.ops.int4_linear import Int4Linear, gemv_kind
from mini_llm.sampling_params import SamplingParams


def request(engine, layers, prompt, seq_id, backend, collect):
    runner = engine.model_runner
    assert not runner._graph_sessions
    from mini_llm.models.qwen3_5.ops import RMSNorm
    from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP
    for module in runner.model.modules():
        if isinstance(module, GatedDeltaNet):
            module.fuse_decode_conv = backend == "head_vec4_conv"
        if isinstance(module, MLP):
            module.fuse_gate_up = backend == "decoder_w4_epilogue"
    norms = [m for m in runner.model.modules() if isinstance(m, RMSNorm)]
    for module in norms:
        module.fuse_decode_norm = backend in {"mlp_w4_norm", "mlp_w4_gdn_norm", "mlp_w4_gdn_lm", "mlp_w4_gdn_inputs", "mlp_w4_outputs", "mlp_w4_query", "decoder_w4", "decoder_w4_epilogue", "decoder_down_vec4", "decoder_mlp_vec4", "decoder_mlp_head_vec4", "head_vec4_conv"}
        module.fuse_gdn_norm = backend in {"mlp_w4_gdn_norm", "mlp_w4_gdn_lm", "mlp_w4_gdn_inputs", "mlp_w4_outputs", "mlp_w4_query", "decoder_w4", "decoder_w4_epilogue", "decoder_down_vec4", "decoder_mlp_vec4", "decoder_mlp_head_vec4", "head_vec4_conv"}
    route = {"head_vec4_conv": "decoder_mlp_head_vec4", "decoder_w4_epilogue": "decoder_w4", "mlp_w4_gdn_lm": "mlp_lm_w4", "mlp_w4_gdn_inputs": "mlp_gdn_w4",
             "mlp_w4_outputs": "mlp_gdn_out_w4", "mlp_w4_query": "mlp_gdn_out_q_w4"}.get(
        backend, "mlp_w4" if backend.startswith("mlp_w4") else backend)
    for layer in layers:
        layer.gemv_backend = route
    dispatch = Counter(gemv_kind(m.gemv_backend, m.out_features, m.in_features, m.group_size) for m in layers)
    runner.check_finite = collect
    sample = SamplingParams(temperature=0)
    seq = Sequence(seq_id, "fixed acceptance prompt", list(prompt), max_new_tokens=20)
    before = dict(runner.decode_graph_stats)
    outputs = []
    with ExitStack() as hooks:
        if collect:
            for name in ("execute_eager", "execute_graph_decode"):
                original = getattr(runner, name)
                def wrapped(*args, _fn=original, **kwargs):
                    value = _fn(*args, **kwargs)
                    logits = value[0] if isinstance(value, tuple) else value
                    outputs.append(logits.reshape(-1, logits.shape[-1])[-1].float().cpu().clone())
                    return value
                hooks.enter_context(patch.object(runner, name, wrapped))
        engine.add_request(seq)
        # First token from prefill; first decode includes graph warmup and capture.
        engine.step(sample)
        engine.step(sample)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(18):
            engine.step(sample)
        torch.cuda.synchronize()
        span = time.perf_counter() - start
    counts = {k: v-before[k] for k, v in runner.decode_graph_stats.items()}
    released = not (seq.block_table or runner._graph_sessions or runner.gdn_states.seq_to_slot
                    or engine.scheduler.block_manager.used_block_ids)
    assert released and seq.is_finished and len(seq.output_token_ids) == 20
    assert (counts["captures"], counts["replays"], counts["eager_fallbacks"]) == (1, 19, 1)
    assert all(layer.reference_calls == 0 for layer in layers)
    return dict(backend=backend, dispatch=dict(dispatch), decode_norm=any(m.fuse_decode_norm for m in norms),
                gated_norm=any(m.fuse_gdn_norm for m in norms), ids=seq.output_token_ids, released=released, graph=counts,
                steady_tpot_ms=None if collect else span*1000/18), outputs


@torch.inference_mode()
def time_head(head):
    """Same loaded weight, synthetic hidden vector; time the BF16 adapter output."""
    x = torch.randn((1, head.in_features), device=head.qweight.device, dtype=torch.bfloat16,
                    generator=torch.Generator(device=head.qweight.device).manual_seed(311))
    graphs, outputs = {}, {}
    for backend in ("mlp_w4", "mlp_lm_w4"):
        head.gemv_backend = backend
        for _ in range(3):
            head(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = head(x)
        graph.replay()
        outputs[backend] = out
        graphs[backend] = graph
    ref, candidate = (out.float() for out in outputs.values())
    assert torch.isfinite(ref).all() and torch.isfinite(candidate).all()
    trials = []
    for pair in range(5):
        for backend in (list(graphs) if pair % 2 == 0 else list(graphs)[::-1]):
            graph = graphs[backend]
            for _ in range(3):
                graph.replay()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(32):
                graph.replay()
            end.record()
            end.synchronize()
            trials.append(dict(pair=pair, backend=backend, us=start.elapsed_time(end)*1000/32))
    return dict(trials=trials, max_abs=float((candidate-ref).abs().max()),
                rel_l2=float((candidate-ref).norm()/ref.norm()), argmax_equal=bool(candidate.argmax()==ref.argmax()))


def main():
    p = argparse.ArgumentParser()
    for key in ("model", "checkpoint", "prompt", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--compare-norm", action="store_true")
    p.add_argument("--compare-gdn-norm", action="store_true")
    p.add_argument("--compare-lm-head", action="store_true")
    p.add_argument("--compare-gdn-inputs", action="store_true")
    p.add_argument("--cumulative-vec4", action="store_true", help="Compare original INT4 with the full MLP vector-read stack")
    p.add_argument("--cumulative", action="store_true", help="Eight balanced pairs versus the default GEMV and eager norms")
    p.add_argument("--compare-outputs", action="store_true")
    p.add_argument("--compare-query", action="store_true")
    p.add_argument("--compare-epilogue", action="store_true")
    p.add_argument("--compare-conv", action="store_true")
    p.add_argument("--compare-head-vec4", action="store_true")
    p.add_argument("--compare-mlp-vec4", action="store_true")
    p.add_argument("--compare-down-vec4", action="store_true")
    p.add_argument("--compare-kv", action="store_true")
    a = p.parse_args()
    with a.output.open("x") as out:
        data = dict(passed=False, trials=[])
        try:
            assert not subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]).strip()
            assert torch.cuda.mem_get_info()[0] >= 24*1024**3
            saved = torch.load(a.prompt, weights_only=True, map_location="cpu")
            sha = hashlib.sha256((a.checkpoint/"quantized_index.json").read_bytes()).hexdigest()
            assert saved["checkpoint_index_sha256"] == sha
            assert saved["input_ids"].shape == (1,16)
            prompt = saved["input_ids"][0].tolist()
            data.update(checkpoint_index_sha256=sha, prompt=prompt, gpu=torch.cuda.get_device_name(),
                        torch=str(torch.__version__), cuda=torch.version.cuda,
                        commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
            engine, _ = build_hybrid_engine(a.model, a.checkpoint, attention_backend="graph_paged",
                                             decode_graph=True, gemv_backend="mlp_w4")
            layers = [m for m in engine.model_runner.model.modules() if isinstance(m, Int4Linear)]
            kinds = Counter(gemv_kind("mlp_w4", m.out_features, m.in_features, m.group_size) for m in layers)
            data["layer_dispatch"] = dict(kinds)
            assert len(layers) == 401 and kinds["gemv_group128_w4"] == 192
            modes = ("mlp_w4", "mlp_w4_norm") if a.compare_norm else ("warp_reduce", "mlp_w4")
            data["diagnostics"] = []
            if a.compare_gdn_norm:
                modes = ("mlp_w4_norm", "mlp_w4_gdn_norm")
            if a.compare_lm_head:
                modes = ("mlp_w4_gdn_norm", "mlp_w4_gdn_lm")
                changed = [m for m in layers if gemv_kind("mlp_lm_w4", m.out_features, m.in_features, m.group_size)
                           != gemv_kind("mlp_w4", m.out_features, m.in_features, m.group_size)]
                assert changed == [engine.model_runner.model.lm_head]
                data["isolated_head"] = time_head(changed[0])
            if a.compare_gdn_inputs:
                modes = ("mlp_w4_gdn_norm", "mlp_w4_gdn_inputs")
                changed = [name for name, m in engine.model_runner.model.named_modules()
                           if isinstance(m, Int4Linear) and
                           gemv_kind("mlp_gdn_w4", m.out_features, m.in_features, m.group_size)
                           != gemv_kind("mlp_w4", m.out_features, m.in_features, m.group_size)]
                data["changed_modules"] = changed
                assert len(changed) == 96 and all(name.endswith((".linear_attn.in_proj_qkv",
                                                                ".linear_attn.in_proj_z")) for name in changed)
            if a.compare_query:
                modes = ("mlp_w4_outputs", "mlp_w4_query")
                changed = [name for name, m in engine.model_runner.model.named_modules()
                           if isinstance(m, Int4Linear) and gemv_kind("mlp_gdn_out_w4", m.out_features, m.in_features, m.group_size)
                           != gemv_kind("mlp_gdn_out_q_w4", m.out_features, m.in_features, m.group_size)]
                assert len(changed) == 16 and all(n.endswith(".self_attn.q_proj") for n in changed)
                data["changed_modules"] = changed
            if a.compare_kv:
                modes = ("mlp_w4_query", "decoder_w4")
                changed = [name for name, m in engine.model_runner.model.named_modules()
                           if isinstance(m, Int4Linear) and gemv_kind("mlp_gdn_out_q_w4", m.out_features, m.in_features, m.group_size)
                           != gemv_kind("decoder_w4", m.out_features, m.in_features, m.group_size)]
                assert len(changed) == 32
                assert sum(n.endswith(".self_attn.k_proj") for n in changed) == 16
                assert sum(n.endswith(".self_attn.v_proj") for n in changed) == 16
                data["changed_modules"] = changed
            if a.cumulative or a.cumulative_vec4:
                modes = ("baseline", "decoder_mlp_vec4" if a.cumulative_vec4 else "mlp_w4_gdn_inputs")
                data.pop("layer_dispatch")
            if a.compare_outputs:
                modes = ("mlp_w4_gdn_inputs", "mlp_w4_outputs")
                changed = [name for name, m in engine.model_runner.model.named_modules()
                           if isinstance(m, Int4Linear) and gemv_kind("mlp_gdn_w4", m.out_features, m.in_features, m.group_size)
                           != gemv_kind("mlp_gdn_out_w4", m.out_features, m.in_features, m.group_size)]
                data["changed_modules"] = changed
                assert len(changed) == 64
                assert sum(n.endswith(".linear_attn.out_proj") for n in changed) == 48
                assert sum(n.endswith(".self_attn.o_proj") for n in changed) == 16
            if a.compare_down_vec4 or a.compare_mlp_vec4 or a.compare_head_vec4:
                modes = ("decoder_w4", "decoder_down_vec4")
                if a.compare_mlp_vec4:
                    modes = ("decoder_down_vec4", "decoder_mlp_vec4")
                if a.compare_head_vec4:
                    modes = ("decoder_mlp_vec4","decoder_mlp_head_vec4")
                from mini_llm.ops import _int4_gemv_group128
                data["group128_sha256"] = hashlib.sha256(Path(_int4_gemv_group128.__file__).read_bytes()).hexdigest()
                changed = [name for name, m in engine.model_runner.model.named_modules()
                           if isinstance(m, Int4Linear) and gemv_kind(modes[0], m.out_features, m.in_features, m.group_size)
                           != gemv_kind(modes[1], m.out_features, m.in_features, m.group_size)]
                if a.compare_head_vec4:
                    assert changed == ["lm_head"]
                elif a.compare_mlp_vec4:
                    assert len(changed) == 128
                    for suffix in (".mlp.gate_proj", ".mlp.up_proj"):
                        assert sum(n.endswith(suffix) for n in changed) == 64
                else:
                    assert len(changed) == 64 and all(n.endswith(".mlp.down_proj") for n in changed)
                data["changed_modules"] = changed
            if a.compare_conv:
                modes = ("decoder_mlp_head_vec4", "head_vec4_conv")
            if a.compare_epilogue:
                modes = ("decoder_w4", "decoder_w4_epilogue")
            logits = []
            for i, mode in enumerate(modes):
                with ExitStack() as probes:
                    if mode == "mlp_w4_gdn_norm":
                        from mini_llm.ops import decode_rmsnorm
                        counter = probes.enter_context(patch.object(decode_rmsnorm, "gated_decode_norm",
                            wraps=decode_rmsnorm.gated_decode_norm))
                    if mode == "decoder_w4_epilogue":
                        from mini_llm.ops import gate_up_epilogue
                        epilogue_probe = probes.enter_context(patch.object(gate_up_epilogue, "fused_gate_up",
                            wraps=gate_up_epilogue.fused_gate_up))
                    if mode == "head_vec4_conv":
                        from mini_llm.ops import gdn_conv_update
                        probe = probes.enter_context(patch.object(gdn_conv_update, "fused_conv_update",
                                                                 wraps=gdn_conv_update.fused_conv_update))
                    row, values = request(engine, layers, prompt, i, mode, True)
                    if mode == "head_vec4_conv":
                        data["diagnostic_host_conv_calls"] = probe.call_count
                        assert probe.call_count >= 48
                    if mode == "decoder_w4_epilogue":
                        data["diagnostic_host_epilogue_calls"] = epilogue_probe.call_count
                        assert epilogue_probe.call_count >= 64
                    if mode == "mlp_w4_gdn_norm":
                        data["diagnostic_host_gated_kernel_calls"] = counter.call_count
                        assert counter.call_count >= 48
                data["diagnostics"].append(row)
                logits.append(values)
            assert all(len(v) == 20 for v in logits)
            data["logits"] = [dict(finite=bool(torch.isfinite(x).all() and torch.isfinite(y).all()),
                                   max_abs=float((x-y).abs().max()), rel_l2=float((x-y).norm()/x.norm()),
                                   argmax_equal=bool(x.argmax()==y.argmax())) for x,y in zip(*logits)]
            expected = data["diagnostics"][0]["ids"]
            assert data["diagnostics"][1]["ids"] == expected and all(m["finite"] and m["argmax_equal"] for m in data["logits"])
            ratios = []
            for pair in range(8 if a.cumulative_vec4 or a.cumulative or a.compare_outputs or a.compare_query or a.compare_kv or a.compare_epilogue or a.compare_down_vec4 or a.compare_mlp_vec4 or a.compare_head_vec4 or a.compare_conv else 5):
                times = {}
                for mode in (modes if pair%2==0 else modes[::-1]):
                    row, _ = request(engine, layers, prompt, 2+len(data["trials"]), mode, False)
                    row["pair"] = pair
                    data["trials"].append(row)
                    assert row["ids"] == expected
                    times[mode] = row["steady_tpot_ms"]
                ratios.append(times[modes[0]]/times[modes[1]])
            data.update(passed=True, ratios=ratios, paired_median=statistics.median(ratios),
                        peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
        finally:
            json.dump(data,out,indent=2)


if __name__ == "__main__":
    main()
