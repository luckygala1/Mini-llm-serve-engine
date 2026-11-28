"""Bounded real-checkpoint integration smoke test, not a performance benchmark."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--prompt-artifact", type=Path, required=True)
    p.add_argument("--max-new-tokens", type=int, default=4)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--num-blocks", type=int, default=64)
    p.add_argument("--prefill-chunk", type=int, default=16)
    p.add_argument("--attention-backend", choices=["naive", "graph_paged"], default="naive")
    p.add_argument("--gemm-backend", choices=["bn32", "baseline", "ordered_prefill", "ordered_prefill_tiled", "ordered_prefill_down64", "ordered_prefill_qkv_tiled", "ordered_prefill_gdn_out", "ordered_prefill_gate_up64", "ordered_prefill_attention_qo", "ordered_prefill_gdn_ab"], default="bn32")
    p.add_argument("--gemv-backend", choices=["baseline", "warp_reduce", "mlp_w4", "mlp_lm_w4", "mlp_gdn_w4", "mlp_gdn_out_w4", "mlp_gdn_out_q_w4", "decoder_w4", "decoder_down_vec4", "decoder_mlp_vec4", "decoder_mlp_head_vec4"], default="baseline",
                   help="Choose the single-token INT4 kernel before Graph capture")
    p.add_argument("--fused-gdn-conv", action="store_true")
    p.add_argument("--stacked-gate-up", action="store_true", help="Combine two Vec4 projections for single-token decode")
    p.add_argument("--fused-gate-up", action="store_true")
    p.add_argument("--fused-gdn-norm", action="store_true")
    p.add_argument("--fused-decode-norm", action="store_true")
    p.add_argument("--decode-graph", action="store_true",
                   help="Capture one single-request GPU decode step: model, greedy argmax, token feedback and metadata updates; CPU scheduling/block allocation remain outside")
    p.add_argument("--graph-max-blocks", type=int, default=4)
    p.add_argument("--graph-warmup-steps", type=int, default=3)
    p.add_argument("--decode-window-size", type=int, default=1,
                   help="Opt in to bounded Graph windows; >1 returns token lists once per window")
    p.add_argument("--stop-token-id", type=int, action="append", default=[],
                   help="Optional EOS/stop token ID; may be specified more than once")
    p.add_argument("--output-dir", type=Path)
    args = p.parse_args()
    if min(args.max_new_tokens, args.block_size, args.num_blocks,
           args.prefill_chunk, args.graph_max_blocks, args.graph_warmup_steps,
           args.decode_window_size) <= 0:
        p.error("Token counts and capacities must be positive")
    if args.decode_window_size > 1 and not args.decode_graph:
        p.error("--decode-window-size > 1 requires --decode-graph")
    if args.stacked_gate_up and args.gemv_backend not in ("decoder_mlp_vec4", "decoder_mlp_head_vec4"):
        p.error("--stacked-gate-up requires a Vec4 MLP backend")
    result_dir = args.output_dir or ROOT / "results" / (
        "integration_m2_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:6])
    result_dir.mkdir(parents=True, exist_ok=False)
    report = {"passed": False, "stage": "preflight", "performance_claim": False,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    print(f"Results: {result_dir}", flush=True)
    try:
        # Inspect before importing/initializing CUDA; do not compete with other jobs.
        processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
        if processes.strip():
            raise RuntimeError("GPU compute process present; do not start a competing model load")
        report["nvidia_smi"] = subprocess.check_output(["nvidia-smi"], text=True)
        import torch
        from mini_llm.engine.hybrid_factory import build_hybrid_engine
        from mini_llm.engine.sequence import Sequence
        from mini_llm.sampling_params import SamplingParams
        from mini_llm.ops.int4_linear import Int4Linear
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 24 * 1024**3:
            raise RuntimeError("CUDA unavailable or less than 24 GiB free; loading skipped")
        artifact = torch.load(args.prompt_artifact, map_location="cpu", weights_only=True)
        prompt = artifact["input_ids"]
        if prompt.ndim != 2 or prompt.shape[0] != 1 or not prompt.numel():
            raise ValueError("Expected a batch-one saved prompt")
        sha = hashlib.sha256((args.checkpoint / "quantized_index.json").read_bytes()).hexdigest()
        if artifact.get("checkpoint_index_sha256") != sha:
            raise ValueError("Prompt and checkpoint provenance differ")
        report.update(torch=str(torch.__version__), cuda=torch.version.cuda,
                      gpu=torch.cuda.get_device_name(), checkpoint_index_sha256=sha,
                      prompt_ids=prompt.tolist(), env_cuda_arch=os.environ.get("TORCH_CUDA_ARCH_LIST"))
        report["stage"] = "model_load"
        engine, config = build_hybrid_engine(args.model, args.checkpoint, num_blocks=args.num_blocks,
                                             block_size=args.block_size, max_num_batched_tokens=args.prefill_chunk,
                                             attention_backend=args.attention_backend,
                                             gemm_backend=args.gemm_backend, gemv_backend=args.gemv_backend,
                                             decode_graph=args.decode_graph,
                                             graph_max_blocks=args.graph_max_blocks,
                                             graph_warmup_steps=args.graph_warmup_steps,
                                             graph_max_window_steps=args.decode_window_size)
        if args.fused_decode_norm or args.fused_gdn_norm:
            from mini_llm.models.qwen3_5.ops import RMSNorm
            for module in engine.model_runner.model.modules():
                if isinstance(module, RMSNorm):
                    module.fuse_decode_norm = args.fused_decode_norm
                    module.fuse_gdn_norm = args.fused_gdn_norm
        if args.fused_gdn_conv:
            from mini_llm.models.qwen3_5.model import GatedDeltaNet
            for module in engine.model_runner.model.modules():
                if isinstance(module, GatedDeltaNet):
                    module.fuse_decode_conv = True
        report["fused_gdn_conv"] = args.fused_gdn_conv
        if args.fused_gate_up or args.stacked_gate_up:
            from mini_llm.models.qwen3_5.model import MLP
            for module in engine.model_runner.model.modules():
                if isinstance(module, MLP):
                    module.fuse_gate_up = args.fused_gate_up
                    if args.stacked_gate_up:
                        module.prepare_stacked_gate_up()
        report["stacked_gate_up"] = args.stacked_gate_up
        report["fused_gate_up"] = args.fused_gate_up
        report["fused_gdn_norm"] = args.fused_gdn_norm
        report["fused_decode_norm"] = args.fused_decode_norm
        report.update(model_load_count=1, load=engine.load_report,
                      config=asdict(config), capabilities=engine.capabilities)
        engine.model_runner.check_finite = True
        seq = Sequence(1, "fixed integration prompt", prompt[0].tolist(), max_new_tokens=args.max_new_tokens,
                       stop_token_ids=tuple(args.stop_token_id))
        engine.add_request(seq)
        sampling = SamplingParams(temperature=0)
        report["stage"] = "engine_generation"
        steps, max_steps = [], len(seq.prompt_token_ids) + args.max_new_tokens + 1
        while not seq.is_finished:
            if len(steps) >= max_steps:
                raise RuntimeError("Engine did not finish within the bounded smoke limit")
            torch.cuda.synchronize()
            start = time.perf_counter()
            if args.decode_window_size > 1:
                output = engine.step_decode_window(sampling, max_steps=args.decode_window_size)
            else:
                output = engine.step(sampling)
            torch.cuda.synchronize()
            row = {"engine_step": len(steps), "diagnostic_wall_ms": (time.perf_counter() - start) * 1000,
                   "computed_tokens": seq.num_computed_tokens, **output}
            steps.append(row)
            print(json.dumps(row), flush=True)
        linears = [m for m in engine.model_runner.model.modules() if isinstance(m, Int4Linear)]
        counts = {key: sum(getattr(m, key) for m in linears)
                  for key in ("gemv_calls", "gemm_calls", "reference_calls")}
        stacked_calls = sum(getattr(m, "stacked_gemv_calls", 0) for m in engine.model_runner.model.modules())
        counts["gemv_calls"] += stacked_calls
        counts["stacked_gemv_calls"] = stacked_calls
        kv_released = not seq.block_table and not engine.scheduler.block_manager.used_block_ids
        gdn_released = not engine.model_runner.gdn_states.seq_to_slot
        if len(linears) != 401 or counts["reference_calls"] or not kv_released or not gdn_released:
            raise RuntimeError("INT4 dispatch or request resource release check failed")
        report.update(decode_graph=dict(engine.model_runner.decode_graph_stats))
        if args.decode_graph and len(seq.output_token_ids) > 1 and report["decode_graph"]["replays"] == 0:
            raise RuntimeError("Decode Graph was enabled but no Replay executed")
        report.update(passed=True, stage="complete", steps=steps, generated_ids=seq.output_token_ids,
                      int4_modules=len(linears), calls=counts, logits_finite_checked=True, kv_released=kv_released,
                      gdn_released=gdn_released,
                      decode_window_size=args.decode_window_size, finish_reason=seq.finish_reason,
                      peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                      peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
                      limitation="Smoke execution is not HF numerical equivalence or a performance result")
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        (result_dir / "error.txt").write_text(traceback.format_exc())
        traceback.print_exc()
    finally:
        (result_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"Report: {result_dir / 'report.json'}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
