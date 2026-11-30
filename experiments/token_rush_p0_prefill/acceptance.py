"""Verify Shared-W4 Prefill on fixed real token IDs and one RTX 5090."""

import argparse
from collections import Counter
from math import ceil
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np
import torch

root = Path(__file__).resolve().parents[2]
shared = root / "results/shared_w4"
sys.path[:0] = [
    str(root / "benchmark/external_engines"),
    str(shared / "20261129_decode_gateup_cta"),
    str(shared / "20261129_decode_paged_k8_integrated"),
    str(shared / "20261129_decode_same_batch"),
]

from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.model import GatedDeltaNet, PagedAttention
from mini_llm.models.qwen3_5.prefill import TENSOR_CORE_PREFILL_POLICIES, configure_tensor_core_prefill
from mini_llm.ops.int4_linear import Int4Linear, TENSOR_CORE_PREFILL_ROWS
from mini_llm.sampling_params import SamplingParams
from model_ab import prepare_model
from workload import CONFIG_SHA, MODEL_SHA, sha256, verified_inputs


CHUNK = 128
OUTPUTS = 20
PAIRS = 6
SOURCES = ("wikitext2", "code", "math")
DEFAULT_LENGTHS = (16, 49, 97, 128, 177, 256, 2048)


def selected_rows(num_tokens):
    whole, remainder = divmod(num_tokens, CHUNK)
    return whole + int(TENSOR_CORE_PREFILL_ROWS[0] <= remainder <= TENSOR_CORE_PREFILL_ROWS[1])


def workloads(corpus, lengths, vocab):
    with np.load(corpus, allow_pickle=False) as data:
        tokenizer = str(data["meta_tokenizer"].item())
        result = []
        for index, length in enumerate(lengths):
            name = SOURCES[index % len(SOURCES)]
            values = data[name]
            if values.ndim != 2 or not np.issubdtype(values.dtype, np.integer):
                raise ValueError(f"Expected a matrix of token IDs for {name}")
            row = index // len(SOURCES)
            ids = values[row, :length + OUTPUTS].tolist()
            if len(ids) != length + OUTPUTS or min(ids) < 0 or max(ids) >= vocab:
                raise ValueError(f"Invalid {name} workload for length {length}")
            result.append(dict(corpus=name, row=row, input_ids=ids[:length], teacher_ids=ids[length:]))
        return tokenizer, result


def output_metrics(reference, candidate, teacher):
    a, b = reference.double(), candidate.double()
    assert a.shape == b.shape and len(teacher) == a.shape[0]
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    la, lb = a.log_softmax(-1), b.log_softmax(-1)
    ids = torch.tensor(teacher)
    r = torch.arange(len(ids))
    steps = zip((-la[r, ids]).tolist(), (-lb[r, ids]).tolist(), ((la-lb)*la.exp()).sum(-1).tolist(),
                (a-b).abs().amax(-1).tolist(), ((a-b).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-30)).tolist(),
                a.argmax(-1).tolist(), b.argmax(-1).tolist(), strict=True)
    return [dict(reference_nll=x, candidate_nll=y, kl=kl, max_abs=err, relative_l2=l2,
                 reference_argmax=arg_a, candidate_argmax=arg_b)
            for x,y,kl,err,l2,arg_a,arg_b in steps]


def profile_request(engine, seq, sample):
    """Capture every Prefill chunk up to the first CPU-visible token."""
    torch.cuda.cudart().cudaProfilerStart()
    try:
        with torch.cuda.nvtx.range("prefill_to_first_token"):
            while not seq.output_token_ids:
                engine.step(sample)
            torch.cuda.synchronize()
    finally:
        torch.cuda.cudart().cudaProfilerStop()


def request(model, engine, case, policy, capture, *, teacher=False, profile=False):
    count = configure_tensor_core_prefill(model, policy)
    layers = [m for m in model.modules() if isinstance(m, Int4Linear)]
    before_calls = sum(m.tensor_core_prefill_calls for m in layers)
    bytes_per_chunk = sum(2 * m.in_features * m.out_features for m in layers if m.tensor_core_prefill_enabled)
    runner = engine.model_runner
    graph_before = dict(runner.decode_graph_stats)
    sampler = engine.sampler
    logits = []
    if teacher:
        class TeacherSampler:
            def sample(self, values, params):
                assert values.ndim == 2 and values.shape[0] == 1
                token = case["teacher_ids"][len(logits)]
                logits.append(values[0].cpu().clone())
                return torch.tensor([token], dtype=torch.int64, device="cpu")

        engine.sampler = TeacherSampler()
    prompt = case["input_ids"]
    seq = Sequence(0, case["corpus"], prompt.copy(), max_new_tokens=OUTPUTS)
    sample = SamplingParams(temperature=0)
    times = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter_ns()
    engine.add_request(seq)
    try:
        if profile:
            profile_request(engine, seq, sample)
            times.append(perf_counter_ns() - start)
        while not seq.is_finished:
            if engine.step(sample)["sampled_tokens"]:
                times.append(perf_counter_ns() - start)
    finally:
        engine.sampler = sampler
    assert len(times) == len(seq.output_token_ids) == OUTPUTS
    if teacher:
        assert len(logits) == OUTPUTS and seq.output_token_ids == case["teacher_ids"]
    torch.cuda.synchronize()
    calls = sum(m.tensor_core_prefill_calls for m in layers) - before_calls
    assert calls == count * selected_rows(len(prompt)), (policy, len(prompt), calls)
    graph = {k: v-graph_before[k] for k,v in runner.decode_graph_stats.items()}
    if teacher:
        assert graph["replays"] == graph["captures"] == 0
    else:
        assert (graph["captures"], graph["reuses"], graph["replays"], graph["eager_fallbacks"]) == (
            int(capture), int(not capture), OUTPUTS - 1, ceil(len(prompt)/CHUNK)), graph
    assert not (seq.block_table or runner._graph_sessions or runner.gdn_states.seq_to_slot
                or engine.scheduler.block_manager.used_block_ids)
    assert all(m.reference_calls == 0 for m in layers)
    return dict(policy=policy, token_ids=seq.output_token_ids, timestamps_ns=times,
                ttft_ms=times[0]/1e6, e2e_ms=times[-1]/1e6, tpot_ms=(times[-1]-times[1])/(OUTPUTS-2)/1e6,
                graph=graph, tensor_core_calls=calls,
                materialized_bf16_bytes=bytes_per_chunk * selected_rows(len(prompt)),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved()), logits


def micro(model, policy):
    configure_tensor_core_prefill(model, policy)
    samples = {}
    layouts = set()
    for name, m in model.named_modules():
        if isinstance(m, Int4Linear) and m.tensor_core_prefill_enabled:
            role = ".".join(name.split(".")[-2:])
            samples.setdefault(role, m)
            layouts.add(m.packed_layout())
    results = {}
    generator = torch.Generator(device="cuda").manual_seed(50930)
    for role, module in samples.items():
        rows_result = {}
        for rows in (49, 97, 128):
            x = torch.randn((rows,module.in_features), device="cuda", dtype=torch.bfloat16, generator=generator)

            def forward(optimized):
                module.tensor_core_prefill_enabled = optimized
                return module(x)

            a, b = forward(False), forward(True)
            torch.cuda.synchronize()
            assert a.shape == b.shape == (rows, module.out_features)
            assert a.dtype == b.dtype == torch.bfloat16
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            metrics = dict(max_abs=float((a.float()-b.float()).abs().max()),
                           relative_l2=float((a.float()-b.float()).norm()/a.float().norm()))
            pair_samples = []
            for i in range(PAIRS):
                pair = {}
                for enabled in ((False, True) if i % 2 == 0 else (True, False)):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(4):
                        forward(enabled)
                    end.record()
                    end.synchronize()
                    pair["candidate" if enabled else "control"] = start.elapsed_time(end) / 4
                pair_samples.append(pair)
            deltas = [1-pair["candidate"]/pair["control"] for pair in pair_samples]
            rows_result[rows] = dict(layout=module.packed_layout(), shape=[module.out_features,module.in_features],
                                     samples_ms=pair_samples, accuracy=metrics,
                                     paired_median_drop=median(deltas), wins=sum(x>0 for x in deltas))
        results[role] = rows_result
    configure_tensor_core_prefill(model, "off")
    assert results
    return dict(layouts=sorted(layouts), cases=results,
                qualified=all(row["wins"] >= 5 and row["paired_median_drop"] > 0
                              for case in results.values() for row in case.values()))


def save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    temp.replace(path)


@torch.inference_mode()
def run(args):
    assert torch.cuda.get_device_capability() == (12,0)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_num_threads(4)
    weights, _ = verified_inputs(args.model, args.prompt_artifact)
    model, config, loaded = prepare_model(args.model, weights)
    assert loaded == dict(packed_linears=496, dense_parameters=355, consumed_tensor_keys=1843)
    for m in model.modules():
        if isinstance(m, GatedDeltaNet):
            m.prepare_fused_decode_conv_pack()
        elif isinstance(m, PagedAttention):
            m.prepare_fused_decode_qkv(ordered_stats=True)
    model.prepare_fused_decode_residual_norm()
    tokenizer, cases = workloads(args.corpus, args.lengths, config.vocab_size)
    report = dict(complete=False, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  torch_git=torch.version.git_version, cuda=torch.version.cuda, model_sha256=MODEL_SHA,
                  config_sha256=CONFIG_SHA, prompt_artifact_sha256=sha256(args.prompt_artifact),
                  corpus_sha256=sha256(args.corpus), dataset_tokenizer=tokenizer, policy=args.policy,
                  output_tokens=OUTPUTS, prefill_chunk=CHUNK, loaded=loaded, cases=[])
    if not args.profile:
        report["micro"] = micro(model, args.policy)
        save(args.output, report)
        if not report["micro"]["qualified"]:
            print("P0_MICRO_GATE_FAILED", flush=True)
            return

    for case in cases:
        length = len(case["input_ids"])
        blocks = ceil((length+OUTPUTS-1)/16)
        engine = assemble_hybrid_engine(model, config, block_size=16, num_blocks=blocks, max_num_batched_tokens=CHUNK)
        runner = engine.model_runner
        results = dict(**case, pairs=[])
        if not args.profile:
            teacher_results = {}
            baseline = None
            for policy in ("off", args.policy):
                row, logits = request(model, engine, case, policy, False, teacher=True)
                teacher_results[policy] = row
                if baseline is None:
                    baseline = torch.stack(logits)
                    continue
                results["teacher"] = output_metrics(baseline, torch.stack(logits), case["teacher_ids"])
            results["teacher_runs"] = teacher_results
        runner.enable_decode_graph(max_blocks=blocks, warmup_steps=2, reuse=True, gdn_ab_stream=True)
        seed_policy = args.policy if args.profile == "candidate" else "off"
        request(model, engine, case, seed_policy, True)
        if args.profile:
            results["profile"], _ = request(model, engine, case, seed_policy, False, profile=True)
        else:
            warm, _ = request(model, engine, case, args.policy, False)
            assert len(warm["token_ids"]) == OUTPUTS
            for i in range(PAIRS):
                pair = {}
                for name in (("control","candidate") if i%2==0 else ("candidate","control")):
                    pair[name], _ = request(model, engine, case, args.policy if name=="candidate" else "off", False)
                results["pairs"].append(pair)
            results["paired"] = {}
            for metric in ("ttft_ms","e2e_ms","tpot_ms"):
                drop = [1-p["candidate"][metric]/p["control"][metric] for p in results["pairs"]]
                results["paired"][metric] = dict(paired_median_drop=median(drop), wins=sum(x>0 for x in drop),
                    medians={m: median(p[m][metric] for p in results["pairs"]) for m in ("control","candidate")})
        runner.clear_decode_graph_cache()
        report["cases"].append(results)
        save(args.output, report)
        print("P0_CASE_COMPLETE", case["corpus"], length, results.get("paired"), flush=True)
    report["complete"] = True
    save(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model","prompt-artifact","corpus","output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--policy", choices=TENSOR_CORE_PREFILL_POLICIES[1:], default="mlp")
    parser.add_argument("--lengths", type=int, nargs="+", default=DEFAULT_LENGTHS)
    parser.add_argument("--profile", choices=("control","candidate"))
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(args.output.suffix+".tmp").exists():
        parser.error("Choose a new output")
    if args.profile and len(args.lengths) != 1:
        parser.error("Profiling requires exactly one length")
    if min(args.lengths) <= 0:
        parser.error("Provide positive prompt lengths")
    run(args)
