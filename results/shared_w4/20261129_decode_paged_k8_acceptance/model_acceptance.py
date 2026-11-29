"""One loaded 27B, real Attention inputs, and steady raw Decode K8 A/B."""
import argparse
from dataclasses import replace
from functools import partial
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from attention_teacher import collect
from epilogue_probe import PagedK8
from mini_llm.attention.fused_gather import COMPACT_KV_MIN_BUCKET_TOKENS, FusedGatherAttention
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, PagedAttention, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.ops.int4_linear import Int4Linear
from mini_llm.sampling_params import SamplingParams
from preflight import capture, paired_timings
from raw_decode import NEW_TOKENS, metrics, save
from shared_w4 import load_linears_and_dense
from stage_probe import errors
from workload import CONFIG_SHA, MODEL_SHA, sha256

POST_NORM = (False, False, True)
PROBE_STEPS = (2, 25, 174, 175, 239)
PAIRS = 4


class PagedK8Attention(FusedGatherAttention):
    def __init__(self, library):
        super().__init__(compact_kv=True, varlen_kv=True, split_attention_v=True)
        self.ops = PagedK8(library)
        self.split = False
        self.record = False
        self.layers = {}
        self.captured_k8_calls = 0

    def _split_value_sdpa(self, q, keys, values, meta, tokens):
        if not self.split:
            return super()._split_value_sdpa(q, keys, values, meta, tokens)
        self.captured_k8_calls += 1
        return self._candidate(q, keys, values, meta)

    def _candidate(self, q, keys, values, meta):
        assert q.shape == (1, 24, 256)
        assert keys.shape == values.shape and keys.shape[1:] == (16, 4, 256)
        assert meta.seq_lens.dtype == meta.block_table.dtype == torch.int32
        assert keys.dtype == values.dtype == q.dtype == torch.bfloat16
        return self.ops(q.contiguous(), (keys, values), meta, merge=POST_NORM)

    def _decode_attention(self, q, k, v, layer, meta, cache):
        out = super()._decode_attention(q, k, v, layer, meta, cache)
        if self.record:
            assert meta.block_table.shape[1] * cache.config.block_size >= COMPACT_KV_MIN_BUCKET_TOKENS
            self.layers[layer] = (q, k, v, meta, cache, out)
        return out


def build(model_dir, weights, attention):
    config = Qwen35Config.from_path(model_dir)
    with torch.device("meta"):
        model = Qwen35ForCausalLM(config, attention)
    loaded = load_linears_and_dense(
        model, weights, "cuda", expected_linears=496, linear_backend="cuda",
        gemm_backend="ordered_prefill_gdn_ab", symmetric_vec4=True, paired_down=True,
        paired_gate_up=True, gdn_lane_pack=True, packed_lm_head=True,
    )
    for module in model.modules():
        if isinstance(module, MLP):
            module.prepare_stacked_gate_up(rowpair=True)
            module.fuse_gate_up = True
        if isinstance(module, GatedDeltaNet):
            module.fuse_decode_conv = True
            module.prepare_stacked_ab()
            module.prepare_stacked_qkv_z()
            module.fuse_qkv_z = True
            module.prepare_fused_ab_gates()
            module.fuse_ab_gates = True
        if isinstance(module, PagedAttention):
            module.prepare_stacked_qkv()
            module.fuse_qkv = True
        if isinstance(module, RMSNorm):
            module.fuse_decode_norm = module.fuse_gdn_norm = True
    return model, config, loaded


def assemble(model, config, ids):
    blocks = ceil((len(ids) + NEW_TOKENS - 1) / 16)
    engine = assemble_hybrid_engine(model, config, block_size=16, num_blocks=blocks,
                                    max_num_batched_tokens=128)
    engine.model_runner.enable_decode_graph(max_blocks=blocks, warmup_steps=2, max_window_steps=1, reuse=True)
    return engine


def check_request(model, engine, seq, before, count, ids):
    runner = engine.model_runner
    stats = {key: value - before[key] for key, value in runner.decode_graph_stats.items()}
    assert stats["replays"] == count - 1 and stats["eager_fallbacks"] == ceil(len(ids) / 128)
    assert stats["discarded_tokens"] == 0
    assert not (seq.block_table or runner.gdn_states.seq_to_slot or runner._graph_sessions
                or engine.scheduler.block_manager.used_block_ids)
    assert all(not m.reference_calls for m in model.modules() if isinstance(m, Int4Linear))
    return stats


def run_request(model, engine, name, ids, count, seq_id, *, diagnostic=False, sample=None):
    runner = engine.model_runner
    old_check = runner._check_logits
    runner.check_finite = diagnostic
    checked = 0
    before = runner.decode_graph_stats.copy()

    def check(logits):
        nonlocal checked
        old_check(logits)
        checked += 1

    runner._check_logits = check if diagnostic else old_check
    sampling = SamplingParams(temperature=0)
    seq = Sequence(seq_id, name, ids.copy(), max_new_tokens=count)
    timestamps = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter_ns()
    try:
        engine.add_request(seq)
        while not seq.is_finished:
            tokens = engine.step(sampling)["sampled_tokens"]
            stamps = [perf_counter_ns() - start] * len(tokens)
            timestamps.extend(stamps)
            if sample is not None and stamps and len(timestamps) in PROBE_STEPS:
                sample(len(timestamps))
    finally:
        runner._check_logits = old_check
    assert len(timestamps) == count and all(b > a for a, b in zip(timestamps, timestamps[1:]))
    stats = check_request(model, engine, seq, before, count, ids)
    if diagnostic:
        assert checked == ceil(len(ids) / 128) + count - 1
    return dict(ids=seq.output_token_ids, graph=stats, finite_checks=checked,
                peak_bytes=torch.cuda.max_memory_allocated(), timestamps_ns=timestamps)


def real_layer_probe(attention, model, config, ids, expected):
    engine = assemble(model, config, ids)
    attention.split = False
    attention.record = True
    rows = []
    timing = None

    def sample(index):
        nonlocal timing
        assert len(attention.layers) == 16
        for layer, (q, k, v, meta, cache, captured) in sorted(attention.layers.items()):
            adjusted = replace(meta, seq_lens=meta.seq_lens - 1)
            assert int(adjusted.seq_lens[0]) == len(ids) + index - 1
            pools = cache.get_layer_cache(layer)
            for pool, current in zip(pools, (k, v), strict=True):
                stored = pool.flatten(0, 1).index_select(0, meta.slot_mapping)
                assert torch.equal(stored, current)
            slots = adjusted.block_table.shape[1] * 16
            baseline = partial(FusedGatherAttention._split_value_sdpa, q, *pools, adjusted, slots)
            candidate = partial(attention._candidate, q, *pools, adjusted)
            control, alt = baseline(), candidate()
            assert torch.equal(captured.view(torch.int16), control.view(torch.int16))
            rows.append(dict(layer=layer, output_index=index, length=int(adjusted.seq_lens[0]),
                             **errors(control, alt)))
            if index == 175 and timing is None:
                calls = {"current": baseline, "paged_k8_post_norm": candidate}
                graphs = {name: capture(call) for name, call in calls.items()}
                for name, (graph, output) in graphs.items():
                    graph.replay()
                    eager = control if name == "current" else alt
                    assert torch.equal(output.view(torch.int16), eager.view(torch.int16))
                timing = dict(length=int(adjusted.seq_lens[0]), layer=layer,
                              samples=paired_timings({name: graph for name, (graph, _) in graphs.items()}))

    try:
        observed = run_request(model, engine, "wiki2048", ids, 240, 0, diagnostic=True, sample=sample)
        assert observed["ids"] == expected[:240] and observed["graph"]["captures"] == 1
        assert len(rows) == len(PROBE_STEPS) * 16 and timing is not None
    finally:
        attention.record = False
        attention.layers.clear()
        engine.model_runner.clear_decode_graph_cache()
    return dict(rows=rows, graph=observed["graph"], paired_timing=timing)


def compare_teacher(model, config, attention, name, ids, teacher):
    blocks = ceil((len(ids) + NEW_TOKENS - 1) / 16)
    a, a_ids, ag = collect(model, config, attention, name, ids, teacher, split=False, blocks=blocks)
    b, b_ids, bg = collect(model, config, attention, name, ids, teacher, split=True, blocks=blocks)
    assert all(not m.reference_calls for m in model.modules() if isinstance(m, Int4Linear))
    assert a_ids == teacher[1:]
    steps = [dict(output_index=i, reference_id=ta, candidate_id=tb, **errors(x, y))
             for i, (x, y, ta, tb) in enumerate(zip(a, b, a_ids, b_ids, strict=True), start=2)]
    return dict(steps=steps, graph=dict(reference=ag, candidate=bg),
                first_argmax_difference=next((row["output_index"] for row in steps
                                               if row["reference_id"] != row["candidate_id"]), None))


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
    prior, heldout, micro = [json.loads(path.read_text()) for path in (args.baseline, args.heldout, args.micro)]
    assert prior["complete"] and prior["graph_window"] == 1 and prior["timed_output_boundary"] == [33, 240]
    assert prior["model_sha256"] == heldout["model_sha256"] == MODEL_SHA
    assert prior["config_sha256"] == heldout["config_sha256"] == CONFIG_SHA
    assert prior["corpus_sha256"] == heldout["corpus_sha256"]
    assert micro["complete"] and micro["graph_timings"]["k8_k8"]["paired_drop_pct"] > 0
    assert all(row["different"] == 0 for row in micro["merge_ablations"]["post_norm"])
    weights = args.model / "model.safetensors"
    assert sha256(weights) == MODEL_SHA and sha256(args.model / "config.json") == CONFIG_SHA
    attention = PagedK8Attention(args.library)
    model, config, loaded = build(args.model, weights, attention)
    assert loaded == prior["loaded"]
    report = dict(complete=False, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA, loaded=loaded,
                  corpus_sha256=prior["corpus_sha256"], candidate_binary_sha256=sha256(args.library),
                  old_measurement_sha256=sha256(args.baseline), cases={}, timed_output_boundary=[33, 240])
    prompts = prior["prompts"]
    expected = {name: case["trials"][0]["token_ids"] for name, case in prior["cases"].items()}
    assert sorted(map(len, prompts.values())) == [128, 2048]
    report["real_attention"] = real_layer_probe(attention, model, config, prompts["wiki2048"], expected["wiki2048"])
    save(args.output, report)
    print("REAL_ATTENTION_COMPLETE", len(report["real_attention"]["rows"]), flush=True)
    seq_id = 0
    cases = {"wiki2048": prompts["wiki2048"], **heldout["prompts"], "repeat128": prompts["repeat128"]}
    for name, ids in cases.items():
        fixed = name in prompts
        count = NEW_TOKENS if fixed else 128
        engines = [assemble(model, config, ids) for _ in range(2)]

        def run_arm(arm, diag, *, warm=False):
            nonlocal seq_id
            attention.split = bool(arm)
            seq_id += 1
            result = run_request(model, engines[arm], name, ids, 40 if warm else count, seq_id, diagnostic=diag)
            captured = diag or warm
            assert (result["graph"]["captures"], result["graph"]["reuses"]) == (
                int(captured), int(not captured),
            ), result["graph"]
            return result

        try:
            a, b = run_arm(0, True), run_arm(1, True)
            assert a["graph"]["captures"] == b["graph"]["captures"] == 1
            if fixed:
                assert a["ids"] == expected[name]
            first = next((i for i, (x, y) in enumerate(zip(a["ids"], b["ids"], strict=True), 1) if x != y), None)
            case = dict(prompt_ids=ids, reference=a, candidate=b, first_token_difference=first)
            report["cases"][name] = case
            save(args.output, report)
            print("FREE_DECODE_COMPLETE", name, first, flush=True)
            if fixed and first is None:
                # Finiteness diagnostics use a distinct Graph cache key.
                # Seed the uninstrumented Graph before formal timing.
                case["graph_seed"] = [run_arm(arm, False, warm=True) for arm in (0, 1)]
                assert all(row["ids"] == expected[name][:40] for row in case["graph_seed"])
                paired = []
                case["completed_pairs"] = paired
                for index in range(PAIRS):
                    pair = {}
                    for arm in ((0, 1) if index % 2 == 0 else (1, 0)):
                        row = run_arm(arm, False)
                        assert row["ids"] == expected[name]
                        row.update(metrics(row["timestamps_ns"]))
                        pair[arm] = row
                    paired.append([pair[0], pair[1]])
                    print("STEADY_PAIR", name, index + 1, pair[0]["tpot_ms"], pair[1]["tpot_ms"], flush=True)
                    save(args.output, report)
                del case["completed_pairs"]
                drops = [100 * (1 - b["tpot_ms"] / a["tpot_ms"]) for a, b in paired]
                case["performance"] = dict(
                    pairs=paired, median_paired_drop_pct=median(drops), wins=sum(d > 0 for d in drops),
                    reference_tpot_ms=median(a["tpot_ms"] for a, _ in paired),
                    candidate_tpot_ms=median(b["tpot_ms"] for _, b in paired),
                )
                save(args.output, report)
        finally:
            for engine in engines:
                engine.model_runner.clear_decode_graph_cache()
        del engine, engines
        case["teacher"] = compare_teacher(model, config, attention, name, ids, a["ids"])
        save(args.output, report)
        print("TEACHER_COMPLETE", name, case["teacher"]["first_argmax_difference"], flush=True)
    assert attention.captured_k8_calls > 0
    report.update(complete=True, candidate_route_python_calls=attention.captured_k8_calls)
    save(args.output, report)
    print("PAGED_K8_MODEL_ACCEPTANCE_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "library", "baseline", "heldout", "micro", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    run(args)
