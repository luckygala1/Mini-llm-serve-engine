"""Retest the corrected tile recurrence in the 27B steady Decode harness."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch

from mini_llm.attention.fused_gather import FusedGatherAttention
from model_acceptance import assemble, build, compare_teacher, real_layer_probe, run_request
from raw_decode import NEW_TOKENS, metrics, save
from tail_epilogue import TailAttention
from workload import CONFIG_SHA, MODEL_SHA, sha256

VARIANT = "fused_carry_native_final"


class ExactK8Attention(TailAttention):
    def __init__(self, library):
        super().__init__(library)
        self.mode = VARIANT
        self.long_route_calls = 0

    def _candidate(self, q, keys, values, meta):
        return self.evaluate(q, keys, values, meta, (VARIANT,))[0][VARIANT]

    def _split_value_sdpa(self, q, keys, values, meta, tokens):
        if not self.split:
            return FusedGatherAttention._split_value_sdpa(q, keys, values, meta, tokens)
        self.long_route_calls += 1
        return self._candidate(q, keys, values, meta)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
    prior, tail, older = [json.loads(path.read_text()) for path in (args.baseline, args.tail, args.prior)]
    for doc in (prior, tail, older):
        assert doc["complete"] and doc["model_sha256"] == MODEL_SHA and doc["config_sha256"] == CONFIG_SHA
    assert tail["full_candidate"] == VARIANT
    assert len(tail["teacher"]["candidate_exact_snapshots"]["rows"]) == 255
    assert all(row["different"] == 0 for row in tail["teacher"]["candidate_exact_snapshots"]["rows"])
    binary_sha = sha256(args.library)
    assert binary_sha == tail["candidate_binary_sha256"] == older["candidate_binary_sha256"]
    assert prior["timed_output_boundary"] == older["timed_output_boundary"] == [33, 240]
    weights = args.model / "model.safetensors"
    assert sha256(weights) == MODEL_SHA and sha256(args.model / "config.json") == CONFIG_SHA
    attention = ExactK8Attention(args.library)
    model, config, loaded = build(args.model, weights, attention)
    assert loaded == prior["loaded"] == older["loaded"]
    report = dict(complete=False, candidate=VARIANT, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA, loaded=loaded,
                  corpus_sha256=prior["corpus_sha256"], candidate_binary_sha256=binary_sha,
                  old_measurement_sha256=sha256(args.baseline), diagnosis_sha256=sha256(args.tail),
                  cases={}, timed_output_boundary=[33, 240])
    names = ("wiki2048", "wiki_row0_0", "wiki_row2_1024", "repeat128")
    assert set(names) == set(older["cases"])
    known = prior["cases"]["wiki2048"]["trials"][0]["token_ids"]
    report["real_attention"] = real_layer_probe(attention, model, config, prior["prompts"]["wiki2048"], known)
    measured_ops = report["real_attention"]["paired_timing"]["samples"]
    measured_ops[VARIANT] = measured_ops.pop("paged_k8_post_norm")
    save(args.output, report)
    print("EXACT_REAL_ATTENTION", len(report["real_attention"]["rows"]), flush=True)

    seq_id = 0
    for name in names:
        earlier = older["cases"][name]
        ids = earlier["prompt_ids"]
        target = earlier["reference"]["ids"]
        measured = name in prior["prompts"]
        count = NEW_TOKENS if measured else 128
        assert len(target) == count
        if measured:
            assert ids == prior["prompts"][name] and target == prior["cases"][name]["trials"][0]["token_ids"]
        teacher = compare_teacher(model, config, attention, name, ids, target)
        exact = all(row["different"] == 0 for row in teacher["steps"])
        case = dict(prompt_ids=ids, teacher=teacher, teacher_bitwise_equal=exact)
        report["cases"][name] = case
        save(args.output, report)
        print("EXACT_TEACHER", name, sum(row["different"] == 0 for row in teacher["steps"]), count - 1, flush=True)
        engines = [assemble(model, config, ids) for _ in range(2)]

        def request(arm, *, diagnostic=False, warmup=False):
            nonlocal seq_id
            attention.split = bool(arm)
            seq_id += 1
            result = run_request(model, engines[arm], name, ids, 40 if warmup else count, seq_id,
                                 diagnostic=diagnostic)
            capture = diagnostic or warmup
            assert (result["graph"]["captures"], result["graph"]["reuses"]) == (
                int(capture), int(not capture),
            ), result["graph"]
            return result

        try:
            calls_before = attention.long_route_calls
            a, b = request(0, diagnostic=True), request(1, diagnostic=True)
            assert (attention.long_route_calls > calls_before) == (len(ids) == 2048)
            assert a["ids"] == target
            different = next((i for i, (x, y) in enumerate(zip(a["ids"], b["ids"], strict=True), 1)
                              if x != y), None)
            case.update(reference=a, candidate=b, first_token_difference=different)
            save(args.output, report)
            print("EXACT_FREE_DECODE", name, different, flush=True)
            if measured and exact and different is None:
                case["graph_seed"] = [request(arm, warmup=True) for arm in (0, 1)]
                assert all(row["ids"] == target[:40] for row in case["graph_seed"])
                paired = []
                case["completed_pairs"] = paired
                for turn in range(4):
                    pair = {}
                    for arm in ((0, 1) if turn % 2 == 0 else (1, 0)):
                        row = request(arm)
                        assert row["ids"] == target
                        row.update(metrics(row["timestamps_ns"]))
                        pair[arm] = row
                    paired.append([pair[0], pair[1]])
                    save(args.output, report)
                    print("EXACT_PAIR", name, turn + 1, pair[0]["tpot_ms"], pair[1]["tpot_ms"], flush=True)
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
    report.update(complete=True, candidate_route_python_calls=attention.long_route_calls)
    save(args.output, report)
    print("K8_EXACT_MODEL_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "library", "baseline", "tail", "prior", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    run(args)
