"""Verify and summarize common steady raw-decode boundaries across engines."""
import argparse
import json
from math import isclose
from pathlib import Path
from statistics import median


def first_difference(left, right):
    return next((i for i,(a,b) in enumerate(zip(left,right),1) if a!=b), None)


def analyze(files):
    rows = [json.loads(path.read_text()) for path in files]
    mini = rows[0]
    assert mini["engine"] == "mini"
    def label(row):
        if row.get("attention") == "SplitPagedAttention":
            assert row["engine"] == "mini"
            return "mini_split_paged"
        return row["engine"]

    assert len({label(row) for row in rows}) == len(rows)
    for row in rows:
        assert row["complete"] and not row.get("profile", False)
        assert all(row[key] == mini[key] for key in
                   ("model_sha256", "config_sha256", "timed_output_boundary", "prompts", "kv_dtype"))
    first, last = mini["timed_output_boundary"]
    result = {}
    for case in mini["cases"]:
        baseline_tokens = mini["cases"][case]["trials"][0]["token_ids"]
        case_output = {}
        for row in rows:
            name = label(row)
            trials = row["cases"][case]["trials"]
            assert len(trials) == len(mini["cases"][case]["trials"]) >= 3
            tokens = trials[0]["token_ids"]
            assert len(tokens) == len(baseline_tokens) == 256
            for trial in trials:
                assert len(trial["token_ids"]) == 256
                if name == "sglang":
                    warmup = row["cases"][case]["warmup"]["token_ids"]
                    assert first_difference(trial["token_ids"],warmup) == trial["first_difference_vs_warmup"]
                else:
                    assert trial["token_ids"] == tokens
                stamps = trial["timestamps_ns"]
                assert len(stamps) == len(tokens) and all(a < b for a,b in zip(stamps,stamps[1:]))
                tpot = (stamps[last-1]-stamps[first-1])/(last-first)/1e6
                assert isclose(tpot, trial["tpot_ms"]) and isclose(1000/tpot, trial["tok_per_s"])
                assert trial["steady_steps"] == last-first
                if row["engine"] == "mini":
                    assert trial["graph"]["captures"] == 0 and trial["graph"]["reuses"] == 1
                    assert trial["graph"]["replays"] == 255
            differences = [first_difference(t["token_ids"],baseline_tokens) for t in trials]
            latencies = [t["tpot_ms"] for t in trials]
            case_output[name] = dict(median_tpot_ms=median(latencies),
                median_tok_per_s=median(t["tok_per_s"] for t in trials), tpot_ms_all=latencies,
                min_tpot_ms=min(latencies), max_tpot_ms=max(latencies),
                median_ttft_ms=median(t["ttft_ms"] for t in trials),
                first_differing_output_vs_mini=differences[0],
                per_trial_first_difference_vs_mini=differences,
                repeat_greedy_equal=all(t["token_ids"]==tokens for t in trials))
        result[case] = case_output
    return dict(model_sha256=mini["model_sha256"], config_sha256=mini["config_sha256"],
                timed_output_boundary=[first,last], cases=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.files),indent=2))
