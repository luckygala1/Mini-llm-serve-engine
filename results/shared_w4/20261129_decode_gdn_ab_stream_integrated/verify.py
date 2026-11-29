"""Validate the regular GDN stream CLI, raw Decode samples, and replay profile."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
from statistics import median


SHARED = Path(__file__).resolve().parent.parent


def read(path):
    return json.loads(path.read_text())


def check_graph(event, steps, expected_prefill, *, captures, reuses):
    keys = ("captures", "reuses", "replays", "eager_fallbacks", "discarded_tokens")
    assert [event[key] for key in keys] == [captures, reuses, steps, expected_prefill, 0]


def verify(base, cli, mini, profile, streams):
    from_path = SHARED / "20261129_decode_gdn_ab_stream" / "verify_model.py"
    spec = spec_from_file_location("gdn_stream_checks", from_path)
    checks = module_from_spec(spec)
    spec.loader.exec_module(checks)

    assert cli["gdn_ab_stream"] and cli["fused_gdn_ab_gates"] == 48
    assert cli["paged_k8_decode"] and cli["graph_reuse"]
    assert mini["complete"] and not mini["profile"] and mini["gdn_ab_stream"]
    assert profile["complete"] and profile["profile"]
    for key in ("model_sha256", "config_sha256", "loaded"):
        assert base[key] == cli[key] == mini[key] == profile[key]
    assert cli["corpus_sha256"] == mini["corpus_sha256"] == base["corpus_sha256"]
    assert cli["prompt_ids"] == base["prompts"]["wiki2048"]
    expected_cli = base["cases"]["wiki2048"]["trials"][0]["token_ids"][:20]
    assert cli["graph_seed"]["token_ids"] == expected_cli
    check_graph(cli["graph_seed"]["graph"], 19, 16, captures=1, reuses=0)
    assert len(cli["trials"]) == 6
    for i, trial in enumerate(cli["trials"]):
        assert trial["token_ids"] == expected_cli
        check_graph(trial["graph"], 19, 16, captures=int(i == 0), reuses=int(i > 0))

    results = {}
    assert mini["timed_output_boundary"] == base["timed_output_boundary"] == [33, 240]
    assert mini["prompts"] == base["prompts"]
    assert set(mini["cases"]) == set(base["prompts"])
    for name, case in mini["cases"].items():
        input_ids = base["prompts"][name]
        expected = base["cases"][name]["trials"][0]["token_ids"]
        steps = math.ceil(len(input_ids) / 128)
        assert case["diagnostic"]["token_ids"] == expected[:40]
        assert case["graph_seed"]["token_ids"] == expected[:40]
        for tag in ("diagnostic", "graph_seed"):
            check_graph(case[tag]["graph"], 39, steps, captures=1, reuses=0)
        samples = []
        assert len(case["trials"]) == 3
        for trial in case["trials"]:
            value = checks.check_request(trial, expected, steps, seed=False)
            assert math.isclose(value, trial["tpot_ms"], rel_tol=1e-12)
            samples.append(value)
        results[name] = dict(tpot_ms=samples, median_tpot_ms=median(samples), tok_per_s=1000 / median(samples))

    traced = profile["cases"]["repeat128"]
    assert traced["capture_aux_launches"] == {"warmup": 96, "capture": 48}
    assert traced["input_ids"] == base["prompts"]["repeat128"]
    checks.check_request(traced["captured"], base["cases"]["repeat128"]["trials"][0]["token_ids"], 1, seed=False)
    return dict(cli_trials=len(cli["trials"]), cases=results, stream_evidence=checks.verify_streams(streams))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "cli", "mini", "profile", "streams"):
        parser.add_argument(name, type=Path)
    opts = parser.parse_args()
    data = [read(path) for path in (opts.baseline, opts.cli, opts.mini, opts.profile, opts.streams)]
    print(json.dumps(verify(*data), indent=2, allow_nan=False))
