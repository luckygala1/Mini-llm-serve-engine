"""Check the ordinary Conv pack CLI and its steady Decode measurements."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
from statistics import median


def import_checks():
    path = Path(__file__).resolve().parent.parent / "20261129_decode_gdn_ab_stream" / "verify_model.py"
    spec = spec_from_file_location("decode_checks", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify(base, cli, mini):
    checks = import_checks()
    assert cli["fused_gdn_conv_pack"] == cli["fused_gdn_ab_gates"] == cli["stacked_gdn_qkv_z"] == 48
    assert cli["gdn_ab_stream"] and cli["paged_k8_decode"] and cli["graph_reuse"]
    assert mini["fused_gdn_conv_pack"] and mini["complete"] and not mini["profile"] and mini["gdn_ab_stream"]
    for key in ("model_sha256", "config_sha256", "corpus_sha256", "loaded"):
        assert base[key] == cli[key] == mini[key]
    assert mini["prompts"] == base["prompts"]
    assert mini["timed_output_boundary"] == base["timed_output_boundary"] == [33, 240]
    assert cli["prompt_ids"] == base["prompts"]["wiki2048"]
    expected_cli = base["cases"]["wiki2048"]["trials"][0]["token_ids"][:20]
    assert len(cli["trials"]) == 6
    for i, row in enumerate([cli["graph_seed"], *cli["trials"]]):
        assert row["token_ids"] == expected_cli
        keys = ("captures", "reuses", "replays", "eager_fallbacks", "discarded_tokens")
        assert [row["graph"][k] for k in keys] == [int(i < 2), int(i >= 2), 19, 16, 0]

    results = {}
    assert set(mini["cases"]) == set(base["prompts"])
    for case, rows in mini["cases"].items():
        expected = base["cases"][case]["trials"][0]["token_ids"]
        prefill = math.ceil(len(base["prompts"][case]) / 128)
        assert len(rows["trials"]) == 3
        samples = [checks.check_request(trial, expected, prefill, seed=False) for trial in rows["trials"]]
        for trial, tpot in zip(rows["trials"], samples, strict=True):
            assert math.isclose(trial["tpot_ms"], tpot, rel_tol=1e-12)
        results[case] = dict(samples_ms=samples, median_tpot_ms=median(samples), tok_per_s=1000 / median(samples))
    return dict(cli_trials=len(cli["trials"]), cases=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "cli", "mini"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = [json.loads(p.read_text()) for p in (args.baseline, args.cli, args.mini)]
    print(json.dumps(verify(*rows), indent=2, allow_nan=False))
