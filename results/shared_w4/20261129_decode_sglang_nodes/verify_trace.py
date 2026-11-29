"""Verify matched outputs and 32 CUDA Graph replays in the Mini/SGLang profiles."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path


def load_script(path):
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify(baseline, mini, sglang, sglang_log):
    case = "repeat128"
    ids = baseline["prompts"][case]
    expected = baseline["cases"][case]["trials"][0]["token_ids"]
    assert mini["complete"] and sglang["complete"] and mini["profile"] and sglang["profile"]
    assert mini["prompts"] == {case: ids} and sglang["prompt"] == ids and len(ids) == 128
    for field in ("model_sha256", "config_sha256"):
        assert mini[field] == sglang[field] == baseline[field]
    trial, = mini["cases"][case]["trials"]
    assert len(expected) == 256 and trial["token_ids"] == expected
    assert sglang["warmup"]["token_ids"] == sglang["captured"]["token_ids"] == expected
    assert sglang["profile_after_output"] == 33 and sglang["graph_steps_requested"] == 32
    first = sglang["absolute_profile_first_forward"]
    assert first == 290
    assert sglang_log.count(f"SGLANG_PROFILE_START forward={first} decode=33 batch=1") == 1
    assert sglang_log.count(f"SGLANG_PROFILE_STOP forward={first + 32} decode=65 batch=1") == 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "run", "shared"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    read = lambda path: json.loads(path.read_text())
    verify(read(args.baseline), read(args.run / "mini.json"), read(args.run / "sglang.json"),
           (args.run / "sglang.log").read_text())
    graph = load_script(args.shared / "20261128_raw_decode_baseline" / "analyze_nodes.py")
    timeline = load_script(args.shared / "20261129_decode_mini_vllm_nodes" / "compare_traces.py")
    report = {}
    for name in ("mini", "sglang"):
        sqlite = args.run / f"{name}.sqlite"
        nodes = graph.analyze(sqlite)
        assert nodes["replays"] == 32
        (args.run / f"{name}_nodes.json").write_text(json.dumps(nodes, indent=2, allow_nan=False) + "\n")
        report[name] = timeline.analyze(sqlite, nodes, [], [])
    print(json.dumps(report, indent=2, allow_nan=False))
