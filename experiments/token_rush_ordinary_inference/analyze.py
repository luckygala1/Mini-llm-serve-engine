"""Check the fixed raw Decode window and add full response medians."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys


root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "results/shared_w4/20261129_decode_same_batch"))
from compare_decode import analyze


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    files = [out / (engine + ".json") for engine in ("mini", "vllm", "sglang")]
    comparison = analyze(files)
    for path in files:
        report = json.loads(path.read_text())
        for context, row in report["cases"].items():
            stats = comparison["cases"][context][report["engine"]]
            e2e = [t["timestamps_ns"][-1]/1e6 for t in row["trials"]]
            stats.update(e2e_ms=e2e, median_e2e_ms=median(e2e))
    print(json.dumps(comparison, indent=2, allow_nan=False))
