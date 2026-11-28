"""Separate optimized projections and remaining scalar CUDA projections by trace."""
from collections import defaultdict
import json
from pathlib import Path

manifest = json.loads(Path("projection_manifest.json").read_text())
rows = json.loads(Path("kernels.json").read_text())
measurements = defaultdict(lambda: {"projections": set(), "calls": 0, "ms": 0})
for row in rows:
    name = row["module"]
    if name is None:
        continue
    backend = manifest[name]["backend"]
    role = ".".join(name.split(".")[-2:])
    key = f"{role}/{backend}"
    item = measurements[key]
    item["projections"].add(name)
    item["calls"] += 1
    item["ms"] += (row["end_ns"]-row["start_ns"])/1e6
assert len(manifest) == 497
assert sum(v["backend"] == "unpack_bf16" for v in manifest.values()) == 264
for item in measurements.values():
    item["projections"] = len(item["projections"])
print(json.dumps(dict(sorted(measurements.items(),key=lambda kv:-kv[1]["ms"])),indent=2))
