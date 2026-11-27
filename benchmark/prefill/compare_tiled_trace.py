"""Compare the original 128-row ordered trace with its MLP-tiled successor."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def read_trace(directory, tiled):
    manifest = json.loads((directory / "projection_manifest.json").read_text())
    modules = {m["name"]: m for m in manifest["modules"]}
    if len(modules) != 401 or len(manifest["modules"]) != 401 or len(manifest["prompt_ids"]) != 128:
        raise ValueError("Expected the 401-linear checkpoint and 128 prompt rows")
    kernels = json.loads((directory / "kernels.json").read_text())
    seen = Counter()
    durations = defaultdict(int)
    for row in kernels:
        duration = row["end_ns"] - row["start_ns"]
        if duration <= 0:
            raise ValueError("Nonpositive kernel duration")
        if "gemm_bn_kernel" not in row["kernel"]:
            durations["other"] += duration
            continue
        name = row["module"]
        module = modules[name]
        role = ".".join(name.split(".")[-2:])
        use_bm32 = tiled and role in {"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}
        rows = module["rows"]
        bm = 32 if use_bm32 else 16
        expected_grid = [(module["n"] + 31) // 32, (rows + bm - 1) // bm]
        if row["grid"] != expected_grid:
            raise ValueError(f"{name} grid {row['grid']} differs from expected {expected_grid}")
        if use_bm32 and (rows != 128 or module["backend"] != "ordered_mlp_tiled"):
            raise ValueError(f"Unexpected BM32 route for {name}")
        ordered = module["backend"] in {"ordered_bn32", "ordered_mlp_tiled"}
        if ordered != ("ordered_gemm_bn_kernel" in row["kernel"]):
            raise ValueError(f"Unexpected kernel implementation for {name}")
        seen[name] += 1
        durations[role] += duration
    if set(seen) != set(modules) or max(seen.values()) != 1:
        raise ValueError("Each projection must launch exactly one GEMM")
    geometry = {name: (m["rows"], m["n"], m["k"]) for name, m in modules.items()}
    return manifest, geometry, durations


def compare(original, tiled):
    a, geometry_a, old = read_trace(original, False)
    b, geometry_b, new = read_trace(tiled, True)
    if geometry_a != geometry_b or any(a[k] != b[k] for k in ("prompt_ids", "token_ids", "checkpoint_index_sha256")):
        raise ValueError("Comparison differs in geometry, checkpoint, prompt or output")
    if len(b["token_ids"]) != 1 or sum(m["backend"] == "ordered_mlp_tiled" for m in b["modules"]) != 192:
        raise ValueError("Expected one generated ID and 192 tiled MLP projections")
    return {role: dict(original_ms=old[role]/1e6, tiled_ms=new[role]/1e6,
                       tiled_share_pct=100*new[role]/sum(new.values()))
            for role in sorted(new, key=new.get, reverse=True)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("tiled", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.original, args.tiled), indent=2))
