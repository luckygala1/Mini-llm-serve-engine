"""One-time, hash-checked source migration; no builds, Git operations or GPU use."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

PIN = "e791c610cdc0fabde85b6f29abd0613c468dfc95"
SOURCES = {
    "int4_gemv.cu": ("experiments/kernel/qwen-38-int4-gemv.cu", "86187c977551913519fcea469f50075f1df52114"),
    "int4_gemm.cu": ("experiments/kernel/qwen-38-int4-gemm.cu", "af1d3fef8c2feadb35fc35dd9556af3a6527cabf"),
    "int4_bn_tile.cu": ("experiments/v2e_bn_tile_test/v2e_bn_tile_test/qwen-38-int4-gemm-bn-tile.cu", "293828d3a33ac0dc330086a17c56e0d10ff628fc"),
}


def git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def migrate(source: Path, destination: Path) -> dict:
    pending, manifest = {}, {"repository": "luckygala1/ada-sprint", "commit": PIN, "files": {}}
    # Validate all sources and destinations before writing any file.
    for target, (relative, expected) in SOURCES.items():
        data = (source / relative).read_bytes()
        if git_blob_sha(data) != expected:
            raise RuntimeError(f"Source differs from reviewed blob: {relative}. Preserve local edits; review first.")
        path = destination / target
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Refusing to overwrite changed destination {path}")
        pending[target] = data
        manifest["files"][target] = {"source": relative, "git_blob_sha": expected,
                                       "sha256": hashlib.sha256(data).hexdigest()}
    text = json.dumps(manifest, indent=2) + "\n"
    manifest_path = destination / "SOURCE_MANIFEST.json"
    if manifest_path.exists() and manifest_path.read_text() != text:
        raise FileExistsError(f"Changed manifest: {manifest_path}")
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in pending.items():
        path = destination / name
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
    if not manifest_path.exists():
        with manifest_path.open("x") as f:
            f.write(text)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(migrate(args.source, root / "csrc/adasprint"), indent=2))


if __name__ == "__main__":
    main()
