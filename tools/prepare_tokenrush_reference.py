#!/usr/bin/env python3
"""Explicitly fetch or import one SHA-verified Token Rush reference source file.

No dependencies are installed and no upstream code executes. The benchmark
loads only its pinned GEMV definitions later, when explicitly selected.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
from reference_backends.tokenrush import (  # noqa: E402
    DEFAULT_REFERENCE_SOURCE, UPSTREAM_COMMIT, UPSTREAM_SHA256, UPSTREAM_URL,
    verify_source,
)


def _exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _install(data: bytes, destination: Path) -> bool:
    """Publish complete verified bytes atomically without replacing any file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.", dir=destination.parent, delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            # Same-directory hard linking is atomic and fails if a destination
            # appeared after the initial check. os.replace would overwrite it.
            os.link(temporary, destination)
        except FileExistsError:
            verify_source(destination)
            return False
        return True
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        help="Import this existing local quant.py instead of downloading")
    parser.add_argument("--output", type=Path, default=DEFAULT_REFERENCE_SOURCE,
                        help="Destination file; a mismatching existing file is never overwritten")
    args = parser.parse_args()
    destination = args.output.expanduser().absolute()
    try:
        if _exists(destination):
            verify_source(destination)
            status = "reused_verified_file"
        else:
            if args.source is not None:
                data = verify_source(args.source.expanduser())
            else:
                request = urllib.request.Request(
                    UPSTREAM_URL, headers={"User-Agent": "mini-llm-reference-preparation"},
                )
                with urllib.request.urlopen(request, timeout=30) as response:
                    data = response.read(1_048_577)
                if len(data) > 1_048_576:
                    raise ValueError("Unexpectedly large Token Rush reference download")
                actual = hashlib.sha256(data).hexdigest()
                if actual != UPSTREAM_SHA256:
                    raise ValueError(
                        f"Downloaded source SHA256 mismatch: expected {UPSTREAM_SHA256}, "
                        f"got {actual}; no reference file was written"
                    )
            created = _install(data, destination)
            verify_source(destination)
            status = "installed_verified_file" if created else "reused_verified_file"
        print(json.dumps({
            "status": status, "path": str(destination), "commit": UPSTREAM_COMMIT,
            "sha256": UPSTREAM_SHA256, "upstream_url": UPSTREAM_URL,
        }, indent=2))
        return 0
    except (OSError, ValueError) as exc:
        print(f"Reference preparation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
