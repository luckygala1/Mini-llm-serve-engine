"""Summarize observed kernels in a single Prefill-to-first-token Nsight capture."""

import argparse
import json
from collections import defaultdict
from contextlib import closing
from pathlib import Path
import sqlite3


def analyze_trace(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""
            SELECT k.start, k.end, s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON k.demangledName = s.id
            ORDER BY k.start, k.end
        """).fetchall()
        ranges = db.execute("""
            SELECT COUNT(*)
            FROM NVTX_EVENTS n
            LEFT JOIN StringIds s ON n.textId = s.id
            WHERE COALESCE(n.text, s.value) = 'prefill_to_first_token' AND n.end IS NOT NULL
        """).fetchone()[0]
        if ranges != 1 or len(rows) != db.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]:
            raise ValueError(f"Incomplete Prefill capture or kernel symbols in {path}")
    if not rows:
        raise ValueError(f"No kernels in {path}")
    groups = defaultdict(lambda: {"count": 0, "sum_ns": 0})
    union = 0
    tail = rows[0][0]
    for start, end, name in rows:
        union += max(0, end - max(tail, start))
        tail = max(tail, end)
        groups[name]["count"] += 1
        groups[name]["sum_ns"] += end - start
    span = tail - rows[0][0]
    return {
        "kernel_count": len(rows),
        "kernel_sum_ns": sum(row["sum_ns"] for row in groups.values()),
        "kernel_span_ns": span,
        "kernel_union_ns": union,
        "within_span_gap_ns": span - union,
        "kernels": dict(sorted(groups.items(), key=lambda item: item[1]["sum_ns"], reverse=True)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps({arm: analyze_trace(getattr(args, arm)) for arm in ("control", "candidate")}, indent=2))
