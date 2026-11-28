"""Associate GPU kernels with projection ranges through CUDA runtime correlation."""
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

db = sqlite3.connect("file:trace.sqlite?mode=ro", uri=True)
db.row_factory = sqlite3.Row
symbols = {r["id"]: r["value"] for r in db.execute("select id,value from StringIds")}
manifest = json.loads(Path("projection_manifest.json").read_text())
ranges = defaultdict(list)
for r in db.execute("select start,end,text,textId,globalTid from NVTX_EVENTS where end is not null"):
    label = r["text"] or symbols.get(r["textId"], "")
    if label.startswith("projection/"):
        ranges[r["globalTid"]].append((r["start"], r["end"], label.removeprefix("projection/")))
assert sum(map(len, ranges.values())) == len(manifest)
rows = []
groups = defaultdict(list)
for r in db.execute("""
    select k.start,k.end,k.gridX,k.gridY,k.demangledName,k.streamId,k.correlationId,
           a.start as cpu_start,a.globalTid
    from CUPTI_ACTIVITY_KIND_KERNEL k
    left join CUPTI_ACTIVITY_KIND_RUNTIME a on a.correlationId=k.correlationId
    order by k.start
"""):
    matches = [name for a, b, name in ranges[r["globalTid"]]
               if a <= r["cpu_start"] < b]
    assert len(matches) <= 1
    name = matches[0] if matches else None
    kernel = symbols[r["demangledName"]]
    role = ".".join(name.split(".")[-2:]) if name else "outside_projection_ranges"
    duration = r["end"] - r["start"]
    groups[role].append(duration)
    rows.append(dict(start_ns=r["start"], end_ns=r["end"], kernel=kernel, module=name,
                     stream=r["streamId"], grid=[r["gridX"], r["gridY"]],
                     correlation=r["correlationId"]))
assert len(rows) == db.execute("select count(*) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
assert set(row["module"] for row in rows if row["module"]) == set(manifest)
total = sum(sum(values) for values in groups.values())
covered = end = 0
for r in rows:
    covered += max(0, r["end_ns"] - max(end, r["start_ns"]))
    end = max(end, r["end_ns"])
span = end - rows[0]["start_ns"]
report = dict(kernels=len(rows), projections=len(manifest), kernel_sum_ms=total/1e6,
              kernel_union_ms=covered/1e6, kernel_span_ms=span/1e6,
              gap_ms=(span-covered)/1e6,
              groups={role: dict(count=len(values), sum_ms=sum(values)/1e6, pct=100*sum(values)/total)
                      for role, values in sorted(groups.items(), key=lambda item: -sum(item[1]))})
Path("kernels.json").write_text(json.dumps(rows, separators=(",", ":")))
Path("breakdown.json").write_text(json.dumps(report, indent=2) + "\n")
