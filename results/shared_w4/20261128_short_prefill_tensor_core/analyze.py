"""Attribute GPU work to the actual CUDA launch and enclosing NVTX projection."""
import json
import sqlite3
from collections import defaultdict
from pathlib import Path


def main():
    with sqlite3.connect("file:trace.sqlite?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        symbols = dict(db.execute("select id,value from StringIds"))
        manifest = json.loads(Path("manifest.json").read_text())
        prefills, projections = {}, defaultdict(list)
        for row in db.execute("select start,end,text,textId,globalTid from NVTX_EVENTS where end is not null"):
            label = row["text"] or symbols.get(row["textId"], "")
            if label.startswith("prefill/"):
                prefills[label.split("/")[1]] = row["start"], row["end"], row["globalTid"]
            if label in manifest["projections"]:
                projections[row["globalTid"]].append((row["start"], row["end"], label))
        assert set(prefills) == set(manifest["prompts"])
        assert sum(map(len, projections.values())) == len(manifest["projections"])

        rows = defaultdict(list)
        for kernel in db.execute("""
            select k.start,k.end,k.demangledName,k.streamId,k.correlationId,
                   a.start as launch_ns,a.globalTid
            from CUPTI_ACTIVITY_KIND_KERNEL k
            left join CUPTI_ACTIVITY_KIND_RUNTIME a on a.correlationId=k.correlationId
            order by k.start
        """):
            matches = [name for name, (a, b, _) in prefills.items() if a <= kernel["start"] < b]
            assert len(matches) <= 1
            if not matches:
                continue
            name = matches[0]
            begin, end, _ = prefills[name]
            assert kernel["end"] <= end
            labels = [label for a,b,label in projections[kernel["globalTid"]]
                      if a <= kernel["launch_ns"] < b]
            assert len(labels) <= 1
            rows[name].append(dict(start_ns=kernel["start"], end_ns=kernel["end"],
                projection=labels[0] if labels else None, stream=kernel["streamId"],
                kernel=symbols[kernel["demangledName"]], correlation=kernel["correlationId"]))

    matched = {row["projection"] for group in rows.values() for row in group if row["projection"]}
    assert matched == set(manifest["projections"])
    report = {}
    for name, group in rows.items():
        roles = defaultdict(list)
        covered = end_ns = total = 0
        for row in group:
            label = row["projection"]
            role = "outside_projection_ranges"
            if label:
                _, prompt, module, backend = label.split("/")
                assert prompt == name
                role = ".".join(module.split(".")[-2:]) + "/" + backend
            elapsed = row["end_ns"] - row["start_ns"]
            roles[role].append(elapsed)
            covered += max(0, row["end_ns"] - max(row["start_ns"], end_ns))
            end_ns = max(end_ns, row["end_ns"])
            total += elapsed
        span = end_ns - group[0]["start_ns"]
        report[name] = dict(kernels=len(group), kernel_sum_ms=total/1e6,
            union_ms=covered/1e6, span_ms=span/1e6, gap_ms=(span-covered)/1e6,
            groups={k: dict(calls=len(v), gpu_ms=sum(v)/1e6, pct_sum=100*sum(v)/total)
                    for k,v in sorted(roles.items(), key=lambda group: -sum(group[1]))})
    Path("kernels.json").write_text(json.dumps(rows, separators=(",", ":")) + "\n")
    Path("breakdown.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
