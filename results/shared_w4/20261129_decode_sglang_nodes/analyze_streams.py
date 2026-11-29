"""Attribute GPU interval overlap to recorded Graph streams and kernel pairs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import fmean, median


def union_ns(rows):
    total = last_end = 0
    for start, end, *_ in sorted(rows):
        assert end >= start
        total += max(0, end - max(last_end, start))
        last_end = max(last_end, end)
    return total


def nonoverlapping(rows):
    last_end = 0
    for start, end, name in rows:
        if end > max(start, last_end):
            yield max(start, last_end), end, name
        last_end = max(last_end, end)


def intersections(primary, secondary):
    i = j = 0
    while i < len(primary) and j < len(secondary):
        start_a, end_a, name_a = primary[i]
        start_b, end_b, name_b = secondary[j]
        length = min(end_a, end_b) - max(start_a, start_b)
        if length > 0:
            yield name_a, name_b, length
        if end_a <= end_b:
            i += 1
        if end_b <= end_a:
            j += 1


def analyze(database):
    replays = defaultdict(lambda: defaultdict(list))
    with sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True) as connection:
        for correlation, stream, start, end, name in connection.execute("""
            SELECT k.correlationId,k.streamId,k.start,k.end,s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
            WHERE k.graphNodeId > 0 ORDER BY k.start
        """):
            replays[correlation][stream].append((start, end, name))
    assert len(replays) == 32
    streams = tuple(sorted(next(iter(replays.values()))))
    assert len(streams) in (1, 2) and all(tuple(sorted(x)) == streams for x in replays.values())
    total_by_stream = {stream: 0 for stream in streams}
    symbols = {stream: defaultdict(lambda: [0, 0]) for stream in streams}
    for replay in replays.values():
        for stream, rows in replay.items():
            total_by_stream[stream] += sum(end - start for start, end, _ in rows)
            for start, end, name in rows:
                symbols[stream][name][0] += 1
                symbols[stream][name][1] += end - start
    ordered = sorted(streams, key=total_by_stream.__getitem__, reverse=True)
    spans, busy, overlaps, intra_stream = [], [], [], []
    overlaps_by_pair = defaultdict(int)
    for replay in replays.values():
        rows = [row for stream in streams for row in replay[stream]]
        active = union_ns(rows)
        additive = sum(end - start for start, end, _ in rows)
        spans.append((max(end for _, end, _ in rows) - min(start for start, _, _ in rows)) / 1e6)
        busy.append(active / 1e6)
        unions = sum(union_ns(replay[stream]) for stream in streams)
        overlaps.append((unions - active) / 1e6)
        intra_stream.append((additive - unions) / 1e6)
        pairs = []
        if len(ordered) == 2:
            primary, secondary = (list(nonoverlapping(replay[stream])) for stream in ordered)
            pairs = list(intersections(primary, secondary))
        assert sum(length for _, _, length in pairs) == unions - active
        for primary_name, secondary_name, length in pairs:
            overlaps_by_pair[primary_name, secondary_name] += length

    scale = len(replays) * 1e6
    return dict(replays=len(replays), primary_stream=ordered[0], gpu_busy_mean_ms=fmean(busy),
                graph_span_median_ms=median(spans), graph_internal_gap_median_ms=median(
                    a - b for a, b in zip(spans, busy, strict=True)),
                stream_overlap_mean_ms=fmean(overlaps), stream_overlap_ms_by_replay=overlaps,
                intra_stream_timestamp_overlap_mean_ms=fmean(intra_stream),
                streams=[
                    dict(id=stream, cumulative_ms_per_decode=total_by_stream[stream] / scale,
                         kernels=sorted((dict(symbol=name, total_calls=count, ms_per_decode=elapsed / scale)
                                         for name, (count, elapsed) in symbols[stream].items()),
                                        key=lambda group: -group["ms_per_decode"]))
                    for stream in ordered
                ],
                kernel_pair_overlap=[
                    dict(primary=key[0], secondary=key[1], ms_per_decode=elapsed / scale)
                    for key, elapsed in sorted(overlaps_by_pair.items(), key=lambda item: -item[1])
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mini", type=Path)
    parser.add_argument("sglang", type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(mini=analyze(args.mini), sglang=analyze(args.sglang)),
                     indent=2, allow_nan=False))
