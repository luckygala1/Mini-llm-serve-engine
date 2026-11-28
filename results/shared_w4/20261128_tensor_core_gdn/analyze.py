"""Audit the execution arms, output IDs and paired request times."""
import json
from pathlib import Path
from statistics import median

baseline = json.loads(Path("../20261128_rtx5090/mini.json").read_text())
run = json.loads(Path("result.json").read_text())
vllm = json.loads(Path("../20261128_rtx5090/vllm.json").read_text())
for key in ("model_sha256", "config_sha256", "prompt_ids"):
    assert baseline[key] == run[key] == vllm[key]
trials = run["trials"]
assert len(trials) == 14 and [r["diagnostic"] for r in trials] == [True, True] + [False] * 12
for t in trials:
    assert t["candidate_projections"] == (336 if t["candidate"] else 192)
    assert len(t["token_ids"]) == 20
    assert [t["graph"][k] for k in ("captures", "replays", "eager_fallbacks")] == [1, 19, 1]
pairs = [sorted(trials[i:i+2], key=lambda r:r["candidate"]) for i in range(2, 14, 2)]
assert all([t["candidate"] for t in p] == [False, True] for p in pairs)
metrics = {}
for key in ("ttft_ms", "total_ms", "tpot_steady_ms", "peak_allocated_bytes"):
    drops = [100 * (1 - b[key]/a[key]) for a, b in pairs]
    metrics[key] = dict(base_median=median(a[key] for a,b in pairs),
                        candidate_median=median(b[key] for a,b in pairs),
                        median_paired_drop_pct=median(drops), paired_drop_pct=drops,
                        wins=sum(v > 0 for v in drops))
tokens = baseline["trials"][0]["token_ids"]
assert tokens == vllm["trials"][0]["token_ids"]
assert run["prefill_logits"]["finite"]
print(json.dumps(dict(metrics=metrics, prefill_logits=run["prefill_logits"],
    mismatch_indices_by_trial=[[i for i,(a,b) in enumerate(zip(tokens,t["token_ids"])) if a != b]
                               for t in trials],
    historical_vllm_median_ms=median(t["total_ms"] for t in vllm["trials"][1:])),indent=2))
