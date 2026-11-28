"""Audit the execution arms, output IDs and paired request times."""
import json
from pathlib import Path
from statistics import median

baseline = json.loads(Path("../20261128_rtx5090/mini.json").read_text())
run = json.loads(Path("model_ab.json").read_text())
vllm = json.loads(Path("../20261128_rtx5090/vllm.json").read_text())
for key in ("model_sha256", "config_sha256", "prompt_ids"):
    assert baseline[key] == run[key] == vllm[key]
trials = run["trials"]
assert len(trials) == 14 and [r["diagnostic"] for r in trials] == [True, True] + [False] * 12
for t in trials:
    assert t["candidate_projections"] == 264 and t["qo_calls"] == 32
    assert t["qo_dispatch"] == ("ordered_bm64_bn32" if t["candidate"] else "bn32")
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
steps = run["logits_by_step"]
assert len(steps) == 20
assert all(x["finite"] and x["bitwise_equal"] and x["argmax"]==[token]*2 for x,token in zip(steps,tokens))
assert all(t["token_ids"] == tokens for t in trials)
print(json.dumps(dict(metrics=metrics, prefill_logits=run["prefill_logits"],
    mismatch_indices_by_trial=[[i for i,(a,b) in enumerate(zip(tokens,t["token_ids"])) if a != b]
                               for t in trials],
    historical_vllm_median_ms=median(t["total_ms"] for t in vllm["trials"][1:])),indent=2))
