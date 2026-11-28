"""Verify Q/O dispatch, bitwise logits and complete per-length request pairs."""
import json
from pathlib import Path
from statistics import median

run = json.loads(Path("result.json").read_text())
base = json.loads(Path("../20261128_rtx5090/mini.json").read_text())
for k in ("model_sha256","config_sha256","prompt_ids"):
    assert run[k] == base[k]
lengths = (48,49,96,97,128)
assert len(run["trials"]) == 70 and set(run["diagnostics"]) == {str(n) for n in lengths}
summary = {}
for n in lengths:
    trials = [t for t in run["trials"] if t["length"]==n]
    assert len(trials)==14 and [t["diagnostic"] for t in trials]==[True]*2+[False]*12
    tokens = trials[0]["token_ids"]
    assert len(tokens)==20 and all(t["token_ids"]==tokens for t in trials)
    if n == 128:
        assert tokens == base["trials"][0]["token_ids"]
    for i,logits in enumerate(run["diagnostics"][str(n)]):
        assert logits["shape"] == [248320] and logits["finite"] and logits["bitwise_equal"]
        assert logits["argmax"] == [tokens[i]]*2
    assert len(run["diagnostics"][str(n)])==20
    for t in trials:
        assert t["qo_calls"]==32 and t["candidate_projections"]==(264 if n==128 else 0)
        expected = ("ordered_bm32_bn32" if n<=96 else "ordered_bm64_bn32") if t["candidate"] and n>=49 else "bn32"
        assert t["qo_dispatch"]==expected
        assert tuple(t["graph"][k] for k in ("captures","replays","eager_fallbacks"))==(1,19,1)
    pairs = [sorted(trials[i:i+2],key=lambda t:t["candidate"]) for i in range(2,14,2)]
    assert all([r["candidate"] for r in p]==[False,True] for p in pairs)
    metrics = {}
    for k in ("ttft_ms","total_ms","tpot_steady_ms","peak_allocated_bytes"):
        drops = [100*(1-b[k]/a[k]) for a,b in pairs]
        metrics[k] = dict(baseline=median(a[k] for a,b in pairs), candidate=median(b[k] for a,b in pairs),
                          median_paired_drop_pct=median(drops), wins=sum(x>0 for x in drops),
                          paired_drop_pct=drops)
    summary[n] = metrics
print(json.dumps(summary,indent=2))
