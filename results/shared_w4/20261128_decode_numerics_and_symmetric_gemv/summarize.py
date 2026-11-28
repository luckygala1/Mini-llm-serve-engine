"""Summarize checked fixed-continuation and layer-shadow evidence."""
import json
from pathlib import Path
from statistics import fmean, median


def analyze(data):
    assert data["complete"]
    result = {}
    for prompt, case in data["cases"].items():
        assert len(case["teacher"]) == len(case["actual_original"]) == len(case["actual_split"]) == 64
        assert case["actual_original"] == case["teacher"] == case["actual_shadow"]
        steps = case["comparison"]
        assert [s["output"] for s in steps] == list(range(2,65))
        assert all(s["old"]["argmax"] == case["actual_original"][s["output"]-1]
                   and s["candidate"]["argmax"] == case["actual_split"][s["output"]-1] for s in steps)
        assert all(len(s["isolated_layer_errors"]) == 16 for s in steps)
        assert all(s["captures"] == 1 and s["replays"] == 63 for s in case["stats"].values())
        errors = [item["relative_l2"] for s in steps for item in s["isolated_layer_errors"].values()]
        divergences = [{k:s[k] for k in ("output","old","candidate","logit_error","kl")}
                         for s in steps if s["old"]["argmax"] != s["candidate"]["argmax"]]
        result[prompt] = dict(compared_steps=len(steps), mean_kl=fmean(s["kl"] for s in steps),
            max_kl=max(s["kl"] for s in steps), mean_nll_delta=fmean(s["nll_delta"] for s in steps),
            layer_comparisons=len(errors), isolated_attention_median_l2=median(errors),
            isolated_attention_max_l2=max(errors),
            lm_logits_max_l2=max(s["logit_error"]["relative_l2"] for s in steps),
            argmax_divergences=divergences)
    return result


if __name__ == "__main__":
    result = analyze(json.loads(Path("forced.json").read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
