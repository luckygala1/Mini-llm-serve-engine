"""Compare CPU logits from the two independent Eager Prefill and Graph Decode arms."""
import json
from pathlib import Path

import torch


def main():
    torch.set_num_threads(4)
    base = torch.load("dense-logits.pt", weights_only=True, map_location="cpu")
    trial = torch.load("packed-logits.pt", weights_only=True, map_location="cpu")
    assert base.keys() == trial.keys() == {"repeat128", "wiki2048"}
    sizes = {"repeat128": 128, "wiki2048": 2048}
    cases = {}
    for name, dense in base.items():
        packed = trial[name]
        prefill = sizes[name] // 128
        assert dense.shape == packed.shape == (prefill + 39, 248320)
        assert dense.dtype == packed.dtype == torch.bfloat16
        rows = []
        for left, right in zip(dense, packed, strict=True):
            assert torch.isfinite(left).all() and torch.isfinite(right).all()
            changed = int((left.view(torch.int16) != right.view(torch.int16)).sum())
            a, b = left.double(), right.double()
            error = (a - b).abs()
            rows.append(dict(changed=changed, max_abs=float(error.max()),
                             relative_l2=float(error.norm() / a.norm()),
                             left_argmax=int(a.argmax()), right_argmax=int(b.argmax())))
        cases[name] = dict(prefill=rows[:prefill], decode=rows[prefill:])
    with Path("logit_compare.json").open("x") as output:
        json.dump(cases, output, indent=2, allow_nan=False)
        output.write("\n")
    print("SINGLE_HEAD_LOGITS_COMPLETE", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
