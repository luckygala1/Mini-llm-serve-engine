"""CPU-only audit of group metadata for lossless external-engine repacking."""
import argparse
import hashlib
import importlib.metadata
import json
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument('checkpoint', type=Path)
cli.add_argument('output', type=Path)
args = cli.parse_args()
torch.set_num_threads(4)
index_path = args.checkpoint / 'quantized_index.json'
entries = json.loads(index_path.read_text())['tensors']
totals = Counter()
layers = {}
for name, meta in entries.items():
    with safe_open(args.checkpoint / meta['file'], framework='pt', device='cpu') as f:
        scales = f.get_tensor(meta['scale'])
        minima = f.get_tensor(meta['min'])
        packed = f.get_tensor(meta['qweight'])
    assert scales.dtype == minima.dtype == torch.bfloat16
    assert scales.shape == minima.shape == (meta['shape'][0], meta['shape'][1]//128)
    assert meta['group_size'] == 128
    counts = Counter(groups=scales.numel())
    largest_error = 0.0
    for start in range(0, scales.shape[0], 256):
        scale, minimum = scales[start:start+256], minima[start:start+256]
        s, m = scale.float(), minimum.float()
        assert torch.isfinite(s).all() and torch.isfinite(m).all()
        # Keep existing nibble codes and scale. Test exact FP32 intercept equality.
        z = (-m / torch.where(s == 0, 1., s)).round().clamp(0,15)
        counts['integer_zero_mismatch'] += int((m != -z*s).sum())
        fs, fm = s.half().float(), m.half().float()
        mask = (fs != s) | (fm != m)
        counts['fp16_param_mismatch'] += int(mask.sum())
        if mask.any():
            # Other groups preserve both FP32 coefficients for every possible code.
            bytes_ = packed[start:start+256].reshape(*s.shape, 64)[mask]
            codes = torch.stack((bytes_ & 15, bytes_ >> 4), dim=-1).flatten(1).float()
            ref = codes * s[mask][:, None] + m[mask][:, None]
            alt = codes * fs[mask][:, None] + fm[mask][:, None]
            counts['fp16_changed_weight_values'] += int((ref != alt).sum())
            largest_error = max(largest_error, float((ref-alt).abs().max()))
    totals.update(counts)
    layers[name] = dict(counts, fp16_max_abs=largest_error)
packages = {}
for name in ('torch', 'transformers', 'vllm', 'sglang', 'gguf'):
    try:
        packages[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        packages[name] = None
report = dict(index_sha256=hashlib.sha256(index_path.read_bytes()).hexdigest(),
              packages=packages, totals=dict(totals), layers=layers)
with args.output.open('x') as f:
    json.dump(report,f,indent=2)
print(packages, totals, len(layers), flush=True)
