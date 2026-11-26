"""Test real Q4_1 bytes and the pinned SGLang name-map entry point without a GPU."""
import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import gguf
from gguf.quants import Q4_1
from safetensors import safe_open

model, checkpoint, loader, output = map(Path, sys.argv[1:])
cfg = json.loads((model/'config.json').read_text())
index = json.loads((checkpoint/'quantized_index.json').read_text())
cls = next(n for n in ast.parse(loader.read_text()).body
           if isinstance(n, ast.ClassDef) and n.name == 'GGUFModelLoader')
method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_get_gguf_weights_map')
ns = dict(ModelConfig=object)
exec(compile(ast.Module(body=[method], type_ignores=[]), str(loader), 'exec'), ns)
checks = {}
for name, config in [('original', cfg), ('text', cfg['text_config'])]:
    try:
        ns['_get_gguf_weights_map'](None, SimpleNamespace(hf_config=SimpleNamespace(**config)))
        status = 'returned'
    except Exception as e:
        status = f'{type(e).__name__}: {e}'
    checks[name] = dict(model_type=config.get('model_type'), status=status)

rows = []
for name, meta in index['tensors'].items():
    with safe_open(checkpoint/meta['file'], framework='pt', device='cpu') as f:
        # One deterministic row per matrix and every row with an FP16 coefficient change.
        s = f.get_tensor(meta['scale']).float().numpy()
        m = f.get_tensor(meta['min']).float().numpy()
        mask = np.any((s.astype(np.float16) != s) | (m.astype(np.float16) != m), axis=1)
        mask[s.shape[0]//2] = True
        selected = np.flatnonzero(mask)
        w = f.get_tensor(meta['qweight'])[torch.from_numpy(selected)].numpy()
    q = np.stack((w & 15, w >> 4), axis=-1).reshape(-1,32)
    scale = np.repeat(s[selected].reshape(-1,1),4,axis=0)
    minimum = np.repeat(m[selected].reshape(-1,1),4,axis=0)
    encoded = np.concatenate((scale.astype('<f2').view('u1'),minimum.astype('<f2').view('u1'),
                              q[:,:16] | (q[:,16:] << 4)), axis=1)
    decoded = Q4_1.dequantize_blocks(encoded)
    normalized = q * scale.astype('<f2').astype('f4') + minimum.astype('<f2').astype('f4')
    assert np.array_equal(decoded,normalized) and np.isfinite(decoded).all()
    delta = np.abs(decoded - (q * scale + minimum))
    rows.append(dict(name=name,rows=len(selected),weights=delta.size,
                     original_mismatches=int(np.count_nonzero(delta)),max_abs=float(delta.max())))
report = dict(config_model_type=cfg['model_type'], has_vision_config=cfg.get('vision_config') is not None,
              architecture=cfg.get('architectures'), index_sha256=hashlib.sha256((checkpoint/'quantized_index.json').read_bytes()).hexdigest(),
              gguf_arch_names=[s for s in gguf.MODEL_ARCH_NAMES.values() if 'qwen35' in s],
              sglang_name_map=checks, matrices=rows)
with output.open('x') as f:
    json.dump(report,f,indent=2)
print(checks, len(rows), sum(r['weights'] for r in rows), sum(r['original_mismatches'] for r in rows))
