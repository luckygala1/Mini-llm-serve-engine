"""Shared public W4 artifact and Prefill-10 prompt contract."""
import hashlib

import torch

MODEL_SHA = "c99b7605df7431d56d1917c4e8487e62d2dad4e00d839fac2dc01beb7dcbbe91"
CONFIG_SHA = "5a7682704f8c5d356fad32a7d1ae1d6bd4949962d3096a37e56aa4c6d8f12014"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8*1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def verified_inputs(model_dir, prompt_artifact):
    file = model_dir / "model.safetensors"
    if file.stat().st_size != 17646863912 or sha256(file) != MODEL_SHA:
        raise ValueError("Full public checkpoint checksum mismatch")
    if sha256(model_dir/"config.json") != CONFIG_SHA:
        raise ValueError("Public model configuration checksum mismatch")
    ids = torch.load(prompt_artifact,map_location="cpu",weights_only=True)["input_ids"]
    if ids.shape != (1,16):
        raise ValueError("Expected the fixed 16-token artifact")
    expected = [283, 8137, 211388, 455, 283, 695, 8137, 211388, 455, 369, 449, 6163, 4383, 1116, 12069, 321]
    if ids.dtype not in (torch.int64, torch.int32) or ids[0].tolist() != expected:
        raise ValueError("Prompt differs from the archived Prefill-10 input")
    return file, expected * 8
