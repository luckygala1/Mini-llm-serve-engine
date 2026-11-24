from dataclasses import replace
import json
import pytest
import torch
from safetensors.torch import save_file
from mini_llm.attention.naive import NaivePagedAttentionBackend
from mini_llm.models.qwen3_5.model import Qwen35ForCausalLM
from mini_llm.models.qwen3_5.loader import load_int4_weights, checkpoint_name
from mini_llm.ops.int4_linear import Int4Linear


def make_checkpoint(tmp_path, tiny_config):
    cfg = replace(tiny_config, hidden_size=128, intermediate_size=128)
    source = Qwen35ForCausalLM(cfg, NaivePagedAttentionBackend(), gdn_backend="reference")
    model_dir, quant_dir = tmp_path / "model", tmp_path / "int4"
    model_dir.mkdir(); quant_dir.mkdir()
    weights = {checkpoint_name(n): p.detach().bfloat16().contiguous() for n, p in source.named_parameters()}
    save_file(weights, str(model_dir / "model.safetensors"))
    (model_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: "model.safetensors" for n in weights}}))
    name = "model.language_model.layers.3.self_attn.q_proj.weight"
    n, k = weights[name].shape
    tensors = {"q": torch.zeros(n, k // 2, dtype=torch.uint8),
               "s": torch.ones(n, k // 128, dtype=torch.bfloat16),
               "m": torch.zeros(n, k // 128, dtype=torch.bfloat16)}
    save_file(tensors, str(quant_dir / "part.safetensors"))
    (quant_dir / "quantized_index.json").write_text(json.dumps({"tensors": {name: {
        "file": "part.safetensors", "qweight": "q", "scale": "s", "min": "m",
        "shape": [n, k], "group_size": 128}}}))
    with torch.device("meta"):
        target = Qwen35ForCausalLM(cfg, NaivePagedAttentionBackend(), gdn_backend="reference")
    return target, model_dir, quant_dir, weights


@pytest.mark.parametrize("gemv_backend", ["baseline", "warp_reduce"])
def test_meta_streaming_load_without_full_bf16_allocation(tmp_path, tiny_config, gemv_backend):
    model, original, quant, weights = make_checkpoint(tmp_path, tiny_config)
    assert all(p.is_meta for p in model.parameters())
    report = load_int4_weights(model, original, quant, device="cpu", linear_backend="reference",
                               expected_quantized_modules=None, gemv_backend=gemv_backend)
    assert report["quantized_modules"] == 1
    assert not any(t.is_meta for t in list(model.parameters()) + list(model.buffers()))
    op = model.layers[3].self_attn.q_proj
    assert isinstance(op, Int4Linear)
    assert op.gemv_backend == report["gemv_backend"] == gemv_backend
    assert op(torch.ones(1, 128, dtype=torch.bfloat16)).count_nonzero() == 0
    torch.testing.assert_close(model.embed_tokens.weight, weights["model.language_model.embed_tokens.weight"])
    assert model.rotary_emb.inv_freq.dtype == torch.float32


def test_checkpoint_shape_mismatch_is_not_silently_skipped(tmp_path, tiny_config):
    model, original, quant, _ = make_checkpoint(tmp_path, tiny_config)
    p = quant / "quantized_index.json"
    obj = json.loads(p.read_text())
    next(iter(obj["tensors"].values()))["shape"][0] += 1
    p.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="shape mismatch"):
        load_int4_weights(model, original, quant, device="cpu", linear_backend="reference",
                          expected_quantized_modules=None)


def test_production_requires_401_matrices(tmp_path, tiny_config):
    model, original, quant, _ = make_checkpoint(tmp_path, tiny_config)
    with pytest.raises(ValueError, match="401"):
        load_int4_weights(model, original, quant, device="cpu", linear_backend="reference")
