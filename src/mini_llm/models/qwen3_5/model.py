"""Explicit Qwen hybrid text execution over Mini Engine paged KV and GDN slots.

forward() splits a flat batch into requests using host-side metadata.
forward_decode_token() runs the complete model for one token of one request;
DecodeGraphSession captures that entry with fixed inputs and compatible backends.
"""
from __future__ import annotations
from dataclasses import replace
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from mini_llm.ops.bf16_lm_head import PackedBF16Head

from .ops import RMSNorm, TextRotary, apply_rotary, conv_forward, delta_forward


class PagedAttention(nn.Module):
    def __init__(self, cfg, backend, kv_layer_slot):
        super().__init__()
        self.cfg, self.backend, self.kv_layer_slot = cfg, backend, kv_layer_slot
        h, d, qh, kh = cfg.hidden_size, cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads
        self.q_proj = nn.Linear(h, qh * d * 2, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(h, kh * d, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(h, kh * d, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(qh * d, h, bias=cfg.attention_bias)
        self.q_norm = RMSNorm(d, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(d, cfg.rms_norm_eps)
        self.stacked_qkv = None
        self.fuse_qkv = False
        self.prepare_decode_qkv = None
        self.fuse_decode_kv_write = False
        self.fuse_paged_k8_gate = False

    def prepare_stacked_qkv(self):
        """Give all three projections views of one read-only g128 allocation."""
        from mini_llm.ops.int4_linear import Int4Linear, extension
        if self.stacked_qkv is not None:
            return
        projections = (self.q_proj, self.k_proj, self.v_proj)
        widths = (12288, 1024, 1024)
        for proj, width in zip(projections, widths, strict=True):
            if (not isinstance(proj, Int4Linear) or proj.backend != "cuda" or proj.bias is not None
                    or (proj.out_features, proj.in_features, proj.group_size) != (width, 5120, 128)
                    or proj.decode_gemv_kind() != "gemv_group128_w4"):
                raise ValueError("Stacked Q/K/V requires the Shared-W4 g128 projections")
        extension("gemv_group128_w4")
        fields = ("qweight", "scale", "minimum")
        packed = tuple(torch.cat([getattr(proj, field) for proj in projections]) for field in fields)
        for field, tensor in zip(fields, packed, strict=True):
            for proj, view in zip(projections, tensor.split(widths, dim=0), strict=True):
                setattr(proj, field, view)
        self.stacked_qkv = packed

    def prepare_fused_decode_qkv(self, *, ordered_stats=False, write_paged_kv=False):
        cfg = self.cfg
        q_weight, k_weight = self.q_norm.weight, self.k_norm.weight
        if (self.stacked_qkv is None or not self.fuse_qkv or self.q_norm.eps != self.k_norm.eps
                or (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rotary_dim)
                != (24, 4, 256, 64) or not q_weight.is_cuda
                or torch.cuda.get_device_capability(q_weight.device) != (12, 0)
                or any(w.shape != (256,) or w.device != q_weight.device
                       or w.dtype != torch.bfloat16 or not w.is_contiguous()
                       for w in (q_weight, k_weight))):
            raise ValueError("Fused Attention preparation requires the Shared-W4 SM120 QKV stack")
        from mini_llm.ops.attention_decode_prepare import prepare

        if write_paged_kv:
            from mini_llm.attention.fused_gather import FusedGatherAttention

            if not ordered_stats or not isinstance(self.backend, FusedGatherAttention):
                raise ValueError("Direct KV write requires ordered Q/K statistics and FusedGatherAttention")
        self.fuse_decode_kv_write = write_paged_kv
        self.prepare_decode_qkv = partial(prepare, ordered_stats=True) if ordered_stats else prepare

    def forward(self, x, cos, sin, metadata, kv_cache, *, raw_gemv=False):
        t, d = x.shape[0], self.cfg.head_dim
        prepared = None
        kv_target = None
        if self.fuse_qkv and t == 1 and self.stacked_qkv is not None:
            from mini_llm.ops.int4_linear import extension
            y = extension("gemv_group128_w4")(*self.stacked_qkv, x.reshape(-1).contiguous(), 128)
            if self.prepare_decode_qkv is not None and metadata.is_prefill == [False]:
                args = (y, self.q_norm.weight, self.k_norm.weight, cos, sin, self.q_norm.eps)
                if self.fuse_decode_kv_write:
                    self.backend.validate_decode_metadata(metadata)
                    kv_target = kv_cache.get_layer_cache(self.kv_layer_slot)
                    prepared = self.prepare_decode_qkv(*args, paged_kv=(*kv_target, metadata.slot_mapping))
                else:
                    prepared = self.prepare_decode_qkv(*args)
            else:
                q_raw, k_raw, v_raw = y.to(x.dtype).reshape(1, -1).split((12288, 1024, 1024), dim=-1)
        else:
            q_raw, k_raw, v_raw = self.q_proj(x), None, None
        if prepared is None:
            # q_proj interleaves query and sigmoid-gate within each head.
            q, gate = q_raw.view(t, self.cfg.num_attention_heads, 2 * d).chunk(2, -1)
            q = apply_rotary(self.q_norm(q), cos, sin)
            if k_raw is None:
                k_raw = self.k_proj(x)
            k = apply_rotary(self.k_norm(k_raw.view(t, self.cfg.num_key_value_heads, d)), cos, sin)
            if v_raw is None:
                v_raw = self.v_proj(x)
            v = v_raw.view(t, self.cfg.num_key_value_heads, d)
        else:
            q, k, v, gate = prepared
        fused_gate = (prepared is not None and self.fuse_paged_k8_gate
                      and self.backend.can_fuse_paged_k8_gate(metadata))
        if kv_target is not None:
            y = self.backend.attend_written_kv(q, *kv_target, metadata, gate=gate if fused_gate else None)
        elif fused_gate:
            y = self.backend._decode_attention(q, k, v, self.kv_layer_slot, metadata, kv_cache, gate=gate)
        else:
            y = self.backend.forward(q, k, v, self.kv_layer_slot, metadata, kv_cache)
        y = y.reshape(t, -1)
        if not fused_gate:
            y = y * torch.sigmoid(gate.reshape(t, -1))
        return self.o_proj(y, raw_gemv=True) if raw_gemv else self.o_proj(y)


class GatedDeltaNet(nn.Module):
    def __init__(self, cfg, layer_idx, backend):
        super().__init__()
        self.fuse_decode_conv = False
        self.stacked_ab = None
        self.fuse_ab_gates = False
        self.register_buffer("negative_exp_a", None, persistent=False)
        self.stacked_qkv_z = None
        self.fuse_qkv_z = False
        self.decode_conv_pack = None
        self.decode_recurrent_inplace = None
        self.cfg, self.layer_idx, self.backend = cfg, layer_idx, backend
        h, hv, dk, dv = cfg.hidden_size, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
        vd = hv * dv
        self.in_proj_qkv = nn.Linear(h, cfg.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(h, vd, bias=False)
        self.in_proj_b = nn.Linear(h, hv, bias=False)
        self.in_proj_a = nn.Linear(h, hv, bias=False)
        self.conv1d = nn.Conv1d(cfg.conv_dim, cfg.conv_dim, cfg.linear_conv_kernel_dim,
                                groups=cfg.conv_dim, bias=False)
        self.A_log = nn.Parameter(torch.zeros(hv))
        self.dt_bias = nn.Parameter(torch.ones(hv))
        self.norm = RMSNorm(dv, cfg.rms_norm_eps, gated=True)
        self.out_proj = nn.Linear(vd, h, bias=False)

    def prepare_stacked_ab(self):
        """Share read-only projection storage and combine the two Decode launches."""
        from mini_llm.ops.int4_linear import Int4Linear, extension
        if self.stacked_ab is not None:
            return
        projections = (self.in_proj_b, self.in_proj_a)
        for proj in projections:
            if not isinstance(proj, Int4Linear) or proj.backend != "cuda" or proj.bias is not None:
                raise ValueError("Stacked GDN a/b requires two bias-free CUDA INT4 projections")
            if ((proj.out_features, proj.in_features, proj.group_size) != (48, 5120, 128)
                    or proj.decode_gemv_kind() != "gemv_warp_reduce"):
                raise ValueError("Stacked GDN a/b requires the validated g128 Warp Reduce shape")
        extension("gemv_warp_reduce")
        fields = ("qweight", "scale", "minimum")
        packed = tuple(torch.cat([getattr(proj, field) for proj in projections]) for field in fields)
        for field, tensor in zip(fields, packed):
            b, a = tensor.chunk(2)
            setattr(self.in_proj_b, field, b)
            setattr(self.in_proj_a, field, a)
        self.stacked_ab = packed

    def prepare_fused_ab_gates(self):
        if (self.stacked_ab is None or self.A_log.shape != (48,) or self.dt_bias.shape != (48,)
                or not self.A_log.is_cuda or self.A_log.device != self.dt_bias.device
                or self.dt_bias.dtype != torch.bfloat16 or not self.dt_bias.is_contiguous()):
            raise ValueError("Fused GDN gates require the prepared Shared-W4 stacked A/B path")
        self.negative_exp_a = self.A_log.detach().float().exp().neg().contiguous()

    def prepare_stacked_qkv_z(self):
        """Give the two GDN lane-pair projections views of one row-packed allocation."""
        from mini_llm.ops.int4_linear import Int4Linear, extension
        if self.stacked_qkv_z is not None:
            return
        projections = (self.in_proj_qkv, self.in_proj_z)
        for proj, width in zip(projections, (10240, 6144), strict=True):
            if (not isinstance(proj, Int4Linear) or proj.backend != "cuda" or proj.bias is not None
                    or (proj.out_features, proj.in_features, proj.group_size) != (width, 5120, 128)
                    or proj.decode_gemv_kind() != "gemv_group128_gdn_lane_pair"):
                raise ValueError("Stacked QKV/Z requires the Shared-W4 GDN lane-pair projections")
        extension("gemv_group128_gdn_lane_pair")
        fields = ("qweight", "scale", "minimum")
        packed = tuple(torch.cat([getattr(proj, field) for proj in projections]) for field in fields)
        for field, tensor in zip(fields, packed, strict=True):
            qkv, z = tensor.split((10240, 6144), dim=0)
            setattr(self.in_proj_qkv, field, qkv)
            setattr(self.in_proj_z, field, z)
        self.stacked_qkv_z = packed

    def prepare_fused_decode_conv_pack(self):
        c = self.cfg
        layout = (c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim,
                  c.linear_value_head_dim, c.linear_conv_kernel_dim)
        weight = self.conv1d.weight
        if (not self.fuse_decode_conv or not self.fuse_qkv_z or self.stacked_qkv_z is None
                or layout != (16, 48, 128, 128, 4) or not weight.is_cuda
                or weight.dtype != torch.bfloat16 or not weight.is_contiguous()
                or torch.cuda.get_device_capability(weight.device) != (12, 0)):
            raise ValueError("Fused GDN Conv pack requires the prepared Shared-W4 SM120 QKV/Z path")
        from mini_llm.ops.gdn_conv_pack import conv_pack

        self.decode_conv_pack = conv_pack

    def _fused_decode_gates(self, x):
        from mini_llm.ops.gdn_ab_gates import fused_gdn_ab_gates
        from mini_llm.ops.int4_linear import extension

        ab = extension("gemv_warp_reduce")(*self.stacked_ab, x.reshape(-1).contiguous(), 128)
        return fused_gdn_ab_gates(ab, self.negative_exp_a, self.dt_bias)

    def forward(self, x, state, *, ab_stream=None, packed_conv=False, raw_gemv=False):
        c, t = self.cfg, x.shape[0]
        stacked_ab = self.stacked_ab is not None and t == 1
        fused_ab = stacked_ab and self.fuse_ab_gates
        ab_stream = ab_stream if fused_ab else None
        if ab_stream is not None:
            primary = torch.cuda.current_stream(x.device)
            ab_stream.wait_stream(primary)
            with torch.cuda.stream(ab_stream):
                decay, beta = self._fused_decode_gates(x)

        z = packed = None
        if self.fuse_qkv_z and t == 1 and self.stacked_qkv_z is not None:
            from mini_llm.ops.int4_linear import extension
            y = extension("gemv_group128_gdn_lane_pair")(*self.stacked_qkv_z, x.reshape(-1).contiguous(), 128)
            if packed_conv and self.decode_conv_pack is not None and state.initialized:
                packed = self.decode_conv_pack(y, state.conv, self.conv1d.weight)
            else:
                qkv, z = y.to(x.dtype).reshape(1, -1).split((10240, 6144), dim=-1)
        else:
            qkv = self.in_proj_qkv(x)
        vd = c.linear_num_value_heads * c.linear_value_head_dim
        if packed is None:
            qkv = qkv.T.unsqueeze(0)
            if self.fuse_decode_conv and state.initialized and t == 1:
                from mini_llm.ops.gdn_conv_update import fused_conv_update
                qkv = fused_conv_update(qkv, state.conv, self.conv1d.weight)
            else:
                qkv = conv_forward(qkv, state, self.conv1d.weight, self.backend)
            qkv = qkv.transpose(1, 2)
            kd = c.linear_num_key_heads * c.linear_key_head_dim
            q, k, v = qkv.split((kd, kd, vd), dim=-1)
            q = q.reshape(1, t, c.linear_num_key_heads, c.linear_key_head_dim)
            k = k.reshape_as(q)
            v = v.reshape(1, t, c.linear_num_value_heads, c.linear_value_head_dim)
            ratio = c.linear_num_value_heads // c.linear_num_key_heads
            if ratio > 1:
                q, k = q.repeat_interleave(ratio, 2), k.repeat_interleave(ratio, 2)
        else:
            q, k, v, z = packed
        if z is None:
            z = self.in_proj_z(x)
        z = z.reshape(t * c.linear_num_value_heads, c.linear_value_head_dim)
        if ab_stream is not None:
            primary.wait_stream(ab_stream)
            # The read-only activation stays live until both arms have joined.
            # Mark the auxiliary outputs as used by the primary stream in eager warmup.
            decay.record_stream(primary)
            beta.record_stream(primary)
        elif fused_ab:
            decay, beta = self._fused_decode_gates(x)
        elif stacked_ab:
            from mini_llm.ops.int4_linear import extension
            ab = extension("gemv_warp_reduce")(*self.stacked_ab, x.reshape(-1).contiguous(), 128)
            b, a = ab.to(x.dtype).reshape(1, -1).chunk(2, dim=-1)
            beta = b.sigmoid().unsqueeze(0)
        else:
            beta = self.in_proj_b(x).sigmoid().unsqueeze(0)
            a = self.in_proj_a(x)
        if not fused_ab:
            decay = (-self.A_log.float().exp() *
                     F.softplus(a.float() + self.dt_bias)).unsqueeze(0)
        if packed is not None and self.decode_recurrent_inplace is not None:
            output = self.decode_recurrent_inplace(q, k, v, decay, beta, state.recurrent)
        else:
            output, last_state = delta_forward(q, k, v, decay, beta, state, self.backend)
            if last_state is None or last_state.shape != state.recurrent.shape:
                raise RuntimeError("GDN primitive returned an invalid final state")
            state.recurrent.copy_(last_state)
        state.initialized = True
        output = self.norm(output.reshape_as(z), z).reshape(t, vd)
        return self.out_proj(output, raw_gemv=True) if raw_gemv else self.out_proj(output)


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fuse_gate_up = False
        self.stacked_gate_up = None
        self.stacked_gemv_kernel = None
        self.stacked_gemv_calls = 0
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def prepare_stacked_gate_up(self, *, rowpair=False):
        """Prepare read-only decode weights after model loading and device placement."""
        from mini_llm.ops.int4_linear import Int4Linear, extension
        if self.stacked_gate_up is not None:
            return
        projections = (self.gate_proj, self.up_proj)
        for proj in projections:
            if not isinstance(proj, Int4Linear) or proj.backend != "cuda" or proj.bias is not None:
                raise ValueError("Stacked gate/up requires two bias-free CUDA INT4 projections")
            if (proj.out_features, proj.in_features, proj.group_size) != (17408, 5120, 128):
                raise ValueError("Stacked gate/up requires the validated 17408 x 5120 g128 shape")
        gate_kind, up_kind = (proj.decode_gemv_kind() for proj in projections)
        if gate_kind != up_kind or gate_kind not in {
            "gemv_group128_vec4", "gemv_group128_vec4_symmetric", "gemv_group128_vec4_paired_gate_up"
        }:
            raise ValueError("Stacked gate/up requires matching Vec4 MLP routes")
        if rowpair and gate_kind != "gemv_group128_vec4_paired_gate_up":
            if gate_kind != "gemv_group128_vec4_symmetric":
                raise ValueError("Row-paired gate/up requires symmetric Vec4")
            gate_kind = "gemv_group128_vec4_symmetric_rowpair"
        extension(gate_kind)
        fields = ("qweight", "scale", "minimum")
        packed = [torch.cat([getattr(proj, name) for proj in projections]) for name in fields]
        for name, tensor in zip(fields, packed):
            gate, up = tensor.chunk(2)
            setattr(self.gate_proj, name, gate)
            setattr(self.up_proj, name, up)
        self.stacked_gate_up = tuple(packed)
        self.stacked_gemv_kernel = gate_kind

    def forward(self, x, *, raw_gemv=False):
        output = {"raw_gemv": True} if raw_gemv else {}
        if self.stacked_gate_up is not None and x.numel() == x.shape[-1]:
            from mini_llm.ops.int4_linear import extension
            y = extension(self.stacked_gemv_kernel)(*self.stacked_gate_up, x.reshape(-1).contiguous(), 128)
            self.stacked_gemv_calls += 1
            if not self.fuse_gate_up:
                y = y.to(x.dtype)
            gate, up = y.reshape(*x.shape[:-1], -1).chunk(2, dim=-1)
            if self.fuse_gate_up:
                from mini_llm.ops.gate_up_epilogue import fused_gate_up
                return self.down_proj(fused_gate_up(gate, up), **output)
            return self.down_proj(F.silu(gate) * up, **output)
        if self.fuse_gate_up and x.numel() == x.shape[-1]:
            from mini_llm.ops.gate_up_epilogue import fused_gate_up
            gate = self.gate_proj(x, raw_gemv=True)
            up = self.up_proj(x, raw_gemv=True)
            return self.down_proj(fused_gate_up(gate, up), **output)
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x), **output)


class DecoderLayer(nn.Module):
    def __init__(self, cfg, index, attention_backend, attention_slots, gdn_backend):
        super().__init__()
        self.index, self.kind = index, cfg.layer_types[index]
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)
        if self.kind == "full_attention":
            self.self_attn = PagedAttention(cfg, attention_backend, attention_slots[index])
        else:
            self.linear_attn = GatedDeltaNet(cfg, index, gdn_backend)

    def forward(self, x, cos, sin, metadata, kv_cache, request_id, gdn_states, *, gdn_ab_stream=None,
                residual_norm=None, normalized=None, next_norm=None):
        output = {"raw_gemv": True} if residual_norm is not None else {}
        h = self.input_layernorm(x) if normalized is None else normalized
        if self.kind == "full_attention":
            h = self.self_attn(h, cos, sin, metadata, kv_cache, **output)
        else:
            state = gdn_states.get(request_id, self.index)
            if self.linear_attn.decode_conv_pack is not None and metadata.is_prefill == [False]:
                h = self.linear_attn(h, state, ab_stream=gdn_ab_stream, packed_conv=True, **output)
            else:
                h = (self.linear_attn(h, state, **output) if gdn_ab_stream is None
                     else self.linear_attn(h, state, ab_stream=gdn_ab_stream, **output))
        if residual_norm is not None:
            post = self.post_attention_layernorm
            x, normalized = residual_norm(x, h, post.weight, post.eps)
            h = self.mlp(normalized, raw_gemv=True)
            return residual_norm(x, h, next_norm.weight, next_norm.eps)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen35ForCausalLM(nn.Module):
    supports_prefix_cache = False

    def __init__(self, config, attention_backend, *, gdn_backend="transformers"):
        super().__init__()
        if gdn_backend not in {"transformers", "reference"}:
            raise ValueError("Unknown GDN backend")
        self.config, self.gdn_backend = config, gdn_backend
        self.decode_residual_norm = None
        self.attention_slots = {layer: i for i, layer in enumerate(config.attention_layers)}
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(config, i, attention_backend, self.attention_slots, gdn_backend)
                                    for i in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = TextRotary(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def prepare_fused_decode_residual_norm(self):
        from mini_llm.ops.int4_linear import Int4Linear

        device = self.norm.weight.device
        norms = [self.norm]
        projections = []
        for layer in self.layers:
            norms.extend((layer.input_layernorm, layer.post_attention_layernorm))
            mixer = layer.self_attn.o_proj if layer.kind == "full_attention" else layer.linear_attn.out_proj
            projections.extend((mixer, layer.mlp.down_proj))
        if (len(self.layers) != 64 or self.config.hidden_size != 5120 or device.type != "cuda"
                or torch.cuda.get_device_capability(device) != (12, 0)
                or any(not norm.fuse_decode_norm or norm.gated or norm.weight.shape != (5120,)
                       or norm.weight.dtype != torch.bfloat16 or norm.weight.device != device
                       or not norm.weight.is_contiguous() for norm in norms)
                or any(not isinstance(proj, Int4Linear) or proj.backend != "cuda"
                       or proj.out_features != 5120 or proj.bias is not None or proj.qweight.device != device
                       for proj in projections)):
            raise ValueError("Fused residual norm requires the prepared Shared-W4 SM120 decoder")
        from mini_llm.ops.residual_norm import residual_norm

        self.decode_residual_norm = residual_norm

    def forward_decode_token(self, input_ids, positions, metadata, kv_cache,
                             gdn_states, request_id, *, gdn_ab_stream=None) -> torch.Tensor:
        """Run the whole model: input_ids [1] -> logits [1, vocab_size].

        Includes every Attention/GDN layer, MLP, and in-place KV/GDN tensor update.
        Scheduling, sampling, and Python progress commits belong to the engine.
        DecodeGraphSession supplies fixed-address inputs and initialized GDN
        state for capture. Prefill and general batches use regular forward().
        """
        if input_ids.shape != (1,) or positions.shape != (1,):
            raise ValueError("forward_decode_token expects one input token")
        if metadata.seq_ids != [request_id] or metadata.is_prefill != [False]:
            raise ValueError("forward_decode_token metadata does not match request")
        x = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(positions, x.dtype)
        stream = {"gdn_ab_stream": gdn_ab_stream} if gdn_ab_stream is not None else {}
        if self.decode_residual_norm is None:
            for layer in self.layers:
                x = layer(x, cos, sin, metadata, kv_cache, request_id, gdn_states, **stream)
            x = self.norm(x)
        else:
            normalized = self.layers[0].input_layernorm(x)
            for index, layer in enumerate(self.layers):
                next_norm = self.layers[index + 1].input_layernorm if index + 1 < len(self.layers) else self.norm
                x, normalized = layer(x, cos, sin, metadata, kv_cache, request_id, gdn_states,
                                      residual_norm=self.decode_residual_norm, normalized=normalized,
                                      next_norm=next_norm, **stream)
            x = normalized
        if isinstance(self.lm_head, PackedBF16Head):
            return self.lm_head.forward_decode(x)
        return self.lm_head(x)

    def forward(self, input_ids, positions, attention_metadata, kv_cache, gdn_states, *, sample_seq_ids=None):
        """Eager entry for prefill and general batches; returns flattened logits."""
        if input_ids.ndim != 1 or positions.shape != input_ids.shape or input_ids.numel() == 0:
            raise ValueError("Expected nonempty flattened input_ids/positions")
        if kv_cache.block_manager.enable_prefix_cache:
            raise RuntimeError("GDN prefix-state restoration is not implemented; disable prefix cache")
        metadata = attention_metadata
        # This host-side split stays outside Graph; forward_decode_token bypasses it.
        offsets = metadata.query_start_loc.tolist()
        if (len(offsets) != len(metadata.seq_ids) + 1 or offsets[0] != 0
                or offsets[-1] != input_ids.numel() or any(a >= b for a, b in zip(offsets, offsets[1:]))):
            raise ValueError("Malformed query_start_loc")
        if len(set(metadata.seq_ids)) != len(metadata.seq_ids):
            raise ValueError("Duplicate request in one batch")
        if sample_seq_ids is not None:
            selected = set(sample_seq_ids)
            if [sid for sid in metadata.seq_ids if sid in selected] != list(sample_seq_ids):
                raise ValueError("Sampled requests must follow metadata order")
        results = []
        for i, request_id in enumerate(metadata.seq_ids):
            start, end = offsets[i], offsets[i + 1]
            submeta = replace(metadata, seq_ids=[request_id],
                              query_start_loc=metadata.query_start_loc.new_tensor([0, end - start]),
                              seq_lens=metadata.seq_lens[i:i+1],
                              context_lens=metadata.context_lens[i:i+1],
                              block_table=metadata.block_table[i:i+1],
                              slot_mapping=metadata.slot_mapping[start:end],
                              positions=positions[start:end], is_prefill=[metadata.is_prefill[i]])
            x = self.embed_tokens(input_ids[start:end])
            cos, sin = self.rotary_emb(positions[start:end], x.dtype)
            for layer in self.layers:
                x = layer(x, cos, sin, submeta, kv_cache, request_id, gdn_states)
            if sample_seq_ids is None:
                results.append(self.lm_head(self.norm(x)))
            elif request_id in selected:
                # Keep the multi-row INT4 GEMM arithmetic for multi-token chunks.
                # The BN32 projection uses tiles of 16 token rows.
                results.append(self.lm_head(self.norm(x)[-16:])[-1:])
        if not results:
            return x.new_empty((0, self.config.vocab_size))
        return torch.cat(results, dim=0)
