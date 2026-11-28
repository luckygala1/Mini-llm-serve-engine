"""Attention alternatives with identical live Graph Q/K/V and paged state."""
import argparse
from dataclasses import replace
import json
from math import ceil
from pathlib import Path
from statistics import median

import torch
from torch.nn.functional import scaled_dot_product_attention

from mini_llm.attention.fused_gather import FusedGatherAttention, gather_kv
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.ops.int4_linear import Int4Linear
from mini_llm.sampling_params import SamplingParams
from paged_split import SplitPagedAttention
from shared_w4 import load_linears_and_dense
from workload import CONFIG_SHA, MODEL_SHA, verified_inputs


def grouped(q, k, v, layer_idx, meta, cache, *, queries):
    """Represent GQA heads sharing a KV head as independent query rows."""
    _, heads, dim = q.shape
    kv_heads = k.shape[1]
    groups = heads // queries
    assert heads % queries == 0 and groups % kv_heads == 0
    cache.write(layer_idx, k, v, meta.slot_mapping)
    keys, values = cache.get_layer_cache(layer_idx)
    page = cache.config.block_size
    pages = meta.block_table.shape[1]
    n = page * pages
    packed_k = torch.empty((1, groups, n, dim), device=q.device, dtype=q.dtype)
    packed_v = torch.empty_like(packed_k)
    allowed = torch.empty((1, 1, 1, n), device=q.device, dtype=torch.bool)
    gather_kv[(groups, pages)](
        keys, values, meta.block_table, meta.seq_lens, packed_k, packed_v, allowed,
        kv_heads, groups // kv_heads, dim, page, n, page, num_warps=4,
    )
    out = scaled_dot_product_attention(q.reshape(1, groups, queries, dim), packed_k,
                                       packed_v, attn_mask=allowed, dropout_p=0.0)
    return out.reshape(1, heads, dim)


class RecordedAttention(FusedGatherAttention):
    def __init__(self):
        self.layers = {}

    def _decode_attention(self, q, k, v, layer_idx, meta, cache):
        out = super()._decode_attention(q, k, v, layer_idx, meta, cache)
        # Keeping graph tensor references makes their values available after Replay.
        self.layers[layer_idx] = (q, k, v, layer_idx, meta, cache, out)
        return out


def fp64_oracle(q, _k, _v, layer, meta, cache):
    length = int(meta.seq_lens[0])
    page = cache.config.block_size
    needed = ceil(length / page)
    ids = meta.block_table[0, :needed].long()
    assert int(ids.min()) >= 0
    keys, values = [x.index_select(0, ids).flatten(0, 1)[:length].transpose(0, 1).double()
                    for x in cache.get_layer_cache(layer)]
    h, d = q.shape[1:]
    dot = torch.einsum("hrd,htd->hrt", q.double().reshape(keys.shape[0], h // keys.shape[0], d), keys)
    probs = (dot * d**-0.5).softmax(dim=-1)
    return torch.einsum("hrt,htd->hrd", probs, values).reshape_as(q)


def error(a, b):
    a, b = a.double(), b.double()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    diff = (a - b).abs()
    return dict(bitwise_equal=torch.equal(a, b), max_abs=float(diff.max()),
                relative_l2=float(diff.norm() / a.norm()),
                different_values=int(diff.count_nonzero()), count=a.numel())


def graph_timings(calls):
    graphs, live = {}, {}
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for fn in calls.values():
            for _ in range(3):
                fn()
    torch.cuda.current_stream().wait_stream(side)
    for name, fn in calls.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = fn()
        graphs[name], live[name] = graph, output
    baseline = "fused_gather"
    names = list(calls)
    samples = {name: [] for name in names}
    for trial in range(10):
        for name in names[trial % len(names):] + names[:trial % len(names)]:
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(100):
                graphs[name].replay()
            b.record()
            b.synchronize()
            samples[name].append(a.elapsed_time(b) * 10)
    return {n: dict(samples_us=v, median_us=median(v),
                    paired_drop_pct=median(100 * (1-y/x) for x, y in zip(samples[baseline], v, strict=True)))
            for n, v in samples.items()}


def main(args):
    config = Qwen35Config.from_path(args.model)
    file, short = verified_inputs(args.model,args.prompt_artifact)
    baseline = json.loads(args.baseline.read_text())
    assert baseline["model_sha256"] == MODEL_SHA and baseline["config_sha256"] == CONFIG_SHA
    assert baseline["prompts"]["repeat128"] == short
    attention = RecordedAttention()
    with torch.device("meta"):
        model = Qwen35ForCausalLM(config, attention)
    loaded = load_linears_and_dense(model, file, "cuda", expected_linears=496, linear_backend="cuda",
         gemm_backend="ordered_prefill_gdn_ab", symmetric_vec4=True, paired_down=True, paired_gate_up=True)
    assert loaded == baseline["loaded"]
    for m in model.modules():
        if isinstance(m, MLP):
            m.prepare_stacked_gate_up(rowpair=True)
            m.fuse_gate_up = True
        if isinstance(m, GatedDeltaNet):
            m.fuse_decode_conv = True
            m.prepare_stacked_ab()
        if isinstance(m, RMSNorm):
            m.fuse_decode_norm = m.fuse_gdn_norm = True
    reference, split = FusedGatherAttention(), SplitPagedAttention()
    report = dict(complete=False, model_sha256=MODEL_SHA, config_sha256=CONFIG_SHA,
                  torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), cases={})
    for name, ids in baseline["prompts"].items():
        blocks = ceil((len(ids) + 255) / 16)
        expected = baseline["cases"][name]["trials"][0]["token_ids"][:26]
        engine = assemble_hybrid_engine(model, config, block_size=16, num_blocks=blocks,
                                        max_num_batched_tokens=128)
        runner = engine.model_runner
        runner.enable_decode_graph(max_blocks=blocks, warmup_steps=2, max_window_steps=1)
        seq = Sequence(0,name,ids.copy(),max_new_tokens=26)
        engine.add_request(seq)
        rows = []
        timings = None
        try:
            while not seq.is_finished:
                engine.step(SamplingParams(temperature=0))
                i = len(seq.output_token_ids)
                if i not in (2, 9, 21, 25):
                    continue
                assert len(attention.layers) == 16
                for layer, (q,k,v,slot,meta,cache,captured) in sorted(attention.layers.items()):
                    # The unmodified Graph increments lengths and positions after attention.
                    snapshot = replace(meta, seq_lens=meta.seq_lens-1, positions=meta.positions-1)
                    assert int(snapshot.seq_lens[0]) == len(ids) + i - 1
                    assert int(snapshot.positions[0]) + 1 == int(snapshot.seq_lens[0])
                    saved_k, saved_v = (pool.flatten(0, 1).index_select(0,snapshot.slot_mapping)
                                        for pool in cache.get_layer_cache(slot))
                    assert torch.equal(saved_k, k) and torch.equal(saved_v, v)
                    op_args = (q,k,v,slot,snapshot,cache)
                    replay = reference._decode_attention(*op_args)
                    assert torch.equal(captured, replay), (name,i,layer,error(captured,replay))
                    precise = fp64_oracle(*op_args)
                    oround = precise.to(torch.bfloat16)
                    fns = {"fused_gather": lambda: reference._decode_attention(*op_args),
                           "split_paged": lambda: split._decode_attention(*op_args)}
                    for g in (2, 3, 6):
                        fns[f"grouped_{g}"] = lambda g=g: grouped(*op_args, queries=g)
                    outputs = {key: fn() for key,fn in fns.items()}
                    rows.append(dict(output_index=i, slot=layer, seq_len=int(snapshot.seq_lens[0]),
                        variants={key: dict(vs_fused=error(replay,out), vs_fp64_rounded=error(oround,out))
                                  for key,out in outputs.items()}))
                    if i == 21 and layer == min(attention.layers):
                        timings = graph_timings(fns)
            assert seq.output_token_ids == expected
            graph = runner.decode_graph_stats.copy()
            assert graph["captures"] == 1 and graph["replays"] == 25
            assert not (seq.block_table or runner.gdn_states.seq_to_slot or runner._graph_sessions
                        or engine.scheduler.block_manager.used_block_ids)
            assert not any(m.reference_calls for m in model.modules() if isinstance(m, Int4Linear))
        finally:
            attention.layers.clear()
            runner.clear_decode_graph_cache()
        report["cases"][name] = dict(blocks=blocks, prompt_ids=ids, token_ids=expected,
                                     graph=graph, rows=rows, timings=timings)
        print("LOCAL_COMPLETE",name,flush=True)
    report["complete"] = True
    args.output.write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for key in ("model","prompt-artifact","baseline","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    options=parser.parse_args()
    assert not options.output.exists()
    torch.set_num_threads(4)
    with torch.inference_mode():
        main(options)
