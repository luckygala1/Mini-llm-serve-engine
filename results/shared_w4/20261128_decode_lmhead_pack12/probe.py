"""Measure exact BF16 exponent packing with real 27B Decode activations."""
import argparse
import gc
import json
from math import ceil
from pathlib import Path
from statistics import median
import struct

import numpy as np
import torch
from torch.utils.cpp_extension import load

from mini_llm.attention.fused_gather import FusedGatherAttention
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.sampling_params import SamplingParams
from shared_w4 import load_linears_and_dense
from workload import CONFIG_SHA, MODEL_SHA, sha256, verified_inputs


def pack(weights_path, device):
    with weights_path.open("rb") as file:
        header_size, = struct.unpack("<Q", file.read(8))
        meta = json.loads(file.read(header_size))["lm_head.weight"]
    assert meta["dtype"] == "BF16" and meta["shape"] == [248320, 5120]
    n, k = meta["shape"]
    begin, end = meta["data_offsets"]
    assert end - begin == 2*n*k
    raw = np.memmap(weights_path, dtype="<u2", mode="r", offset=8+header_size+begin, shape=(n,k))
    low = torch.empty((n,k), dtype=torch.uint8, device=device)
    codes = torch.empty((n,k//4),dtype=torch.int16,device=device)
    offsets = torch.empty((n,k//128),dtype=torch.int32,device=device)
    extras = []
    count = 0
    for first in range(0,n,256):
        words = raw[first:first+256]
        fields = ((words >> 7) & 255).astype(np.uint8)
        # Contiguous [109, 123] gives the same 15 common exponents measured in the audit.
        escaped = (fields < 109) | (fields > 123)
        grouped = fields.reshape(-1,128)
        keep = escaped.reshape(-1,128).any(axis=1)
        extra = grouped[keep]
        placement = np.full(keep.shape,-1,dtype=np.int32)
        placement[keep] = np.arange(count,count+len(extra),dtype=np.int32)
        count += len(extra)
        extras.append(extra)
        local = np.where(escaped,15,fields-109).astype(np.uint16)
        index = local[:,0::4] | (local[:,1::4]<<4) | (local[:,2::4]<<8) | (local[:,3::4]<<12)
        sign_mantissa = ((words & 127) | ((words >> 8) & 128)).astype(np.uint8)
        # Round-trip the actual payload, including each escape byte, before upload.
        recover = np.empty_like(local)
        for part in range(4):
            recover[:,part::4] = ((index >> (4*part)) & 15) + 109
        recover_view = recover.reshape(-1,128)
        recover_view[keep] = np.where(recover_view[keep] == 124,extra,recover_view[keep])
        round_trip = (recover << 7) | (sign_mantissa & 127) | ((sign_mantissa & 128).astype(np.uint16) << 8)
        assert np.array_equal(round_trip,words), first
        last = first + len(words)
        low[first:last].copy_(torch.from_numpy(sign_mantissa))
        codes[first:last].copy_(torch.from_numpy(index.view(np.int16)))
        offsets[first:last].copy_(torch.from_numpy(placement.reshape(-1,k//128)))
    escape = torch.from_numpy(np.concatenate(extras)).to(device)
    return (low,codes,offsets,escape), count


def collect_inputs(model, cfg, prompts):
    found = []
    for name, prompt in prompts.items():
        blocks = ceil((len(prompt)+4)/16)
        engine = assemble_hybrid_engine(model,cfg,num_blocks=blocks,max_num_batched_tokens=128)
        engine.model_runner.enable_decode_graph(max_blocks=blocks,warmup_steps=2,reuse=True)
        reference = None

        def hook(_, args):
            nonlocal reference
            if args[0].shape == (1,cfg.hidden_size):
                reference = args[0].detach()

        handle = model.lm_head.register_forward_pre_hook(hook)
        seq = Sequence(len(found),name,prompt.copy(),max_new_tokens=4)
        engine.add_request(seq)
        try:
            while not seq.is_finished:
                step = engine.step(SamplingParams(temperature=0))
                if step["sampled_tokens"] and len(seq.output_token_ids) in (2,3):
                    assert reference is not None
                    found.append((name+":"+str(len(seq.output_token_ids)),reference.clone().contiguous()))
            assert engine.model_runner.decode_graph_stats["replays"] == 3
            assert not engine.model_runner.gdn_states.seq_to_slot
        finally:
            handle.remove()
            engine.model_runner.clear_decode_graph_cache()
    return found


def compare(reference, actual):
    assert torch.isfinite(reference).all() and torch.isfinite(actual).all()
    a,b=reference.float(),actual.float()
    delta=(a-b).double()
    return dict(bitwise_equal=bool(torch.equal(reference.view(torch.int16),actual.view(torch.int16))),
                differing_elements=int(torch.count_nonzero(reference.view(torch.int16)!=actual.view(torch.int16))),
                max_absolute_error=float(delta.abs().max()),
                relative_l2=float(delta.norm()/a.double().norm()),
                reference_argmax=int(a.argmax()), actual_argmax=int(b.argmax()))


def main(args):
    torch.set_num_threads(4)
    assert torch.cuda.get_device_capability() == (12,0)
    source=Path(__file__).with_name("lmhead12.cu")
    extension=load(name="shared_lmhead12",sources=[str(source)],verbose=True,
                   extra_cuda_cflags=["-O3","-lineinfo","--ptxas-options=-v"])
    weights, short=verified_inputs(args.model,args.prompt_artifact)
    history=json.loads(args.history.read_text())
    prompts=history["prompts"]
    assert prompts["repeat128"]==short and history["model_sha256"] == MODEL_SHA
    cfg=Qwen35Config.from_path(args.model)
    with torch.device("meta"):
        model=Qwen35ForCausalLM(cfg,FusedGatherAttention(compact_kv=True,varlen_kv=True))
    loaded=load_linears_and_dense(model,weights,"cuda",expected_linears=496,linear_backend="cuda",
        gemm_backend="ordered_prefill_gdn_ab",symmetric_vec4=True,paired_down=True,paired_gate_up=True,
        gdn_lane_pack=True)
    assert loaded["packed_linears"]==496
    for module in model.modules():
        if isinstance(module,MLP):
            module.prepare_stacked_gate_up(rowpair=True)
            module.fuse_gate_up=True
        elif isinstance(module,GatedDeltaNet):
            module.prepare_stacked_ab()
            module.fuse_decode_conv=True
        elif isinstance(module,RMSNorm):
            module.fuse_decode_norm=module.fuse_gdn_norm=True
    inputs=collect_inputs(model,cfg,prompts)
    head=model.lm_head
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("ACTIVATIONS_COLLECTED", [name for name,_ in inputs],flush=True)
    packed,tiles=pack(weights,head.weight.device)
    raw_bytes=head.weight.numel()*2
    packed_bytes=sum(t.nbytes for t in packed)
    rows=head.out_features
    dummy=torch.empty(0,device="cuda")

    def cuda_fn(op, is_packed):
        tensors=packed if is_packed else (head.weight,dummy,dummy,dummy)
        return lambda x: op(x,rows,*tensors)

    fns=dict(torch=lambda x:head(x).view(-1),
             raw4=cuda_fn(extension.raw4,False),packed4=cuda_fn(extension.packed4,True),
             raw8=cuda_fn(extension.raw8,False),packed8=cuda_fn(extension.packed8,True))
    results=dict(complete=False,model_sha256=MODEL_SHA,config_sha256=CONFIG_SHA,torch=str(torch.__version__),
                 gpu=torch.cuda.get_device_name(),raw_bytes=raw_bytes,packed_bytes=packed_bytes,
                 escape_tiles=tiles,source_sha256=sha256(source),extension_sha256=sha256(Path(extension.__file__)),
                 pack_roundtrip_weights=head.weight.numel(),correctness={},rounds=[])
    for name,x in inputs:
        values={key:fn(x) for key,fn in fns.items()}
        result={key:compare(values["torch"],value) for key,value in values.items() if key!="torch"}
        for warps in (4,8):
            assert compare(values[f"raw{warps}"],values[f"packed{warps}"])["bitwise_equal"]
            result[f"packed{warps}"]["bitwise_equal_to_matching_raw"]=True
        results["correctness"][name]=result
    print("BITWISE_WEIGHT_AND_MATCHED_ARITHMETIC_OK",flush=True)
    static=inputs[0][1].clone()
    captured={}
    for name,fn in fns.items():
        for _ in range(3):
            fn(static)
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output=fn(static)
        captured[name]=graph,output
    for _,x in inputs:
        static.copy_(x)
        for name,(graph,output) in captured.items():
            graph.replay()
            assert compare(fns[name](x),output)["bitwise_equal"]
    labels=list(captured)
    evt=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in labels]
    count=16
    for i in range(10):
        row={}
        order=labels[i%len(labels):]+labels[:i%len(labels)]
        if i >= len(labels):
            order=order[::-1]
        x=inputs[i%len(inputs)][1]
        static.copy_(x)
        for name,(start,end) in zip(order,evt,strict=True):
            graph=captured[name][0]
            graph.replay()
            start.record()
            for _ in range(count):
                graph.replay()
            end.record()
            end.synchronize()
            row[name]=start.elapsed_time(end)/count
        results["rounds"].append(row)
        print("TIMING_ROUND",i+1,row,flush=True)
    results["median_ms"]={key:median(row[key] for row in results["rounds"]) for key in fns}
    results["paired_drop_pct"]={key:median(100*(1-row[key]/row[baseline]) for row in results["rounds"])
        for key,baseline in (("packed4","raw4"),("packed8","raw8"))}
    results["complete"]=True
    with args.output.open("x") as file:
        json.dump(results,file,indent=2,allow_nan=False)
        file.write("\n")
    print("LM_HEAD_PACK12_COMPLETE",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("model","prompt-artifact","history","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    assert not args.output.exists()
    with torch.inference_mode():
        main(args)
