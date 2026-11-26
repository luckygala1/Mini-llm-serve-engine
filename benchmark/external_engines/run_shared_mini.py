"""Single-request smoke and timings on the fixed public W4 artifact."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from mini_llm.attention.graph_paged import GraphPagedAttentionBackend
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.model import GatedDeltaNet, MLP, Qwen35ForCausalLM
from mini_llm.models.qwen3_5.ops import RMSNorm
from mini_llm.ops.int4_linear import Int4Linear
from mini_llm.sampling_params import SamplingParams
from shared_w4 import load_linears_and_dense

MODEL_SHA = "c99b7605df7431d56d1917c4e8487e62d2dad4e00d839fac2dc01beb7dcbbe91"
CONFIG_SHA = "5a7682704f8c5d356fad32a7d1ae1d6bd4949962d3096a37e56aa4c6d8f12014"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8*1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def run(model_dir, prompt_artifact, output):
    file = model_dir / "model.safetensors"
    if file.stat().st_size != 17646863912 or sha256(file) != MODEL_SHA:
        raise ValueError("Full public checkpoint checksum mismatch")
    if sha256(model_dir/"config.json") != CONFIG_SHA:
        raise ValueError("Public model configuration checksum mismatch")
    ids = torch.load(prompt_artifact,map_location="cpu",weights_only=True)["input_ids"]
    if ids.shape != (1,16):
        raise ValueError("Expected the fixed 16-token artifact")
    prompt = ids[0].tolist()*8
    cfg = Qwen35Config.from_path(model_dir)
    with torch.device("meta"):
        model = Qwen35ForCausalLM(cfg, GraphPagedAttentionBackend())
    loaded = load_linears_and_dense(model,file,"cuda",expected_linears=496,linear_backend="cuda")
    if loaded != {"packed_linears":496,"dense_parameters":355,"consumed_tensor_keys":1843}:
        raise RuntimeError(f"Incomplete public checkpoint mapping: {loaded}")
    for m in model.modules():
        if isinstance(m, MLP):
            m.prepare_stacked_gate_up()
            m.fuse_gate_up = True
        if isinstance(m, GatedDeltaNet):
            m.fuse_decode_conv = True
        if isinstance(m, RMSNorm):
            m.fuse_decode_norm = m.fuse_gdn_norm = True
    engine = assemble_hybrid_engine(model,cfg,max_num_batched_tokens=128)
    runner = engine.model_runner
    runner.enable_decode_graph(max_blocks=10,warmup_steps=1)
    sample = SamplingParams(temperature=0)
    result = dict(model_sha256=MODEL_SHA,config_sha256=CONFIG_SHA,prompt_ids=prompt,
                  torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),loaded=loaded,trials=[])
    for index in range(6):
        seq = Sequence(index,"shared W4 fixed input",prompt.copy(),max_new_tokens=20)
        runner.check_finite = index==0
        before = runner.decode_graph_stats.copy()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        engine.add_request(seq)
        marks=[]
        for _ in range(20):
            engine.step(sample)
            marks.append(time.perf_counter())
        torch.cuda.synchronize()
        end=time.perf_counter()
        delta={k:v-before[k] for k,v in runner.decode_graph_stats.items()}
        assert seq.is_finished and len(seq.output_token_ids)==20
        assert tuple(delta[k] for k in ("captures","replays","eager_fallbacks"))==(1,19,1)
        assert not (seq.block_table or runner._graph_sessions or runner.gdn_states.seq_to_slot or
                    engine.scheduler.block_manager.used_block_ids)
        assert all(m.reference_calls==0 for m in model.modules() if isinstance(m,Int4Linear))
        if index:
            assert seq.output_token_ids==result["trials"][0]["token_ids"]
        result["trials"].append(dict(diagnostic=runner.check_finite,token_ids=seq.output_token_ids,graph=delta,
            ttft_ms=1000*(marks[0]-start),total_ms=1000*(end-start),
            tpot_including_first_decode_ms=1000*(end-marks[0])/19,
            tpot_steady_ms=1000*(end-marks[1])/18,peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        output.write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for name in ("model","prompt-artifact","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new result path")
    run(args.model,args.prompt_artifact,args.output)
