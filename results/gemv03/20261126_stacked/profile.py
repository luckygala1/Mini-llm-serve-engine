"""Corroborate 32 full replays at one fixed logical context and identical request state."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch
import torch.cuda.profiler

repo=Path(__file__).resolve().parents[2]
assets=Path('/workspace/Mini-llm-serve-engine')
sys.path.insert(0,str(repo/'src'))
from mini_llm.engine.cuda_graph_runner import DecodeStateSnapshot
from mini_llm.engine.hybrid_factory import build_hybrid_engine
from mini_llm.engine.sequence import Sequence, SequenceStatus
from mini_llm.sampling_params import SamplingParams

def main(output):
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert torch.cuda.mem_get_info()[0]>=24*1024**3
    checkpoint=Path('/workspace/qwen38-inference/checkpoints/qwen38-27b-gptq-mse-g128-rebuild-20261121-c21')
    prompt_file=assets/'results/requant_gpu_acceptance_20261121_c21/fixed_prompt.pt'
    prompt_artifact=torch.load(prompt_file,map_location='cpu',weights_only=True)
    manifest=json.loads((assets/'results/decode_window_acceptance/provenance.json').read_text())
    prompt=prompt_artifact['input_ids'][0].tolist()
    index_sha=hashlib.sha256((checkpoint/'quantized_index.json').read_bytes()).hexdigest()
    assert index_sha==manifest['checkpoint_index_sha256']==prompt_artifact['checkpoint_index_sha256']
    assert prompt==manifest['prompt_ids']
    engine,_=build_hybrid_engine('/workspace/models/Qwen3.8-27B',checkpoint,
                                 attention_backend='graph_paged',decode_graph=True,
                                 gemv_backend='decoder_mlp_head_vec4',graph_max_blocks=4,graph_max_window_steps=4)
    runner=engine.model_runner
    from mini_llm.models.qwen3_5.ops import RMSNorm
    for module in runner.model.modules():
        if isinstance(module, RMSNorm):
            module.fuse_decode_norm = True
            module.fuse_gdn_norm = True
    from mini_llm.models.qwen3_5.model import GatedDeltaNet
    convs=[m for m in runner.model.modules() if isinstance(m,GatedDeltaNet)]
    assert len(convs)==48
    for m in convs:
        m.fuse_decode_conv=True
    from mini_llm.models.qwen3_5.model import MLP
    mlps = [m for m in runner.model.modules() if isinstance(m, MLP)]
    assert len(mlps) == 64
    for m in mlps:
        m.prepare_stacked_gate_up()
        m.fuse_gate_up = True
    runner.check_finite=False
    seq=Sequence(1,'fixed context node profile',prompt,max_new_tokens=38)
    engine.add_request(seq)
    sampling=SamplingParams(temperature=0)
    engine.step(sampling)
    # Run normal Decode until the desired fixed starting position.
    for _ in range(16):
        engine.step_decode_window(sampling,max_steps=1)
    assert seq.num_computed_tokens==32==runner.gdn_states.processed_tokens[1]
    sess=runner._graph_sessions[1]
    runner.kv_cache.block_manager.ensure_capacity(seq,33)
    batch=runner._build_graph_decode_batch(seq,32)
    sess.static_inputs.load_graph_batch(batch,initialize_state=True,block_size=16)
    original=DecodeStateSnapshot(runner.kv_cache,runner.gdn_states,1,sess.static_inputs.slot_mapping)
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    try:
        for index in range(32):
            torch.cuda.nvtx.range_push('S16_FIXED_RESTORE')
            try:
                original.restore()
                sess.invalidate_feedback()
            finally:
                torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push(f'S16_FIXED_REPLAY_{index+1:02d}')
            try:
                _,tokens=sess.replay_window(batch,num_steps=1)
            finally:
                torch.cuda.nvtx.range_pop()
        # One collection after 32 queued Replays. Restores and submissions use the owner stream.
        actual=int(tokens.cpu()[0])
        torch.cuda.synchronize()
    finally:
        torch.cuda.profiler.stop()
    prior=json.loads((repo/'results/kv_projection/20261125_d478653/engine.json').read_text())
    expected=prior['diagnostics'][1]['ids'][17]
    assert actual==expected,(actual,expected)
    original.restore()
    runner.free_sequence(seq)
    seq.status=SequenceStatus.FINISHED
    assert not runner._graph_sessions and not runner.gdn_states.seq_to_slot
    assert not runner.kv_cache.block_manager.used_block_ids
    Path(output).write_text(json.dumps(dict(replays=32,input_position=32,effective_kv_length=33,
                                         token=actual,restored_before_each=True,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,checkpoint_index_sha256=index_sha,commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()),indent=2))
    print('FIXED_CONTEXT_32_REPLAYS_COMPLETE',flush=True)

if __name__=='__main__':
    main(sys.argv[1])
