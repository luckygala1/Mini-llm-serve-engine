"""Exercise actual safetensors IO and Mini engine requests against signed-code reference math."""
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn

from mini_llm.attention.naive import NaivePagedAttentionBackend
from mini_llm.engine.hybrid_factory import assemble_hybrid_engine
from mini_llm.engine.sequence import Sequence
from mini_llm.models.qwen3_5.config import Qwen35Config
from mini_llm.models.qwen3_5.loader import replace_module
from mini_llm.models.qwen3_5.model import Qwen35ForCausalLM
from mini_llm.sampling_params import SamplingParams
from shared_w4 import load_linears_and_dense


class SignedReference(nn.Module):
    def __init__(self, signed, scales):
        super().__init__()
        self.register_buffer("weight", (signed.view(*scales.shape, 128).float() *
                                       scales.float().unsqueeze(-1)).reshape_as(signed))

    def forward(self, x):
        weight = self.weight if x.numel() == x.shape[-1] else self.weight.bfloat16().float()
        return F.linear(x.float(), weight).bfloat16()


def compare_request(model, config):
    engine = assemble_hybrid_engine(model, config, device="cpu", dtype=torch.bfloat16, block_size=4,
                                    num_blocks=8, max_num_batched_tokens=8)
    seq = Sequence(0, "fixed input", [2,4,6,8,10,12,14,16], max_new_tokens=4)
    engine.add_request(seq)
    logits = []
    def sample(scores, params):
        logits.append(scores.detach().clone())
        return scores.argmax(-1)
    with patch.object(engine.sampler, "sample", sample):
        for _ in range(4):
            engine.step(SamplingParams(temperature=0))
    assert seq.is_finished and not engine.model_runner.gdn_states.seq_to_slot
    assert not engine.scheduler.block_manager.used_block_ids
    return torch.cat(logits), seq.output_token_ids


def main(destination):
    torch.manual_seed(2711)
    torch.set_num_threads(2)
    config = Qwen35Config(hidden_size=128, intermediate_size=256, vocab_size=127, num_hidden_layers=2,
                          num_attention_heads=4,num_key_value_heads=2,head_dim=32,
                          layer_types=("linear_attention","full_attention"),
                          linear_num_key_heads=2,linear_num_value_heads=4,linear_key_head_dim=32,
                          linear_value_head_dim=32,linear_conv_kernel_dim=4,max_position_embeddings=128)
    def make_model():
        return Qwen35ForCausalLM(config, NaivePagedAttentionBackend(), gdn_backend="reference")
    reference = make_model().bfloat16()
    reference.rotary_emb.initialize('cpu')
    disk = {}
    linears = 0
    with torch.no_grad():
        for p in reference.parameters():
            p.copy_(torch.randn_like(p)*0.08)
        for name, module in list(reference.named_modules()):
            if not isinstance(module, nn.Linear) or name=="lm_head":
                continue
            n,k=module.weight.shape
            signed=torch.randint(-8,8,(n,k),dtype=torch.int32)
            scales=(0.005+torch.rand((n,k//128))*0.012).bfloat16()
            fields=(signed+8).view(n,k//8,8).long() << (4*torch.arange(8))
            stem="model."+name
            disk[stem+".weight_packed"]=fields.sum(-1).int()
            disk[stem+".weight_shape"]=torch.tensor([n,k])
            disk[stem+".weight_scale"]=scales
            replace_module(reference,name,SignedReference(signed,scales))
            linears+=1
        for name,p in reference.named_parameters():
            disk[name if name=="lm_head.weight" else "model."+name]=p.detach().contiguous()
    with tempfile.TemporaryDirectory() as td:
        file=Path(td)/"model.safetensors"
        save_file(disk,str(file))
        with torch.device("meta"):
            candidate=make_model()
        report=load_linears_and_dense(candidate,file,"cpu",expected_linears=linears,linear_backend="reference")
        with torch.inference_mode():
            a,ids=compare_request(reference,config)
            b,other_ids=compare_request(candidate,config)
        assert a.shape==(4,127) and torch.isfinite(a).all() and torch.equal(a,b) and ids==other_ids
        report.update(torch=str(torch.__version__),kind="CPU synthetic hybrid model",logits_shape=list(a.shape),
                      generated=ids,finite=True,max_absolute_error=float((a-b).abs().max()))
    destination.write_text(json.dumps(report,indent=2)+'\n')


if __name__ == "__main__":
    main(Path(sys.argv[1]))
