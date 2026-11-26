"""Load the archived, independently hashed W4 row through Mini's actual adapter."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import torch
from torch import nn
from safetensors.torch import save_file
from shared_w4 import load_linears_and_dense


def main(ranges, probe, output):
    hashes=json.loads(probe.read_text())["attempts"][0]["first_row_sha256"]
    def checked(name,dtype):
        raw=(ranges/name).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==hashes[name]
        return torch.frombuffer(bytearray(raw),dtype=dtype).clone()
    words=checked("weight_packed",torch.int32).view(1,-1)
    scales=checked("weight_scale",torch.bfloat16).view(1,-1)
    assert checked("weight_shape",torch.int64).tolist()==[5120,17408]
    with tempfile.TemporaryDirectory() as td:
        file=Path(td)/"row.safetensors"
        save_file({"model.down.weight_shape":torch.tensor([1,17408]),"model.down.weight_packed":words,
                   "model.down.weight_scale":scales},str(file))
        model=nn.Module()
        with torch.device("meta"):
            model.down=nn.Linear(17408,1,bias=False)
        result=load_linears_and_dense(model,file,"cpu",expected_linears=1,linear_backend="reference")
        signed=(((words[:,:,None] >> (4*torch.arange(8))) & 15)-8).reshape(-1,128)
        ref=(signed*scales.float().T).view(1,-1)
        torch.manual_seed(2712)
        errors=[]
        for t in (1,16,128):
            x=torch.randn(t,17408,dtype=torch.bfloat16)
            w=ref if t==1 else ref.bfloat16().float()
            expected=(x.float() @ w.T).bfloat16()
            actual=model.down(x)
            assert torch.isfinite(actual).all() and torch.equal(actual,expected)
            errors.append(dict(rows=t,finite=True,max_abs=(actual-expected).abs().max().item()))
        assert torch.equal(model.down.dequantize(),ref)
        result.update(real_weight_count=ref.numel(),actual_row_sha256=hashes,activation_source="seeded BF16",
                      checks=errors,device="cpu")
    output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
