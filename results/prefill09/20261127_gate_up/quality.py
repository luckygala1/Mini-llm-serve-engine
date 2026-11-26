"""Compare all fixed-context prefill logits across archived text, code and math."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

root = Path(__file__).resolve().parent
dataset = Path('/workspace/reference/token-rush/data/quality/chunks.npz')
fingerprint = hashlib.sha256(dataset.read_bytes()).hexdigest()
source = root/'trial.py'
setup,marker,_=source.read_text().partition('with torch.inference_mode():\n    inputs={}')
assert marker
exec(compile(setup,str(source),'exec'))
torch.set_num_threads(4)
bf16_project = project
spec = importlib.util.spec_from_file_location('ordered_ops',root/'ordered'/'ops.py')
ordered_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ordered_module)
report = {'dataset_sha256':fingerprint,'checkpoint_index_sha256':prompt['checkpoint_index_sha256'],'cases':[]}

def prefill(token_ids,seq_id,mode):
    global project
    project = ordered_module.project if mode=='ordered' else bf16_project
    seq = Sequence(seq_id,'offline fixed context',token_ids,max_new_tokens=1)
    outputs=[]
    eager=runner.execute_eager
    def collect(*a,**kw):
        out=eager(*a,**kw)
        outputs.append(out.detach().view(len(token_ids),-1).cpu())
        return out
    with patch.object(MLP,'forward',make_forward(mode!='baseline')),patch.object(runner,'execute_eager',collect):
        engine.add_request(seq)
        engine.step(SamplingParams(temperature=0))
    assert seq.is_finished and not(seq.block_table or runner.gdn_states.seq_to_slot or engine.scheduler.block_manager.used_block_ids)
    assert len(outputs)==1 and torch.isfinite(outputs[0]).all()
    return outputs[0]

with torch.inference_mode(), np.load(dataset,allow_pickle=False) as data:
    for domain in ('wikitext2','code','math'):
        for idx in range(2):
            tokens=data[domain][idx,:129].astype(int).tolist()
            assert len(tokens)==129
            order=len(report['cases'])*3
            base=prefill(tokens[:-1],order,'baseline')
            for arm,mode in enumerate(('ordered','bf16'),1):
                y=prefill(tokens[:-1],order+arm,mode)
                rows=[]
                for j in range(128):
                    a,b=base[j].double(),y[j].double()
                    ap,bp=a.log_softmax(0),b.log_softmax(0)
                    target=tokens[j+1]
                    rows.append(dict(top1_same=bool(a.argmax()==b.argmax()),max_abs=(a-b).abs().max().item(),
                                     relative_l2=((a-b).norm()/a.norm()).item(),
                                     kl=(ap.exp()*(ap-bp)).sum().item(),delta_nll=(ap[target]-bp[target]).item()))
                report['cases'].append(dict(domain=domain,index=idx,mode=mode,positions=rows))
                Path('quality.json').write_text(json.dumps(report,indent=2))
                if mode=='ordered':
                    assert all(r['max_abs']==0 for r in rows)
report['complete']=True
Path('quality.json').write_text(json.dumps(report,indent=2))
