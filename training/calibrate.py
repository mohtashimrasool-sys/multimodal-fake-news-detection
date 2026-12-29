"""Fit a scalar temperature only on the pilot Fakeddit validation split."""
import torch, sys, json
from pathlib import Path
sys.path.insert(0,'backend')
import os
os.environ["FND_MODEL"]="pilot"
from predictor import Predictor
torch.set_num_threads(2)
p=Predictor()
p.load()
assert p.variant=='pilot'
p.model.cpu()
with torch.inference_mode():
    t,i,y,_=torch.load('training/data/fd_val.pt',map_location='cpu',weights_only=True)
    logits=p.model.fuse(t,i)
    def nll(temp):
        return torch.nn.functional.cross_entropy(logits/temp,y).item()
    best=min([k/100 for k in range(50,501)],key=nll)
    data=dict(temperature=best,validation_nll_before=nll(1),validation_nll_after=nll(best))
    print(data)
    Path('experiment/calibration.json').write_text(json.dumps(data,indent=2))
