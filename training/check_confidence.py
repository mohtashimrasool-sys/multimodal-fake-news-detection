"""Reproduce warning selection and frozen benchmark checks from local feature caches."""
from clip_ensemble_evaluate import data, live, read, install, logits, predict
from clip_ensemble import Ensemble
import torch, json
from pathlib import Path


@torch.inference_mode()
def evaluate():
    torch.set_num_threads(2)
    root = Path('backend/models/clip_ensemble')
    meta = json.loads((root/'settings.json').read_text())
    model = live()
    install(model, read(root/'heads.pt'))
    ensemble = Ensemble(root, meta)
    for name in ['val', 'test', 'balanced', 'nc_test']:
        d = data(name)
        previous = logits(model, d[2:]) / meta['previous_temperature']
        clip = torch.stack([predict(m,d) for m in ensemble.models]).mean(0)
        w = meta['clip_weight']
        z = ensemble.adapt(d[0], d[1], w*clip+(1-w)*previous, meta['temperature'])
        x = torch.cat([d[0][:,0],d[1][:,0]],1)
        gates = ensemble.revision['gates']
        routed = torch.stack([((x-c)@a+b)>limit for (c,a,b),limit in gates]).all(0)
        assert not routed.any(), (name, int(routed.sum()))
        confidence, pred = (z/meta['temperature']).softmax(1).max(1)
        if name=='nc_test':
            pred=(pred!=0).long()
        correct=pred==d[4]
        confidence=torch.tensor([round(float(c),4) for c in confidence])
        if name=='val':
            threshold=next(i/100 for i in range(40,96,5)
                if correct[confidence>=i/100].float().mean()>=.90)
        assert threshold == .65
        if name == 'test':
            assert len(pred)==900 and int(correct.sum())==770
        warn=confidence<threshold
        print(name,threshold,len(pred),int(correct.sum()),int(warn.sum()),int(correct[warn].sum()),flush=True)


if __name__=='__main__':
    evaluate()
