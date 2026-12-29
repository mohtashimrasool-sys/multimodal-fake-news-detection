"""Verify selected weights against cached evaluation splits and score calibration."""
import sys, json, random
from pathlib import Path
import torch
sys.path.insert(0,"backend")
import os
os.environ["FND_MODEL"]="pilot"
import config
from predictor import Predictor

torch.set_num_threads(2)
p=Predictor()
p.load()
p.model.cpu()
assert p.variant=='pilot'
D=Path("training/data")
R=Path("experiment")
report=json.loads((R/'results.json').read_text())
out={}
seen=set()
for split in ['test','val','train']:
    expected=report['candidate'] if split=='test' else report['validation' if split=='val' else 'training'][report['selected_epoch']]
    entry={}
    for prefix in ('fd','nc'):
        tx,im,y,ids=torch.load(D/f'{prefix}_{split}.pt',map_location='cpu',weights_only=True)
        keys=set(ids) if prefix=='fd' else {x for pair in ids for x in pair.split('_')}
        assert not keys.intersection(seen)
        seen.update(keys)
        with torch.inference_mode():
            logits=p.model.fuse(tx,im)
            q=(logits/p.temperature).softmax(1)
            assert torch.equal(logits.argmax(1),q.argmax(1))
        score,cl=q.max(1)
        if prefix=='fd':
            correct=cl.eq(y)
            assert abs(correct.float().mean().item()-expected['fd_accuracy'])<1e-6
            entry['support']=y.bincount(minlength=6).tolist()
            entry['uncalibrated_mean_confidence']=float(logits.softmax(1).amax(1).mean())
            entry['uncalibrated_nll']=float(torch.nn.functional.cross_entropy(logits,y))
            entry['mean_confidence']=float(score.mean())
            entry['errors_at_90_plus']=int(((score>=.90)&~correct).sum())
            entry['count_at_90_plus']=int((score>=.90).sum())
            entry['negative_log_likelihood']=float(-q[torch.arange(len(y)),y].log().mean())
        else:
            correct=cl.ne(0).eq(y)
            assert correct.sum()==expected['correct']
            if split=='test':
                pairs=correct.float().reshape(-1,2).mean(1).tolist()
                rng=random.Random(42)
                samples=sorted(sum(rng.choices(pairs,k=len(pairs)))/len(pairs) for _ in range(10000))
                entry['paired_bootstrap_95']=[samples[249],samples[9749]]
        entry[prefix+'_correct']=int(correct.sum())
    out[split]=entry
print(out)
(R/'audit.json').write_text(json.dumps(out,indent=2))
