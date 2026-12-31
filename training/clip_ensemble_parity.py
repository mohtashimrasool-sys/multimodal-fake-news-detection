"""Compare raw app predictions against the frozen evaluation on each label."""
from clip_ensemble_features import datasets,Predictor,R,csv
import torch
import config
torch.set_num_threads(2)
p=Predictor()
p.load()
assert p.variant=='clip_ensemble'
with (R/'predictions.csv').open() as f:
    rows=[r for r in csv.DictReader(f) if r['split']=='combined900']
source=datasets()
name,items,fetch=next(x for x in source if x[0]=='test')
texts=dict(items)
for label in range(6):
    row=next(r for r in rows if int(r['label'])==label)
    k=row['id']
    args=texts[k],fetch(k)
    a=p.predict(*args)
    b=p.predict(*args,explain_result=True)
    print(label,a['predicted_class'],row['clip_ensemble'],a['confidence'],row['clip_ensemble_confidence'])
    assert a['predicted_class']==b['predicted_class']==config.FAKEDDIT_TO_APP[int(row['clip_ensemble'])]
    assert abs(float(row['clip_ensemble_confidence'])-a['confidence'])<.002
    assert a['confidence']==b['confidence'] and b['explanation']['tokens']
    assert b['explanation']['overlay'].startswith('data:image/png;base64,')
print('Six-label parity passed')
