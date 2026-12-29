"""One final comparison after selection. Writes research outputs only."""
from expand_train import R,D,O,combine,split,read,base_model,install,logits,metrics,news
from pathlib import Path
import torch, json, math, csv, hashlib, zipfile, random
info=json.loads((R/'training.json').read_text())
pilot_temp=json.loads(Path('experiment/calibration.json').read_text())['temperature']
temp=info['temperature']
train,val=combine('train'),combine('val')
old,new=split('test')
test=combine('test')
# Verify the three splits using content, not just filenames.
seen=set()
with zipfile.ZipFile(D/'fd_images.zip') as z:
    for s,d in [('train',train),('val',val),('test',test)]:
        with (D/f'fd_{s}.csv').open(encoding='utf8') as f:
            texts={'image_cache/'+Path(r['image_path']).name:' '.join(r['text'].lower().split()) for r in csv.DictReader(f)}
        keys=set()
        for k in d[3]:
            keys.update((k,hashlib.sha256(z.read(k)).hexdigest(),texts[k]))
        assert not seen.intersection(keys),s
        seen.update(keys)
        (R/(s+'_ids.json')).write_text(json.dumps(d[3]))
m=base_model()
candidate=read(R/'heads.pt')
pilot=read(Path('experiment/candidate_heads.pt'))
out={}
def paired(delta):
    rng=random.Random(329)
    boot=sorted(sum(rng.choices(delta,k=len(delta)))/len(delta) for _ in range(5000))
    return [boot[124],boot[4874]]
with (R/'predictions.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['split','id','label','pilot','candidate','pilot_score','candidate_score'])
    for s,d in [('original300',old),('additional600',new),('combined',test)]:
        install(m,pilot)
        a=logits(m,d)
        install(m,candidate)
        b=logits(m,d)
        y=d[2]
        delta=b.argmax(1).eq(y).float()-a.argmax(1).eq(y).float()
        out[s]=dict(pilot=metrics(a,y,pilot_temp),candidate=metrics(b,y,temp),
                    gains=int((delta>0).sum()),losses=int((delta<0).sum()),paired_delta_95=paired(delta.tolist()))
        if s!='combined':
            w.writerows(zip([s]*len(y),d[3],y.tolist(),a.argmax(1).tolist(),b.argmax(1).tolist(),
                             (a/pilot_temp).softmax(1).amax(1).tolist(),(b/temp).softmax(1).amax(1).tolist()))
        print(s,[(k,out[s][k]['accuracy'],out[s][k]['macro_f1']) for k in ['pilot','candidate']],out[s]['paired_delta_95'])
nc=read(D/'nc_test.pt')
out['news']={}
for k,weights in [('pilot',pilot),('candidate',candidate)]:
    install(m,weights)
    out['news'][k]=news(logits(m,nc),nc[2])
print(out['news'])
assert out['original300']['pilot']['correct']==208 and out['news']['pilot']['accuracy']==0.51
out['meets_target']=out['combined']['candidate']['accuracy']>=0.85
out['beats_pilot']=all(out[s]['candidate']['accuracy']>out[s]['pilot']['accuracy'] for s in ('original300','additional600')) and out['combined']['candidate']['macro_f1']>out['combined']['pilot']['macro_f1']
out['eligible']=out['meets_target'] and out['beats_pilot']
(R/'evaluation.json').write_text(json.dumps(out,indent=2))
