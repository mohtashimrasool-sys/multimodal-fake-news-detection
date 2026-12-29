"""Final paired evaluation. The candidate is fixed before any test split is opened."""
from gated_fusion_train import R,BASE,load_block,live
from expand_train import read,combine,split,install,logits,metrics,news,D
import csv, json, torch, random, hashlib
meta=json.loads((R/'training.json').read_text())
assert hashlib.sha256((R/'heads.pt').read_bytes()).hexdigest()==meta['heads_sha256']
before=read(BASE/'heads.pt')
after=read(R/'heads.pt')
base_t=json.loads((BASE/'settings.json').read_text())['temperature']
new_t=meta['temperature']
m=live()
old,new=split('test')
all_test=combine('test')
balanced=load_block('balanced','balanced_ids.json')
assert set(balanced[3]).isdisjoint(json.loads((R/'added_ids.json').read_text()))
assert balanced[2].bincount().tolist()==[60]*6

def interval(delta):
    g=torch.Generator().manual_seed(390)
    means=delta[torch.randint(len(delta),(10000,len(delta)),generator=g)].float().mean(1)
    return torch.quantile(means,torch.tensor([.025,.975])).tolist()

report={}
with (R/'predictions.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['split','id','label','deployed','gated_fusion','deployed_score','gated_fusion_score'])
    for name,d in [('original300',old),('additional600',new),('combined900',all_test),('balanced360',balanced)]:
        install(m,before)
        a=logits(m,d)
        install(m,after)
        b=logits(m,d)
        y=d[2]
        x=a.argmax(1)
        z=b.argmax(1)
        delta=z.eq(y).int()-x.eq(y).int()
        report[name]=dict(deployed=metrics(a,y,base_t),gated_fusion=metrics(b,y,new_t),
                          gains=int((delta>0).sum()),losses=int((delta<0).sum()),paired_delta_95=interval(delta))
        if name!='combined900':
            writer.writerows(zip([name]*len(y),d[3],y.tolist(),x.tolist(),z.tolist(),
                  (a/base_t).softmax(1).amax(1).tolist(),(b/new_t).softmax(1).amax(1).tolist()))
        print(name,[(key,report[name][key]['correct'],report[name][key]['macro_f1']) for key in ('deployed','gated_fusion')],report[name]['paired_delta_95'])
nc=read(D/'nc_test.pt')
report['news1000']={}
pred=[]
for key,weights in [('deployed',before),('gated_fusion',after)]:
    install(m,weights)
    raw=logits(m,nc)
    report['news1000'][key]=news(raw,nc[2])
    pred.append(raw.argmax(1).ne(0).eq(nc[2]).float().reshape(-1,2).mean(1))
report['news1000']['paired_delta_95']=interval(pred[1]-pred[0])
assert report['combined900']['deployed']['correct']==692 and report['news1000']['deployed']['accuracy']==0.49
print(report['news1000'])
main=report['combined900']
report['meets_target']=main['gated_fusion']['accuracy']>=.85
report['better']=all(main['gated_fusion'][k]>main['deployed'][k] for k in ('accuracy','macro_f1')) and all(report[s]['gated_fusion']['accuracy']>=report[s]['deployed']['accuracy'] for s in ('balanced360','news1000'))
report['eligible']=report['meets_target'] and report['better']
(R/'evaluation.json').write_text(json.dumps(report,indent=2))
