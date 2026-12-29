"""Train only on train splits. Freeze blend and calibration before evaluation."""
from gated_fusion_train import live, load_block, R as PREV
from expand_train import D, read, combine, metrics, news, odds, install, logits
import torch, json, hashlib, copy
from torch import nn
from torch.nn import functional as F

P=D/'clip_ensemble'
R=PREV.parent/'clip_ensemble'

def data(name):
    if name.startswith('nc_'):
        d=read(D/(name+'.pt'))
    elif name in ('added','balanced'):
        d=load_block('cache' if name=='added' else name,name+'_ids.json')
    else:
        d=combine(name)
    parts=[read(f) for f in sorted(P.glob(name+'_*.pt'))]
    ids=sum([p[2] for p in parts],[])
    index={k:i for i,k in enumerate(ids)}
    assert len(ids)==len(index) and sorted(ids)==sorted(d[3]),name
    order=torch.tensor([index[k] for k in d[3]])
    return tuple(torch.cat([p[i] for p in parts])[order].float() for i in range(2))+d

from clip_ensemble import Cross

@torch.no_grad()
def predict(m,d):
    m.eval()
    return torch.cat([m(t,v) for t,v in zip(d[0].split(256),d[1].split(256))])

def score(z,d,q,n):
    a,b=metrics(z,d[4]),news(q,n[4])
    return .65*a['accuracy']+.30*a['macro_f1']+.05*b['accuracy']

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def train():
    tr,extra,val,nt,nv=map(data,['train','added','val','nc_train','nc_val'])
    assert set(tr[5]+extra[5]).isdisjoint(val[5])
    assert nt[4].tolist()==[0,1]*(len(nt[4])//2)
    t,v,y=[torch.cat([tr[i],extra[i]]) for i in (0,1,4)]
    del tr,extra
    report=dict(counts=y.bincount().tolist(),runs=[])
    states=[]
    for seed,aux,rare in [(42,0.,1.25),(307,.12,1.6),(901,.04,1.)]:
        torch.manual_seed(seed)
        m=Cross()
        opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.05)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,14,eta_min=.00008)
        best=-1
        history=[]
        for epoch in range(1,15):
            m.train()
            pairs=torch.randperm(len(nt[4])//2)
            for step,i in enumerate(torch.randperm(len(y)).split(128)):
                a,b=t[i],v[i]
                if aux:
                    j=pairs[torch.arange(step*12,step*12+12)%len(pairs)]
                    k=torch.stack([2*j,2*j+1],1).flatten()
                    a,b=torch.cat([a,nt[0][k]]),torch.cat([b,nt[1][k]])
                z=m(a,b)
                loss=(F.cross_entropy(z[:len(i)],y[i],label_smoothing=.045,reduction='none')*
                      (1+(rare-1)*(y[i]==4))).mean()
                if aux:
                    o=odds(z[len(i):]).reshape(-1,2)
                    loss=loss+aux*(F.binary_cross_entropy_with_logits(o,torch.tensor([1.,0.]).expand_as(o))
                                   +.75*F.softplus(o[:,1]-o[:,0]).mean())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            sched.step()
            z,q=predict(m,val),predict(m,nv)
            s=score(z,val,q,nv)
            history.append(dict(epoch=epoch,validation=metrics(z,val[4]),news=news(q,nv[4]),score=s))
            print(seed,epoch,round(history[-1]['validation']['accuracy'],4),round(s,4))
            if s>best:
                best,pick,state=s,epoch,copy.deepcopy(m.state_dict())
            if epoch-pick>=4: break
        states.append(state)
        report['runs'].append(dict(seed=seed,aux=aux,rare=rare,selected=pick,history=history))
    base=live()
    install(base,read(PREV/'heads.pt'))
    temp=json.loads((PREV/'training.json').read_text())['temperature']
    def branches(d):
        out=[]
        for state in states:
            m.load_state_dict(state)
            out.append(predict(m,d))
        return torch.stack(out).mean(0),logits(base,d[2:])/temp
    c,l=branches(val)
    u,h=branches(nv)
    grid=[i/10 for i in range(2,11)]
    w=max(grid,key=lambda w:score(w*c+(1-w)*l,val,w*u+(1-w)*h,nv))
    z=w*c+(1-w)*l
    scale=min([i/100 for i in range(30,251)],key=lambda x:float(F.cross_entropy(z/x,val[4])))
    torch.save(states,R/'cross.pt')
    report.update(clip_weight=w,temperature=scale,previous_temperature=temp,
                  validation=metrics(z,val[4],scale),clip_validation=metrics(c,val[4]),
                  sha256=digest(R/'cross.pt'),previous_sha256=digest(PREV/'heads.pt'))
    (R/'training.json').write_text(json.dumps(report,indent=2))
    print('Frozen',w,scale,report['validation']['accuracy'])

if __name__=='__main__': train()
