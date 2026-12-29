"""Fit and compare candidates on validation data only. Run from project root."""
from pathlib import Path
import json, sys, hashlib
import torch
from torch.nn import functional as F
sys.path.insert(0,'backend')
from model import build_model
import config

D=Path('training/data')
O=D/'expanded'
R=Path('training/expanded_run')
torch.set_num_threads(2)
def read(f):
    return torch.load(f,map_location='cpu',weights_only=True)
def split(s):
    base=read(D/f'fd_{s}.pt')
    parts=[read(path) for path in sorted(O.glob(s+'_*.pt'))]
    ids=sum([x[3] for x in parts],[])
    assert sorted(ids)==sorted(json.loads((O/'manifest.json').read_text())[s])
    return base,tuple(torch.cat([x[k] for x in parts]) for k in range(3))+(ids,)
def combine(s):
    a,b=split(s)
    return tuple(torch.cat((a[k],b[k])) for k in range(3))+(a[3]+b[3],)
def install(model,state):
    expected={k for k in model.state_dict() if k.startswith(('t_proj.','i_proj.','gate.','classifier.'))}
    assert set(state)==expected
    model.load_state_dict(state,strict=False)
    model.eval()
def base_model():
    m,_=build_model(device=torch.device("cpu"))
    m.requires_grad_(False)
    install(m,read(Path("experiment/candidate_heads.pt")))
    return m
def odds(z):
    return z[:,0]-z[:,1:].logsumexp(1)
@torch.no_grad()
def logits(m,d):
    m.eval()
    return m.fuse(*d[:2])
def metrics(z,y,temp=1.):
    c=z.argmax(1)
    cm=torch.bincount(6*y+c,minlength=36).view(6,6)
    f1=2*cm.diag()/(cm.sum(0)+cm.sum(1)).clamp_min(1)
    return {'accuracy':float(c.eq(y).double().mean()),'correct':int(c.eq(y).sum()),
        'macro_f1':float(f1.mean()),'f1':f1.tolist(),'support':cm.sum(1).tolist(),
        'confusion':cm.tolist(),'nll':float(F.cross_entropy(z/temp,y))}
def news(z,y):
    assert y.tolist()==[0,1]*(len(y)//2)
    hit=z.argmax(1).ne(0).eq(y).double().reshape(-1,2)
    return dict(accuracy=float(hit.mean()),recall=hit.mean(0).tolist(),
                ranking=float((odds(z)[::2]>odds(z)[1::2]).double().mean()))
def train():
    R.mkdir(exist_ok=True)
    torch.manual_seed(721)
    m=base_model()
    train,val=combine('train'),combine('val')
    assert not set(train[3])&set(val[3])
    nt,nv=read(D/'nc_train.pt'),read(D/'nc_val.pt')
    modules=(m.t_proj,m.i_proj,m.gate,m.classifier)
    for head in modules:head.requires_grad_(True)
    params=[p for p in m.parameters() if p.requires_grad]
    def copy_heads():
        return {k:v.detach().clone() for k,v in m.named_parameters() if v.requires_grad}
    init=copy_heads()
    initial=metrics(logits(m,val),val[2],2.1)
    journal={'train_counts':train[2].bincount(minlength=6).tolist(),'validation_pilot':initial,
             'validation_pilot_news':news(logits(m,nv),nv[2]),'runs':[]}
    best=-1
    for seed,lr,aux,smooth in [(721,0.00018,0.0,0.04),(917,0.00012,0.18,0.02),(2026,0.0003,0.06,0.08)]:
        torch.manual_seed(seed)
        install(m,init)
        opt=torch.optim.AdamW(params,lr=lr,weight_decay=.03)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=9,eta_min=lr*.12)
        w=torch.ones(6)
        w[4]=3.
        stale=0
        local=-1
        for epoch in range(1,10):
            for head in modules:head.train()
            pairs=torch.randperm(len(nt[2])//2)
            for step,ix in enumerate(torch.randperm(len(train[2])).split(64)):
                z=m.fuse(train[0][ix],train[1][ix])
                # Weight hard targets separately from label smoothing.
                loss=(w[train[2][ix]]*F.cross_entropy(z,train[2][ix],label_smoothing=smooth,reduction="none")).mean()
                if aux:
                    j=pairs[torch.arange(step*16,(step+1)*16)%len(pairs)]
                    k=torch.stack((j*2,j*2+1),1).flatten()
                    o=odds(m.fuse(nt[0][k],nt[1][k])).view(-1,2)
                    loss=loss+aux*(F.binary_cross_entropy_with_logits(o,torch.tensor([1.,0.]).expand_as(o))+.5*F.softplus(o[:,1]-o[:,0]).mean())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
            sch.step()
            v=metrics(logits(m,val),val[2])
            n=news(logits(m,nv),nv[2])
            tr=metrics(logits(m,train),train[2])
            score=.65*v['accuracy']+.3*v['macro_f1']+.05*n['accuracy']
            journal['runs'].append(dict(seed=seed,epoch=epoch,train=tr,validation=v,news=n,score=score))
            print(seed,epoch,'train/val/F1/news',*[round(x,4) for x in [tr['accuracy'],v['accuracy'],v['macro_f1'],n['accuracy']]],flush=True)
            if score>best:
                best=score
                selected=copy_heads()
                journal['selected']=[seed,epoch]
            stale=stale+1 if score<=local else 0
            local=max(score,local)
            if stale>=3:break
    install(m,selected)
    z=logits(m,val)
    temp=min([i/100 for i in range(50,501)],key=lambda t:float(F.cross_entropy(z/t,val[2])))
    journal['temperature']=temp
    journal['base_sha256']=hashlib.sha256(config.CHECKPOINT_PATH.read_bytes()).hexdigest()
    torch.save(selected,R/'heads.pt')
    (R/'training.json').write_text(json.dumps(journal,indent=2))
    print('Selected',journal['selected'],'temperature',temp)
if __name__=='__main__':train()
