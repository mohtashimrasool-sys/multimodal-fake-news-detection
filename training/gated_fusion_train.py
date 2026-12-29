"""Gated fusion. No test examples are loaded for model selection."""
from expand_train import D,read,combine,install,logits,metrics,news,odds
from pathlib import Path
from model import build_model
from torch.nn import functional as F
import torch,json,hashlib,config

P=D/'gated_fusion'
R=Path('training/gated_fusion')
BASE=Path('backend/models/expanded')

def load_block(prefix,manifest):
    pieces=[read(path) for path in sorted(P.glob(prefix+'_*.pt'))]
    ids=sum([r[3] for r in pieces],[])
    assert ids==json.loads((R/manifest).read_text()) and len(ids)==len(set(ids))
    return tuple(torch.cat([r[k] for r in pieces]) for k in range(3))+(ids,)

def live():
    m,_=build_model(device=torch.device('cpu'))
    m.requires_grad_(False)
    install(m,read(BASE/'heads.pt'))
    return m

def train():
    torch.manual_seed(321)
    m=live()
    old,val=combine('train'),combine('val')
    add=load_block('cache','added_ids.json')
    train=tuple(torch.cat((old[k],add[k])) for k in range(3))+(old[3]+add[3],)
    assert not set(train[3])&set(val[3])
    nt,nv=read(D/'nc_train.pt'),read(D/'nc_val.pt')
    modules=(m.t_proj,m.i_proj,m.gate,m.classifier)
    for head in modules: head.requires_grad_(True)
    params=[p for p in m.parameters() if p.requires_grad]
    def snapshot():
        return {k:v.detach().clone() for k,v in m.named_parameters() if v.requires_grad}
    initial=snapshot()
    results=dict(initial_validation=metrics(logits(m,val),val[2],1.17),
                 initial_news=news(logits(m,nv),nv[2]),
                 train_counts=train[2].bincount().tolist(),extra_counts=add[2].bincount().tolist(),epochs=[])
    print('Training counts',results['train_counts'],flush=True)
    best=-1
    # Uniform training, then a paired auxiliary objective, then a more strongly regularized run.
    for seed,lr,aux,smooth,feature_dropout,rare in [
        (421,0.00009,0.,0.035,0.03,1.25),
        (806,0.00012,0.12,0.06,0.08,1.65),
        (528,0.00020,0.04,0.08,0.15,1.0)]:
        torch.manual_seed(seed)
        install(m,initial)
        opt=torch.optim.AdamW(params,lr=lr,weight_decay=.04)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=7,eta_min=lr*.1)
        weights=torch.ones(6)
        weights[4]=rare
        stale=0
        local=-1
        for epoch in range(1,8):
            for module in modules: module.train()
            pairs=torch.randperm(len(nt[2])//2)
            for step,idx in enumerate(torch.randperm(len(train[2])).split(96)):
                x,y,labels=[train[k][idx] for k in range(3)]
                z=m.fuse(F.dropout(x,feature_dropout),F.dropout(y,feature_dropout))
                loss=(weights[labels]*F.cross_entropy(z,labels,label_smoothing=smooth,reduction='none')).mean()
                if aux:
                    j=pairs[torch.arange(step*16,step*16+16)%len(pairs)]
                    k=torch.stack((j*2,j*2+1),1).flatten()
                    o=odds(m.fuse(nt[0][k],nt[1][k])).reshape(-1,2)
                    loss=loss+aux*(F.binary_cross_entropy_with_logits(o,torch.tensor([1.,0.]).expand_as(o))+0.75*F.softplus(o[:,1]-o[:,0]).mean())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
                opt.step()
            schedule.step()
            tr=metrics(logits(m,train),train[2])
            v=metrics(logits(m,val),val[2])
            n=news(logits(m,nv),nv[2])
            score=.65*v['accuracy']+.30*v['macro_f1']+.05*n['accuracy']
            info=dict(seed=seed,epoch=epoch,lr=lr,aux=aux,smoothing=smooth,dropout=feature_dropout,rare=rare,
                      train=tr,validation=v,news=n,score=score)
            results['epochs'].append(info)
            print(seed,epoch,'train,val,F1,news',*[round(a,4) for a in (tr['accuracy'],v['accuracy'],v['macro_f1'],n['accuracy'])],flush=True)
            if score>best:
                best=score
                chosen=snapshot()
                results['selected']=[seed,epoch]
                torch.save(chosen,R/'heads.pt')
            stale=0 if score>local else stale+1
            local=max(local,score)
            if stale>=3: break
    install(m,chosen)
    v=logits(m,val)
    results['temperature']=min([k/100 for k in range(50,501)],key=lambda t:float(F.cross_entropy(v/t,val[2])))
    results['base_sha256']=hashlib.sha256(config.CHECKPOINT_PATH.read_bytes()).hexdigest()
    results['heads_sha256']=hashlib.sha256((R/'heads.pt').read_bytes()).hexdigest()
    (R/'training.json').write_text(json.dumps(results,indent=2))
    print('Selected',results['selected'],'temperature',results['temperature'])
if __name__=='__main__':train()
