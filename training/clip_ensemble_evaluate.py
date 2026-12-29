"""Paired evaluation of the locked candidate. Never writes to the app."""
from clip_ensemble_train import R,PREV,Cross,read,install,live,logits,metrics,news,data,predict,digest
from gated_fusion_train import BASE
import torch,json,csv

def interval(delta):
    rng=torch.Generator().manual_seed(390)
    samples=delta[torch.randint(len(delta),(10000,len(delta)),generator=rng)].float().mean(1)
    return torch.quantile(samples,torch.tensor([.025,.975])).tolist()

def evaluate():
    meta=json.loads((R/'training.json').read_text())
    assert digest(R/'cross.pt')==meta['sha256']
    assert digest(PREV/'heads.pt')==meta['previous_sha256']
    deployed=read(BASE/'heads.pt')
    prev=read(PREV/'heads.pt')
    scale=json.loads((BASE/'settings.json').read_text())['temperature']
    states=read(R/'cross.pt')
    model=Cross()
    base=live()
    w=meta['clip_weight']
    def infer(d):
        install(base,deployed)
        a=logits(base,d[2:])/scale
        install(base,prev)
        b=logits(base,d[2:])/meta['previous_temperature']
        out=[]
        for state in states:
            model.load_state_dict(state)
            out.append(predict(model,d))
        c=torch.stack(out).mean(0)
        return dict(deployed=a,gated_fusion=b,clip=c,clip_ensemble=(w*c+(1-w)*b)/meta['temperature'])
    report={}
    seen=set()
    for name in ('train','added','val'):
        d=data(name)
        assert seen.isdisjoint(d[5])
        seen.update(d[5])
        if name=='val':
            assert metrics(infer(d)['clip_ensemble'],d[4])['correct']==meta['validation']['correct']
        else:
            z=infer(d)['clip_ensemble']
            if name=='train':
                prior=(z,d[4])
            else:
                report['training']=metrics(torch.cat([prior[0],z]),torch.cat([prior[1],d[4]]))
    with (R/'predictions.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['split','id','label','deployed','gated_fusion','clip','clip_ensemble','clip_ensemble_confidence'])
        for key,name in [('test','combined900'),('balanced','balanced360'),('nc_test','news1000')]:
            d=data(key)
            y=d[4]
            binary=key=='nc_test'
            if not binary:
                assert seen.isdisjoint(d[5])
                seen.update(d[5])
            if key=='balanced': assert y.bincount().tolist()==[60]*6
            outputs=infer(d)
            assert all(torch.isfinite(z).all() for z in outputs.values())
            r=report[name]={k:(news if binary else metrics)(z,y) for k,z in outputs.items()}
            pred=[z.argmax(1) for z in outputs.values()]
            if binary: pred=[p.ne(0).long() for p in pred]
            delta=pred[-1].eq(y).int()-pred[0].eq(y).int()
            r.update(gains=int((delta>0).sum()),losses=int((delta<0).sum()),
                     paired_delta_95=interval(delta.reshape(-1,2).float().mean(1) if binary else delta))
            conf=outputs['clip_ensemble'].softmax(1).amax(1).tolist() if not binary else ['']*len(y)
            writer.writerows(zip([name]*len(y),d[5],y.tolist(),*[p.tolist() for p in pred],conf))
            print(name,[round(r[k]['accuracy'],5) for k in outputs],r['paired_delta_95'])
    main=report['combined900']
    assert main['deployed']['correct']==692 and main['gated_fusion']['correct']==705
    assert report['news1000']['deployed']['accuracy']==.49
    report['eligible']=(main['clip_ensemble']['accuracy']>=.85 and
        main['clip_ensemble']['macro_f1']>main['deployed']['macro_f1'] and
        all(report[k]['clip_ensemble']['accuracy']>=report[k]['deployed']['accuracy']
            for k in ['balanced360','news1000']))
    (R/'evaluation.json').write_text(json.dumps(report,indent=2))
    print('Eligible',report['eligible'])

if __name__=='__main__': evaluate()
