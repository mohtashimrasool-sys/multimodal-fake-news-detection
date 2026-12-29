"""Check the encoder, cached features and both attention gradient paths."""
from clip_ensemble_train import data,Cross,torch,F
from clip_ensemble_features import datasets,Encoder

def check():
    for name in ('nc_train','nc_val','nc_test'):
        block=data(name)
        assert block[4].tolist()==[0,1]*(len(block[4])//2)
    d=data('val')
    name,rows,fetch=next(datasets())
    lookup=dict(rows)
    idx=[int((d[4]==i).nonzero()[0].item()) for i in range(6)]
    keys=[d[5][i] for i in idx]
    enc=Encoder()
    t,v=enc.encode([lookup[k] for k in keys],[fetch(k) for k in keys])
    for a,b in zip((t,v),d[:2]):
        assert F.cosine_similarity(a,b[idx],dim=-1).min()>.9999
    model=Cross()
    z=model(d[0][idx],d[1][idx])
    assert z.shape==(6,6)
    F.cross_entropy(z,d[4][idx]).backward()
    for layer in [model.tv,model.vt]:
        for grad in layer.in_proj_weight.grad.chunk(3):
            assert torch.isfinite(grad).all() and grad.norm()>0
    print('Passed: raw and cached CLIP features, all six labels, both attention gradient paths')

if __name__=='__main__': check()
