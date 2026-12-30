"""Paired headline audit. Run from repository root with the local feature caches."""
import csv
import json
from pathlib import Path

import torch
from clip_ensemble_train import data, D
from headline import split_headline
from predictor import Predictor
import config

T = Path("training/clip_ensemble")
prefixes = ["Breaking: ", "BREAKING NEWS: ", "Just in: ", "News alert: ", "Developing story: "]

def captions(split):
    if split == 'balanced':
        return {k:t for k,t,_ in json.loads((D/'gated_fusion/balanced.json').read_text())}
    if split == 'nc_test':
        import zipfile
        with zipfile.ZipFile(D/'newsclip.zip') as z:
            meta = json.loads(z.read('test_dataset/visual_news_test.json'))
        with open('training/newsclip_predictions.csv') as f:
            return {r['caption_id']+'_'+r['image_id']:meta[r['caption_id']]['caption'].strip()
                    for r in csv.DictReader(f)}
    with (D/f'fd_{split}.csv').open(encoding='utf8') as f:
        return {'image_cache/'+Path(r['image_path']).name:r['text'].strip() for r in csv.DictReader(f)}

@torch.inference_mode()
def audit():
    p=Predictor()
    p.load()
    assert p.variant=='clip_ensemble'
    e=p.ensemble
    def score(t,v,tx,im):
        clip=torch.stack([net(t,v) for net in e.models]).mean(0)
        gated=p.model.fuse(tx.to(config.DEVICE),im.to(config.DEVICE)).cpu()
        return ((e.weight*clip+(1-e.weight)*gated/e.scale)/p.temperature).softmax(1)

    def rescore(texts, v, im):
        pieces=[]
        for i in range(0,len(texts),24):
            batch=texts[i:i+24]
            t=e.encoder.encode_text(batch).half().float()
            tok=p.tokenizer(batch,truncation=True,max_length=config.MAX_TEXT_LENGTH,
                            padding=True,return_tensors="pt").to(config.DEVICE)
            tx=p.model.encode_text(tok.input_ids,tok.attention_mask)
            pieces.append(score(t,v[i:i+24],tx,im[i:i+24]))
        return torch.cat(pieces)

    with (T/'predictions.csv').open() as f:
        archived=list(csv.DictReader(f))
    results={}
    for split,name in [('test','combined900'),('balanced','balanced360'),('nc_test','news1000')]:
        t,v,tx,im,y,ids=data(split)
        lookup=captions(split)
        texts=[lookup[k] for k in ids]
        old=score(t,v,tx,im)
        new=old.clone()
        edits=[j for j,x in enumerate(texts) if split_headline(x)[1]]
        if edits:
            new[edits]=rescore([split_headline(texts[j])[0] for j in edits],v[edits],im[edits])
        def labels(scores):
            top=scores.argmax(1)
            return top.ne(0).long() if split=='nc_test' else top
        rows=[r for r in archived if r['split']==name]
        assert [r['id'] for r in rows]==ids
        assert [int(r['clip_ensemble']) for r in rows]==labels(old).tolist()
        results[name]=dict(size=len(ids),normalized=len(edits),before=int(labels(old).eq(y).sum()),
                           after=int(labels(new).eq(y).sum()),changed=int(labels(new).ne(labels(old)).sum()))
        print(name,results[name],flush=True)

    # Each validation example gets exactly one synthetic prefix. Keep the image fixed.
    t,v,tx,im,y,ids=data('val')
    lookup=captions('val')
    plain=[split_headline(lookup[k])[0] for k in ids]
    decorated=[prefixes[i%len(prefixes)]+x for i,x in enumerate(plain)]
    cleaned=[split_headline(x)[0] for x in decorated]
    assert cleaned==plain
    print('Scoring pairs',len(plain),flush=True)
    anchor=rescore(plain,v,im)
    old=rescore(decorated,v,im)
    new=rescore(cleaned,v,im)
    assert torch.allclose(anchor,new,atol=1e-6)
    def counts(ix):
        ref=anchor[ix].argmax(1)
        return dict(pairs=len(ix),before_flips=int(old[ix].argmax(1).ne(ref).sum()),
                    after_flips=int(new[ix].argmax(1).ne(ref).sum()),
                    plain_correct=int(ref.eq(y[ix]).sum()),before_correct=int(old[ix].argmax(1).eq(y[ix]).sum()),
                    after_correct=int(new[ix].argmax(1).eq(y[ix]).sum()))
    results['stress']=counts(list(range(len(y))))
    results['prefixes']={pr.strip():counts(list(range(i,len(y),len(prefixes)))) for i,pr in enumerate(prefixes)}
    print(json.dumps(results['stress']),results['prefixes'])
    results['eligible']=(all(results[n]['after']>=results[n]['before'] for n in ['combined900','balanced360','news1000'])
                         and results['combined900']['after']>=770
                         and results['stress']['after_flips']<results['stress']['before_flips']
                         and results['stress']['after_correct']>=results['stress']['before_correct'])
    (T/'headline_audit.json').write_text(json.dumps(results,indent=2))
    assert results['eligible']

if __name__=='__main__':
    audit()
