"""Frozen CLIP features for CLIP ensemble. Run from the repository root."""
import os,sys,torch,json,csv,zipfile,time
from pathlib import Path
from torch.nn import functional as F
from torchvision import transforms
from transformers import CLIPModel, CLIPTokenizer
sys.path.insert(0,'backend')
from predictor import Predictor
D=Path('training/data')
P=D/'clip_ensemble'
R=Path('training/clip_ensemble')
R.mkdir(exist_ok=True)
torch.set_num_threads(2)
def read(file):
    return torch.load(file,map_location='cpu',weights_only=True)

from clip_ensemble import Encoder as SharedEncoder

class Encoder(SharedEncoder):
    def __init__(self):
        super().__init__(P/'clip')
    def encode(self,texts,images):
        return super().encode(texts,[Predictor.decode_image(raw) for raw in images])

def datasets():
    from gated_fusion_cache import verified_bytes
    from expand_train import combine
    from cache_features import news,test
    fd=zipfile.ZipFile(D/'fd_images.zip')
    for s in ['val','train','test']:
        text={'image_cache/'+Path(r['image_path']).name:r['text'].strip() for r in csv.DictReader((D/f'fd_{s}.csv').open(encoding='utf8'))}
        ids=combine(s)[3]
        yield s,[(k,text[k]) for k in ids],fd.read
    for s,rows in list(news())+list(test()):
        mapping={r[3]:r[1] for r in rows}
        yield s,[(r[3],r[0]) for r in rows],mapping.__getitem__
    yield 'added',[(k,t) for k,t,y in json.loads((D/'gated_fusion/added.json').read_text())],verified_bytes
    from gated_fusion_balanced import load
    yield 'balanced',[(k,t) for k,t,y in json.loads((D/'gated_fusion/balanced.json').read_text())],load

def cache():
    encoder=Encoder()
    torch.set_num_threads(2)
    start=time.monotonic()
    for name,rows,fetch in datasets():
        rows.sort(key=lambda r:len(r[1]))
        for i in range(0,len(rows),240):
            dest=P/f'{name}_{i:05}.pt'
            block=rows[i:i+240]
            ids=[r[0] for r in block]
            if dest.exists():
                assert read(dest)[2]==ids
                continue
            ts,vs=[],[]
            for j in range(0,len(block),24):
                b=block[j:j+24]
                t,v=encoder.encode([r[1] for r in b],[fetch(r[0]) for r in b])
                ts.append(t.half())
                vs.append(v.half())
            tmp=dest.with_suffix('.part')
            torch.save((torch.cat(ts),torch.cat(vs),ids),tmp)
            tmp.replace(dest)
            print(name,i+len(block),len(rows),round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':cache()
