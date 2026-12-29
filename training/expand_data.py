"""Extend the local pilot training set, keeping its test split and an additional holdout."""
import csv, zipfile, sys, random, hashlib, json, time, os
from pathlib import Path
os.environ["FND_MODEL"]="original"
sys.path.insert(0,'backend')
import torch
from predictor import Predictor, InvalidImageError

D=Path('training/data')
O=D/'expanded'
O.mkdir(exist_ok=True)
torch.set_num_threads(2)
p=Predictor()
p.load()
model=p.model.cpu().eval()
model.img_enc.to(memory_format=torch.channels_last)
z=zipfile.ZipFile(D/'fd_images.zip')
seen=set()
def keys(path, text):
    return {path, hashlib.sha256(z.read(path)).hexdigest(), ' '.join(text.casefold().split())}

@torch.inference_mode()
def cache(split, rows):
    start=time.monotonic()
    # Sort by caption length to reduce padding.
    rows.sort(key=lambda r:len(r[1]))
    for idx in range(0,len(rows),192):
        block=rows[idx:idx+192]
        dest=O/f'{split}_{idx:04}.pt'
        if dest.exists():
            assert torch.load(dest,weights_only=True)[3]==[r[0] for r in block]
            continue
        t,i=[],[]
        for j in range(0,len(block),16):
            b=block[j:j+16]
            enc=p.tokenizer([r[1] for r in b],padding=True,truncation=True,max_length=64,return_tensors='pt')
            t.append(model.encode_text(enc.input_ids,enc.attention_mask))
            pixels=torch.stack([p.transform(p.decode_image(z.read(r[0]))) for r in b])
            i.append(model.img_enc(pixels.contiguous(memory_format=torch.channels_last)))
        torch.save((torch.cat(t),torch.cat(i),torch.tensor([r[2] for r in block]),[r[0] for r in block]),dest)
        print(split,idx+len(block),'of',len(rows),round(time.monotonic()-start,1),'seconds',flush=True)

data={}
for s in ['test','val','train']:
    with (D/f'fd_{s}.csv').open(encoding='utf8') as f:
        data[s]=[('image_cache/'+Path(r['image_path']).name,r['text'].strip(),int(r['6_way_label'])) for r in csv.DictReader(f)]
    old=set(json.load(open('experiment/fd_'+s+'_ids.json')))
    for name,text,y in data[s]:
        if name in old:seen.update(keys(name,text))
extra={}
for s,n in [('test',600),('val',450),('train',99999)]:
    rows=data[s]
    random.Random(721).shuffle(rows)
    extra[s]=[]
    for name,text,y in rows:
        if name in seen or name not in z.NameToInfo or not text:continue
        key=keys(name,text)
        if key & seen:continue
        try: p.decode_image(z.read(name))
        except InvalidImageError: continue
        seen.update(key)
        extra[s].append((name,text,y))
        if len(extra[s])>=n:break
    print(s,len(extra[s]),flush=True)
(O/'manifest.json').write_text(json.dumps({s:[r[0] for r in rows] for s,rows in extra.items()}))
for s in ('train','val','test'):cache(s,extra[s])
