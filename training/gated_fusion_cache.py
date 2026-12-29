"""Cache additional verified training examples only. Inputs described in gated_fusion/README.md."""
from pathlib import Path
import csv, json, io, hashlib, zipfile, zlib, struct, random, time, sys, os
from collections import Counter
import torch
from PIL import Image, ImageOps
sys.path.insert(0,'backend')
os.environ['FND_MODEL']='original'
from predictor import Predictor,InvalidImageError
torch.set_num_threads(2)
D=Path('training/data')
P=D/'gated_fusion'
R=Path('training/gated_fusion')
R.mkdir(exist_ok=True)
z=zipfile.ZipFile(P/'ay.bin')
parts=[]
for file in sorted(P.glob('[0-9]*-*.bin')):
    lo,hi=map(int,file.stem.split('-'))
    assert file.stat().st_size==hi-lo+1
    parts.append((lo,hi,file.open('rb')))
assert len(parts)==6
def verified_bytes(key):
    name='images/images/'+key+'.jpg'
    if name not in z.NameToInfo:return
    info=z.getinfo(name)
    offset=info.header_offset-z.infolist()[0].header_offset
    for lo,hi,f in parts:
        if lo<=offset and offset+30+info.compress_size<=hi:
            f.seek(offset-lo)
            header=f.read(30)
            assert header[:4]==b'PK\x03\x04'
            n,x=struct.unpack_from('<HH',header,26)
            assert f.read(n).decode()==name
            f.read(x)
            if offset+30+n+x+info.compress_size>hi+1:return
            raw=f.read(info.compress_size)
            if info.compress_type==8:raw=zlib.decompress(raw,-15)
            assert len(raw)==info.file_size and zlib.crc32(raw)==info.CRC
            return raw
def normalized(t):
    return ''.join(c for c in t.casefold() if c.isalnum())
def signatures(raw):
    image=Predictor.decode_image(raw)
    thumb=image.resize((24,24),Image.Resampling.BILINEAR)
    return {hashlib.sha256(b).hexdigest() for b in (raw,thumb.tobytes())}
def source_rows():
    train={r['id'] for r in csv.DictReader(io.TextIOWrapper(z.open('multimodal_train.csv'),encoding='utf8'))}
    archive=zipfile.ZipFile(P/'labels.zip')
    stream=io.TextIOWrapper(archive.open('multimodal_only_samples/multimodal_train.tsv'),encoding='utf8')
    return [(r['id'],r['clean_title'].strip(),int(r['6_way_label'])) for r in csv.DictReader(stream,delimiter='\t') if r['id'] in train]
def prepare():
    seen=set()
    fd=zipfile.ZipFile(D/'fd_images.zip')
    for s in ('train','val','test'):
        for r in csv.DictReader((D/f'fd_{s}.csv').open(encoding='utf8')):
            seen.add(normalized(r['text']))
            k='image_cache/'+Path(r['image_path']).name
            if k in fd.NameToInfo:
                try:seen.update(signatures(fd.read(k)))
                except InvalidImageError:pass
    print('Original collection indexed',flush=True)
    rows=source_rows()
    random.Random(623).shuffle(rows)
    counts=Counter()
    chosen=[]
    cap=[1100,1000,1050,900,550,1000]
    for k,text,y in rows:
        key=normalized(text)
        if counts[y]>=cap[y] or not key or key in seen:continue
        raw=verified_bytes(k)
        if not raw:continue
        try:sigs=signatures(raw)
        except InvalidImageError:continue
        if seen&sigs:continue
        seen.update(sigs|{key})
        counts[y]+=1
        chosen.append((k,text,y))
    print('Added',counts,flush=True)
    assert len(counts)==6
    chosen.sort(key=lambda x:len(x[1]))
    (P/'added.json').write_text(json.dumps(chosen))
    (R/'added_ids.json').write_text(json.dumps([r[0] for r in chosen]))
    return chosen

@torch.inference_mode()
def cache(rows, prefix='cache', loader=verified_bytes):
    p=Predictor()
    p.load()
    m=p.model.cpu().eval()
    m.img_enc.to(memory_format=torch.channels_last)
    start=time.monotonic()
    for i in range(0,len(rows),192):
        dest=P/f'{prefix}_{i:05}.pt'
        block=rows[i:i+192]
        if dest.exists():
            assert torch.load(dest,weights_only=True)[3]==[r[0] for r in block]
            continue
        tx,im=[],[]
        for j in range(0,len(block),16):
            b=block[j:j+16]
            enc=p.tokenizer([r[1] for r in b],padding=True,truncation=True,max_length=64,return_tensors='pt')
            tx.append(m.encode_text(enc.input_ids,enc.attention_mask))
            px=torch.stack([p.transform(p.decode_image(loader(r[0]))) for r in b])
            im.append(m.img_enc(px.contiguous(memory_format=torch.channels_last)))
        tmp=dest.with_suffix('.part')
        torch.save((torch.cat(tx),torch.cat(im),torch.tensor([r[2] for r in block]),[r[0] for r in block]),tmp)
        tmp.replace(dest)
        print(i+len(block),len(rows),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    cache(json.loads((P/'added.json').read_text()) if (P/'added.json').exists() else prepare())
