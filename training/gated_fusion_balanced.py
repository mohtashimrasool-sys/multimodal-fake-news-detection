"""Secondary audit from the public test split, independent of training and selection."""
from gated_fusion_cache import (P,D,R,cache,verified_bytes,normalized,signatures,InvalidImageError)
from pathlib import Path
import csv,io,zipfile,json,random,zlib,struct
from collections import Counter

parts=[]
for f in P.glob("audit_*.bin"):
    lo,hi=map(int,f.stem[6:].split('-'))
    assert f.stat().st_size==hi-lo+1
    parts.append((lo,hi,f.open('rb')))
z=zipfile.ZipFile(P/'dora.bin')
origin=z.infolist()[0].header_offset
records={}
for info in z.infolist():
    if '/test/' not in info.filename:continue
    offset=info.header_offset-origin
    for lo,hi,f in parts:
        if lo<=offset and offset+info.compress_size+512<=hi:
            records[Path(info.filename).stem]=(f,offset-lo,info)
def load(k):
    f,off,info=records[k]
    f.seek(off)
    header=f.read(30)
    assert header[:4]==b'PK\x03\x04'
    n,x=struct.unpack_from('<HH',header,26)
    assert f.read(n).decode()==info.filename
    f.read(x)
    raw=f.read(info.compress_size)
    if info.compress_type==8: raw=zlib.decompress(raw,-15)
    assert len(raw)==info.file_size and info.CRC==zlib.crc32(raw)
    return raw
def collect():
    seen=set()
    fd=zipfile.ZipFile(D/'fd_images.zip')
    for s in ('train','val','test'):
        for r in csv.DictReader((D/f'fd_{s}.csv').open(encoding='utf8')):
            seen.add(normalized(r['text']))
            k='image_cache/'+Path(r['image_path']).name
            if k in fd.NameToInfo:
                try:seen.update(signatures(fd.read(k)))
                except InvalidImageError:pass
    for k,t,y in json.loads((P/'added.json').read_text()):
        seen.update({k,normalized(t)}|signatures(verified_bytes(k)))
    data=zipfile.ZipFile(P/'labels.zip')
    rows=csv.DictReader(io.TextIOWrapper(data.open('multimodal_only_samples/multimodal_test_public.tsv'),encoding='utf8'),delimiter='\t')
    rows=[(r['id'],r['clean_title'].strip(),int(r['6_way_label'])) for r in rows if r['id'] in records]
    random.Random(821).shuffle(rows)
    print('Available',Counter(r[2] for r in rows),flush=True)
    buckets=[[] for _ in range(6)]
    for k,t,y in rows:
        key=normalized(t)
        if not key or key in seen or k in seen or len(buckets[y])>=60:continue
        try:sig=signatures(load(k))
        except InvalidImageError:continue
        if seen&sig:continue
        seen.update({k,key}|sig)
        buckets[y].append((k,t,y))
    count=min(map(len,buckets))
    print('Examples per class',count,flush=True)
    assert count>0
    chosen=sum([b[:count] for b in buckets],[])
    (P/'balanced.json').write_text(json.dumps(chosen))
    (R/'balanced_ids.json').write_text(json.dumps([r[0] for r in chosen]))
    return chosen
if __name__=='__main__':
    rows=collect()
    z.close()
    del z
    cache(rows,'balanced',load)
