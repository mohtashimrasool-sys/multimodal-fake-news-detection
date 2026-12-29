"""Read selected original photos using ZIP offsets verified against the central directory."""
from concurrent.futures import ThreadPoolExecutor
import json, struct, zipfile, zlib, time
from pathlib import Path
from urllib.request import Request,urlopen
from PIL import Image
import io

D=Path('training/data')
tasks=json.loads((D/'tasks.json').read_text())
def fetch(k):
    src,offset,n,crc,name=tasks[k]
    out=D/f'vn_{int(k)}.jpg'
    if out.exists() and zlib.crc32(out.read_bytes())==crc: return True
    assert src in ('bbc','guardian','usa_today','washington_post')
    url='https://huggingface.co/datasets/rshaojimmy/DGM4/resolve/main/origin/'+src+'.zip'
    for attempt in range(3):
        try:
            req=Request(url,headers={'Range':f'bytes={offset}-{offset+n+511}'})
            with urlopen(req,timeout=25) as f:
                assert f.status==206
                b=f.read(n+512)
            assert b[:4]==b'PK\x03\x04'
            fn,ex=struct.unpack_from('<HH',b,26)
            assert b[30:30+fn].decode()==name
            start=30+fn+ex
            raw=b[start:start+n]
            if b[8]==8: raw=zlib.decompress(raw,-15)
            assert zlib.crc32(raw)==crc
            with Image.open(io.BytesIO(raw)) as im: im.verify()
            out.write_bytes(raw)
            return True
        except Exception as e:
            if attempt==2: print(k,type(e).__name__,str(e)[:60],flush=True)
            time.sleep(1+attempt)
    return False

if __name__=='__main__':
    keys=list(tasks)
    if not fetch(keys[0]): raise RuntimeError("Check network and range support")
    with ThreadPoolExecutor(6) as pool:
        for i,ok in enumerate(pool.map(fetch,keys)):
            if i%100==0: print(i,len(keys),flush=True)
    for s in ['val','train']:
        pairs=json.loads((D/f'plan_{s}.json').read_text())
        keep=[r for r in pairs if all((D/f'vn_{k}.jpg').exists() for k in r[1:])]
        print(s,len(keep))
        (D/f'pairs_{s}.json').write_text(json.dumps(keep))
