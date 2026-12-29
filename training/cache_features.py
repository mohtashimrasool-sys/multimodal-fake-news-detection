"""Cache frozen encoder features for CPU fine-tuning. Run from project root."""
import csv, hashlib, json, random, sys, zipfile, os
os.environ['FND_MODEL']='original'
from pathlib import Path
import torch
sys.path.insert(0, 'backend')
from predictor import Predictor, InvalidImageError

D = Path("training/data")
torch.set_num_threads(2)

def fd():
    z = zipfile.ZipFile(D/'fd_images.zip')
    taken = set()
    for split, limit in [('test',300),('val',300),('train',1500)]:
        with (D/f'fd_{split}.csv').open(encoding='utf8') as f:
            rows = list(csv.DictReader(f))
        random.Random(42).shuffle(rows)
        rows.sort(key=lambda r: r['6_way_label']!='4')
        found = []
        for r in rows:
            path = 'image_cache/'+Path(r['image_path']).name
            if path not in z.NameToInfo: continue
            raw = z.read(path)
            text = r['text'].strip()
            keys = {hashlib.sha256(raw).hexdigest(),text.casefold()}
            if not text or keys & taken: continue
            try: p.decode_image(raw)
            except InvalidImageError: continue
            taken.update(keys)
            found.append((text,raw,int(r['6_way_label']),path))
            if len(found)==limit: break
        yield 'fd_'+split,found

def test():
    z = zipfile.ZipFile(D/'newsclip.zip')
    meta = json.loads(z.read('test_dataset/visual_news_test.json'))
    with open('training/newsclip_predictions.csv') as f:
        rows=list(csv.DictReader(f))
    yield 'nc_test',[(meta[r['caption_id']]['caption'].strip(),z.read('test_dataset/'+meta[r['image_id']]['image_path'].lstrip('./')),int(r['falsified']),r['caption_id']+'_'+r['image_id']) for r in rows]

def news():
    for s in ['train','val']:
        rows=json.loads((D/f'pairs_{s}.json').read_text())
        yield 'nc_'+s,[(text,(D/f'vn_{k}.jpg').read_bytes(),y,str(i)+'_'+str(k)) for text,i,j in rows for y,k in enumerate((i,j))]

@torch.inference_mode()
def encode(name,rows):
    tx,im=[],[]
    for i in range(0,len(rows),12):
        batch=rows[i:i+12]
        enc=p.tokenizer([r[0] for r in batch],padding=True,truncation=True,max_length=64,return_tensors='pt')
        m=enc.attention_mask.unsqueeze(-1)
        h=p.model.text_enc(input_ids=enc.input_ids,attention_mask=enc.attention_mask).last_hidden_state
        tx.append(((h*m).sum(1)/m.sum(1)).cpu())
        im.append(p.model.img_enc(torch.stack([p.transform(p.decode_image(r[1])) for r in batch])).cpu())
        if i%240==0: print(name,i,len(rows),flush=True)
    torch.save((torch.cat(tx),torch.cat(im),torch.tensor([r[2] for r in rows]),[r[3] for r in rows]),D/(name+'.pt'))

if __name__=='__main__':
    p=Predictor()
    p.load()
    p.model.cpu()
    for task in sys.argv[1:]:
        for name,rows in {'fd':fd,'test':test,'news':news}[task]():
            encode(name,rows)
