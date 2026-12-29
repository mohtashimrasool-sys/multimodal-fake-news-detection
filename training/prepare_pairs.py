import json,glob,zipfile,random,os
from pathlib import Path
D=Path('training/data')
images={}
for f in glob.glob('training/data/dgm_*.json'):
 for r in json.load(open(f,encoding='utf8')):
  if r['image'].startswith('DGM4/origin/'): images[r['id']]=r['image'][12:]

v={}
for s in ['train','val']:
 for r in json.load(open('training/data/vn_'+s+'.json',encoding='utf8')):
  if r['id'] in images:
   assert images[r['id']]==r['image_path'].lstrip('./').replace('/images/','/')
   v[r['id']]=r['caption']
zips={f.stem[:-5]:zipfile.ZipFile(f) for f in D.glob('*_tail.zip')}
test=json.load(open(D/'merged_test.json'))['annotations']
taken={k for r in test for k in (r['id'],r['image_id'])}
tasks={}
for s in ['val','train']:
 a=json.load(open(D/f'nc_{s}.json'))['annotations']
 random.Random(42).shuffle(a)
 real={r['id'] for r in a if not r['falsified'] and r['id']==r['image_id']}
 pairs=[]
 for r in a:
  i,j=r['id'],r['image_id']
  if i not in real or not r['falsified'] or i==j or i in taken or j in taken or i not in v or j not in v:continue
  if not all(images[k] in zips[images[k].split('/')[0]].NameToInfo for k in (i,j)):continue
  pairs.append([v[i],i,j])
  for k in (i,j):
   src=images[k].split('/')[0]
   z=zips[src]
   info=z.getinfo(images[k])
   tasks[k]=(src,info.header_offset-z.infolist()[0].header_offset,info.compress_size,info.CRC,images[k])
 print(s,len(pairs),flush=True)
 taken.update(k for _,i,j in pairs for k in (i,j))
 (D/f'plan_{s}.json').write_text(json.dumps(pairs))
(D/'tasks.json').write_text(json.dumps(tasks))
print(len(tasks))
