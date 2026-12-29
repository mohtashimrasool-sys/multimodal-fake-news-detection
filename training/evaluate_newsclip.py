"""Run from project root using backend/venv/Scripts/python.exe training/evaluate_newsclip.py.
Download https://huggingface.co/datasets/twelcone/NewsCLIPping/resolve/main/test_dataset.zip as training/data/newsclip.zip
and https://huggingface.co/g-luo/news-clippings/resolve/main/data/merged_balanced/test.json as training/data/merged_test.json.
"""
import os
os.environ["FND_MODEL"] = "original"
import sys, zipfile, json, random, csv
from collections import defaultdict, Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'backend'))
import torch
from predictor import Predictor, InvalidImageError
import config

torch.set_num_threads(2)
z = zipfile.ZipFile('training/data/newsclip.zip')
meta = json.loads(z.read('test_dataset/visual_news_test.json'))
groups = defaultdict(dict)
for r in json.loads(Path('training/data/merged_test.json').read_text())['annotations']:
    groups[str(r['id'])][int(r['falsified'])] = str(r['image_id'])
ids = list(groups)
random.Random(42).shuffle(ids)
pairs = []
for i in ids:
    assert groups[i][0] == i and groups[i][1] != i
    j = groups[i][1]
    if i not in meta or j not in meta or not meta[i]['caption'].strip():
        continue
    paths = ['test_dataset/' + meta[k]['image_path'].lstrip('./') for k in (i,j)]
    if all(p in z.NameToInfo for p in paths) and paths[0] != paths[1]:
        pairs.append((i, paths))
print('Available pairs:',len(pairs),'of',len(ids),flush=True)
assert len(pairs) >= 500
p = Predictor()
p.load()
results = []
pending = []
@torch.inference_mode()
def score():
    enc = p.tokenizer([r[3] for r in pending], truncation=True, max_length=config.MAX_TEXT_LENGTH, padding=True, return_tensors='pt')
    images = torch.stack([r[4] for r in pending])
    probs = p.model(enc.input_ids.to(config.DEVICE), enc.attention_mask.to(config.DEVICE), images.to(config.DEVICE))['logits'].softmax(1).cpu()
    for (i,j,y,_,_),prob in zip(pending,probs):
        top = int(prob.argmax())
        results.append([i,j,y,top,int(top!=0),float(prob[top]),float(prob[0])])
    pending.clear()
    if len(results)%100==0:
        print(len(results),'scored',flush=True)

for i,paths in pairs:
    try:
        images = [p.transform(p.decode_image(z.read(path))) for path in paths]
    except InvalidImageError:
        print('Skipping undecodable pair',i)
        continue
    for y,img in enumerate(images):
        pending.append((i,groups[i][y],y,meta[i]['caption'].strip(),img))
    if len(pending)>=8:
        score()
    if len(results)+len(pending)>=1000:
        break
if pending:
    score()
assert len(results)==1000
with open('training/newsclip_predictions.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['caption_id','image_id','falsified','class_id','predicted_falsified','confidence','p_true'])
    w.writerows(results)
print('Actual, predicted:',Counter((r[2],r[4]) for r in results))
print('Classes:',Counter(r[3] for r in results))
print('Accuracy:',sum(r[2]==r[4] for r in results)/len(results))
print('Both right, both wrong, unchanged:',Counter((a[4],b[4]) for a,b in zip(results[::2],results[1::2])))
# Resample whole captions to keep the two observations together.
paired = [(int(a[4]==0)+int(b[4]==1))/2 for a,b in zip(results[::2],results[1::2])]
rng = random.Random(42)
boot = sorted(sum(rng.choices(paired,k=len(paired)))/len(paired) for _ in range(10000))
print('95% paired bootstrap CI:',boot[249],boot[9749])
print('Correct ranking:',sum(a[6]>b[6] for a,b in zip(results[::2],results[1::2])))
