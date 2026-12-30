"""Fit from local caches only. Never overwrite the active model."""
import sys,os,csv
from pathlib import Path
sys.path[:0]=['training','backend']
os.environ['HF_HUB_OFFLINE']='1'
from clip_ensemble_train import data, read
import torch
torch.set_num_threads(2)
W=Path('training/data/external_trial')
P=Path('backend/models/clip_ensemble')
rows=list(csv.DictReader(open(W/'manifest.csv',encoding='utf8')))
ext,_=read(W/'external.pt')
idx=lambda s:torch.tensor([i for i,r in enumerate(rows) if r['split']==s])
train=idx('train')
x=ext[train]
y=torch.tensor([int(rows[i]['label']) for i in train])
assert y.bincount().tolist()==[8]*6
def features(d):return torch.cat([d[0][:,0],d[1][:,0]],1)
# Ridge classifier with a centered feature matrix and a separate domain detector.
def fit(x,y,lam):
 center=x.mean(0)
 bias=y.mean(0)
 z=x-center
 return center,torch.linalg.solve(z.T@z+lam*torch.eye(z.shape[1]),z.T@(y-bias)),bias
def apply(x,head):
 mu,w,b=head
 return (x-mu)@w+b
head=fit(x,torch.nn.functional.one_hot(y,6).float(),0.18)
legacy=torch.cat([features(data(s)) for s in ['train','added']])
detector=fit(torch.cat([legacy,x.repeat(32,1)]),torch.cat([torch.zeros(len(legacy)),torch.ones(len(x)*32)]),0.5)
val=features(data('val'))
# Safety margin of one validation standard deviation above the highest background score.
v=apply(val,detector)
threshold=float(v.max()+v.std())
# Fit temperature on leave-one-out external training logits only.
loo=[]
for i in range(len(x)):
 keep=torch.arange(len(x))!=i
 loo.append(apply(x[i],fit(x[keep],torch.nn.functional.one_hot(y[keep],6).float(),.18)))
temp=min([j/100 for j in range(5,101)],key=lambda t:torch.nn.functional.cross_entropy(torch.stack(loo)/t,y).item())
print('temperature',temp)

subset=features(data('train'))[::3]
sparse=fit(torch.cat([subset,x.repeat(12,1)]),
           torch.cat([torch.zeros(len(subset)),torch.ones(len(x)*12)]),0.5)
sparse_threshold=max(.35,float(apply(val,sparse).max()))
torch.save(dict(head=head, detector=detector, threshold=threshold, temp=temp,
                sparse=sparse, sparse_threshold=sparse_threshold), W/'refitted.pt')
