"""Package the current release and verify it before replacing the release archive."""
from pathlib import Path
import zipfile, tempfile, subprocess, sys, os
root=Path.cwd()
out=Path('releases/FakeNewsDetection_Complete.staging.zip')
target=Path('releases/FakeNewsDetection_Complete.zip')
files=[Path(n) for n in ('.gitignore','README.md','Start_Project.bat','training/Retrain_FND.ipynb','training/newsclip_predictions.csv')]
for folder,patterns in {
    'backend':['publisher_urls.gz','*.py','*.txt','README.md'],
    'backend/models/final_fyp_model':['*.json','gated_best.pt','tokenizer/*.json'],
    'backend/models/expanded':['heads.pt','settings.json'],
    'backend/models/clip_ensemble':['*.pt','settings.json','clip/*.json','clip/*.txt','clip/pytorch_model.bin'],
    'training/clip_ensemble':['*.json','*.csv','*.md','cross.pt'],
    'training/gated_fusion':['*.json','*.csv','*.md','heads.pt'],
    'docs':['*.csv'],
    'docs/screenshots':['*.png'],
    'docs/guides':['*.pdf'],
    'training/external_news':['*.py','*.md','*.csv','*.json'],
    'frontend':['*.js','*.html','*.css','*.svg'],
    'training':['*.py'],
    'training/expanded_run':['*.json','*.csv','*.md','heads.pt'],
    'experiment':['*.json','*.csv','*.md','candidate_heads.pt']
}.items():
    for pattern in patterns:
        files.extend(Path(folder).glob(pattern))
with zipfile.ZipFile(out,'w') as z:
    for path in sorted(set(files)):
        z.write(path)
with tempfile.TemporaryDirectory() as tmp,zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    z.extractall(tmp)
    env=dict(os.environ, HF_HUB_OFFLINE='1', OMP_NUM_THREADS='2')
    env.pop('FND_MODEL',None)
    env.update(FND_CALIBRATED_NEWS='1', FND_NEWS_REVISION='1', FND_REQUIRE_CALIBRATION='1')
    subprocess.run([sys.executable,'-B','backend/test_calibrated_news.py'],cwd=tmp,env=env,check=True)
    for f in ('script.js','history.js','auth.js','analytics.js'):
        subprocess.run(['node','--check','frontend/'+f],cwd=tmp,check=True)
    subprocess.run([sys.executable,'-B','backend/test_factcheck.py'],cwd=tmp,env=env,check=True)
    subprocess.run([sys.executable,'-B','backend/test_label_order.py'],cwd=tmp,env=env,check=True)
    subprocess.run([sys.executable,'-B','backend/test_headline.py'],cwd=tmp,env=env,check=True)
    subprocess.run([sys.executable,'-B','backend/smoke_test.py'],cwd=tmp,env=env,check=True)
    # Check raw image and caption inference parity against feature-cache decisions.
    check="""import sys,csv,zipfile,random,torch
from pathlib import Path
sys.path.insert(0,'backend')
from predictor import Predictor
import config
p=Predictor()
p.load()
assert p.variant=='clip_ensemble'
d=Path(sys.argv[1])/'training/data'
rows={'image_cache/'+Path(r['image_path']).name:r for r in csv.DictReader(open(d/'fd_test.csv',encoding='utf8'))}
z=zipfile.ZipFile(d/'fd_images.zip')
decisions=[r for r in csv.DictReader(open('training/clip_ensemble/predictions.csv')) if r['split']=='combined900']
for i,r in enumerate(random.Random(42).sample(decisions,16)):
    result=p.predict(rows[r['id']]['text'],z.read(r['id']),explain_result=i<2)
    assert result['predicted_class']==config.FAKEDDIT_TO_APP[int(r['clip_ensemble'])]
    assert abs(result['confidence']-float(r['clip_ensemble_confidence']))<.001
print('Verified raw inference for 16 held-out examples')"""
    subprocess.run([sys.executable,'-B','-c',check,str(root)],cwd=tmp,env=env,check=True)
out.replace(target)
print('Verified',target)
