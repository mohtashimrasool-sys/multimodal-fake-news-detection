"""Run the candidate in a disposable extraction of the archived app. Do not deploy."""
from pathlib import Path
import zipfile,json,tempfile,sys,shutil,subprocess,os,hashlib
R=Path('training/gated_fusion')
data=json.loads((R/'training.json').read_text())
backup=Path('releases/archive/Expanded_76_89.zip')
with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(backup) as z:
    z.extractall(tmp)
    model=Path(tmp)/'backend/models/expanded'
    shutil.copyfile(R/'heads.pt',model/'heads.pt')
    (model/'settings.json').write_text(json.dumps({k:data[k] for k in ('temperature','heads_sha256','base_sha256')}))
    env=dict(os.environ,HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2',FND_MODEL='expanded')
    subprocess.run([sys.executable,'-B','backend/smoke_test.py'],cwd=tmp,env=env,check=True)
    check="""import csv,sys,random,zipfile,torch
from pathlib import Path
sys.path.insert(0,'backend')
from predictor import Predictor
import config
root=Path(sys.argv[1])
pred=Predictor()
pred.load()
rows={'image_cache/'+Path(r['image_path']).name:r for r in csv.DictReader((root/'training/data/fd_test.csv').open(encoding='utf8'))}
z=zipfile.ZipFile(root/'training/data/fd_images.zip')
decisions=[r for r in csv.DictReader((root/'training/gated_fusion/predictions.csv').open()) if r['split']!='balanced360']
rng=random.Random(521)
for label in range(6):
    subset=[r for r in decisions if int(r['label'])==label]
    for j,r in enumerate(rng.sample(subset,4)):
        result=pred.predict(rows[r['id']]['text'],z.read(r['id']),explain_result=j==0)
        assert result['predicted_class']==config.FAKEDDIT_TO_APP[int(r['gated_fusion'])]
        assert abs(result['confidence']-float(r['gated_fusion_score']))<.001
print('Verified 24 raw inputs from all six classes with 6 explanations.')"""
    subprocess.run([sys.executable,'-B','-c',check,str(Path.cwd())],cwd=tmp,env=env,check=True)
    assert all(Path(n).read_bytes()==z.read(n) for n in z.namelist())
    print('All archived project files still match the deployed app.')
