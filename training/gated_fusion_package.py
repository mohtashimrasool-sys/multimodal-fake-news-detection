"""Build the separate Gated fusion trial from the archived baseline. Do not modify the live app."""
import zipfile,json,tempfile,subprocess,sys,os
from pathlib import Path
R=Path('training/gated_fusion')
meta=json.loads((R/'training.json').read_text())
out=Path('releases/archive/Gated_Fusion_Comparison.zip')
with zipfile.ZipFile('releases/archive/Expanded_76_89.zip') as base,zipfile.ZipFile(out,'w') as dst:
    for name in base.namelist():
        raw=base.read(name)
        if name=='backend/active_model.txt':raw=b'gated_fusion\n'
        if name=='backend/predictor.py':
            raw=raw.replace(b'if variant == "expanded":',b'if variant in ("expanded","gated_fusion"):').replace(b'/ "models" / "expanded"',b'/ "models" / variant').replace(b'original, pilot or expanded',b'original, pilot, expanded or gated_fusion')
        if name in ('frontend/history.js','frontend/script.js'):
            raw=raw.replace(b'variant === "expanded" ?',b'variant === "gated_fusion" ? "Gated fusion trial" : '+(b'entry.' if 'history' in name else b'pred.')+b'variant === "expanded" ?')
        if name in ('Start_Project.bat','backend/README.md'):
            raw=raw.replace(b'8000',b'8001')
        if name=='README.md':
            raw=b'# Gated fusion comparison build\n\nExtract into a new directory. Launch Start_Project.bat and open http://127.0.0.1:8001/app/. The default is gated_fusion. See training/gated_fusion/README.md for results. The following setup notes refer to the earlier model.\n\n'+raw.replace(b'8000',b'8001')
        dst.writestr(name,raw)
    dst.write(R/'heads.pt','backend/models/gated_fusion/heads.pt')
    dst.writestr('backend/models/gated_fusion/settings.json',json.dumps({k:meta[k] for k in ('temperature','base_sha256','heads_sha256')}))
    for f in [*Path('training').glob('gated_fusion*.py'),*R.iterdir()]:
        if f.is_file():dst.write(f)
with tempfile.TemporaryDirectory() as d, zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    z.extractall(d)
    for js in ('script.js','history.js'):
        subprocess.run(['node','--check','frontend/'+js],cwd=d,check=True)
    env=dict(os.environ,HF_HUB_OFFLINE='1')
    env.pop('FND_MODEL',None)
    subprocess.run([sys.executable,'-B','backend/smoke_test.py'],cwd=d,env=env,check=True)
print('Verified',out)
