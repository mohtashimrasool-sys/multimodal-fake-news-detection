"""Optional download of the public data ranges used for Gated fusion. No app files modified."""
from pathlib import Path
import subprocess,zipfile
D=Path("training/data/gated_fusion")
D.mkdir(exist_ok=True,parents=True)
def fetch(dataset,name,span=None):
    target=D/name
    if target.exists():return
    tmp=target.with_suffix('.partial')
    args=['curl','--fail','--location','--silent','--show-error','--retry','2']
    if span:
        lo,hi=span.split('-')
        length=int(hi)-int(lo)+1 if lo else int(hi)
        args+=['--range',span,'--max-filesize',str(length)]
    else:args+=['--max-filesize','80000000']
    subprocess.run(args+['-o',str(tmp),'https://www.kaggle.com/api/v1/datasets/download/'+dataset],check=True)
    if span:
        assert tmp.stat().st_size==length
    else:
        assert zipfile.is_zipfile(tmp)
    tmp.replace(target)

if __name__=='__main__':
    fetch('vanshikavmittal/fakeddit-dataset','labels.zip')
    for dataset,tail,prefix,spans in [
        ('ayushimitra15/fakeddit-multimodal2','ay.bin','',[
         '-14000000','0-434999999','700000000-727999999','1910000000-1937999999',
         '3200000000-3227999999','4510000000-4537999999','5760000000-5787999999']),
        ('doraemon0027/fakeddit','dora.bin','audit_',[
         '-105000000','80000000-121999999','275000000-316999999','525000000-566999999',
         '1730000000-1751999999','3500000000-3521999999','5070000000-5091999999'])]:
        for span in spans:fetch(dataset,tail if span.startswith('-') else prefix+span+'.bin',span)
