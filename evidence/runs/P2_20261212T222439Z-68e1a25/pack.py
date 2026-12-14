from pathlib import Path
import sys,hashlib,subprocess,json,shutil,datetime,tarfile,platform
from importlib.metadata import version
R,A=map(Path,sys.argv[1:])
X=Path(__file__).parent
P=Path('paper/Paper_Grinding_XAI')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,obj):p.write_text(json.dumps(obj,indent=2))
def seal(p):
 (p/'SHA256SUMS').write_text(''.join(f'{sha(f)}  {f.name}\n' for f in sorted(p.iterdir()) if f.name!='SHA256SUMS' and f.is_file()))
 subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=p,check=True)
def git(p):return subprocess.check_output(['git','-C',p,'rev-parse','HEAD'],text=True).strip()
meta=dict(id=A.name,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),server=git('.'),P1=git('Manuscript_P1'),P2=git(P),environment={n:version(n) for n in ['numpy','scipy','pandas','matplotlib','nptdms','scikit-learn','openpyxl']},python=platform.python_version(),checks='17 P1 hashes, 12 archived prediction series, 320 distinct TDMS digests, 1280 arrays, paired keys and MAEs, training medians',limitations='See gaps.md and rotation_gaps.md',disposition='candidate only',sources={str(f):sha(f) for f in [Path('data/parameters.xlsx'),Path('data/surface roughness.csv'),Path('Manuscript_P1/main/Methods.tex'),*P.glob('evidence/*.json'),*P.glob('research/plans/01*.md')]})
dump(R/'receipt.json',meta)
with (R/'reuse.csv').open('w') as f:
 print('requirement_id,source_id,model,split,reduction,uncertainty,prior_exposure,permitted_use,missing_fields,next_check',file=f)
 for i,(src,status,gap) in enumerate([
 ('coverage','reuse','setting assignments'),('mae','context only','independent blocks'),('coverage','reuse','pass timestamps'),('checks','context only','independent association'),('none','unavailable in snapshot','transfer function'),('none','unavailable in snapshot','validation partition'),('prediction_check','context only','P1 training IDs'),('checks','context only','stable median gain'),('inputs','reuse','signed SHAP'),('source_manifest/rf_logo15_oof_shap_band_mass','context only','pass contributions'),('rotation','unverified','wheel encoder'),('rotation','unverified','ring encoder'),('alignment','unverified','shared trigger'),('rotation','unverified','validated phase')],1):
  print(f'REQ-{i:03},{src},RF where applicable,held block where applicable,see README.md,descriptive only,blocks 7-8 and high frequencies,{status},{gap},verify {gap}',file=f)
seal(R)
D=A/('P2_'+A.name)
D.mkdir()
for src,patterns in [(R,['*.csv','*.md','receipt.json']),(A,['*.csv','*.npz','*.md']),(X,['*.py'])]:
 for pat in patterns:
  for f in src.glob(pat):shutil.copyfile(f,D/f.name)
subprocess.run([sys.executable,'render.py','.'],cwd=D,check=True)
files={f.name:dict(bytes=f.stat().st_size,sha256=sha(f),role={'.py':'producer or renderer','.npz':'derived turn arrays','.pdf':'candidate plot','.csv':'inventory or derived data'}.get(f.suffix,'documentation and provenance')) for f in D.iterdir()}
dump(D/'TRANSFER_RECEIPT.json',dict(**meta,protocol='P2 nominal phase diagnostic and fixed RF pilot v1. P1 PRIMARY15 context only',lineage='sources.csv and prediction_check.csv for inherited evidence. folds.py produces signals and arrays. models.py produces paired fits. check.py validates. render.py rendered three PDFs successfully.',proposed_labels=['fig:p2-fold-controls','fig:p2-nominal-example','fig:p2-block-errors'],existing_labels_changed=[],files=files))
seal(D)
z=Path(str(D)+'.tar.gz')
with tarfile.open(z,'x:gz') as t:t.add(D,arcname=D.name)
with tarfile.open(z) as t:
 for m in t:
  if m.isdir():continue
  assert m.isfile() and hashlib.sha256(t.extractfile(m).read()).hexdigest()==sha(A/m.name)
print(z,sha(z))
