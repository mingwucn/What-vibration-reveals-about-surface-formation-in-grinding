from pathlib import Path
import sys,hashlib,tarfile,shutil,json,subprocess,datetime,platform,tempfile
from importlib.metadata import version
import pymupdf
D,A=map(Path,sys.argv[1:])
X=Path(__file__).parent
P=Path('paper/Paper_Grinding_XAI')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def info(p):return dict(bytes=p.stat().st_size,sha256=sha(p))
def git(path,*args):return subprocess.check_output(['git','-C',path,*args],text=True).strip()
def files(p):return sorted(k for k in p.rglob('*') if k.is_file())
def run(p,*args):subprocess.run(args,cwd=p,check=True)
root=D/('P2_full_'+D.name+'_r2')
root.mkdir()
(root/'producer').mkdir()
for pat in ['*.md','*.csv','*.npy','*.json']:
 for p in D.glob(pat):shutil.copyfile(p,root/p.name)
for f in 'cohort nested interpret forward observe simulate validate band second remove recheck transfer'.split():
 shutil.copyfile(X/(f+'.py'),root/'producer'/(f+'.py'))
shutil.copyfile('scripts/extract_time_domain_features_mp.py',root/'producer/ae_reference.py')
shutil.copyfile(X/'figures.py',root/'figures.py')
run(root,sys.executable,'figures.py','.')
source=A/('P2_'+A.name)
shutil.copyfile(source/'sources.csv',root/'p1_sources.csv')
import csv
for row in csv.DictReader((source/'sources.csv').open()):
 assert sha(Path('Manuscript_P1')/row['path'])==row['observed_sha256']
checks={}
for p in D.glob('*.exit'):
 assert p.read_text().strip()=='0'
 checks[p.stem]=[v.strip() for v in p.with_suffix('.log').read_text().splitlines() if 'Maximum resident' in v or 'Elapsed (wall' in v or 'Exit status' in v]
manifest=dict(id=D.name,closed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),server=git('.','rev-parse','HEAD'),producer='Uncommitted sources in producer/ and figures.py identified by actual hashes',snapshots={str(p):dict(commit=git(p,'rev-parse','HEAD'),changes=git(p,'status','--short')) for p in [P,Path('Manuscript_P1')]},environment=dict(python=platform.python_version(),system=platform.platform(),packages={p:version(p) for p in ['numpy','pandas','scipy','scikit-learn','nptdms','matplotlib','pymupdf']}),protocol='P2 nested grouped RF, descriptive path attribution, conditional envelope dynamics. See design.md, extension.md and mechanism_spec.json.',lineage='P1 dependencies detailed in p1_sources.csv. Pilot inputs and original raw TDMS identities verified. cohort.csv cache and sha256 identify AE feature NPZ and TDMS by pass. No manuscript dependencies for rendering.',dependencies={str(p):info(p) for p in [A/'inputs.csv',A/'signals.csv',source/'SHA256SUMS',Path('Manuscript_P1/main/Methods.tex'),*P.glob('evidence/*.json'),*P.glob('research/plans/0*.md')]},limitations='Exposed campaign, nominal speed, row-order alignment, disputed settings, AE cache provenance, unknown calibration. See README.md.',checks=checks,tests='OOF reconstruction <1e-10, target mutation replay at 1e-12, all cache hashes, simulation convergence and synthetic controls, PDF rendering passed.',proposals={'fig:p2-prediction':'prediction.pdf','fig:p2-association':'association.pdf','fig:p2-rival-validation':'validation.pdf'},existing_labels_changed=[],status='candidate only')
manifest['files']={str(p.relative_to(root)):dict(**info(p),role={'.csv':'derived data or source inventory','.py':'producer or renderer','.npy':'derived envelope','.pdf':'candidate plot','.md':'protocol and interpretation','.json':'specification or folds'}[p.suffix]) for p in files(root)}
(root/'TRANSFER_RECEIPT.json').write_text(json.dumps(manifest,indent=2))
(root/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(root)}\n' for p in files(root)))
run(root,'sha256sum','-c','--quiet','SHA256SUMS')
archive=D/(root.name+'.tar.gz')
with tarfile.open(archive,'x:gz') as t:
 for p in files(root):t.add(p,arcname=p.relative_to(D))
with tempfile.TemporaryDirectory() as tmp:
 with tarfile.open(archive) as t:
  assert all(m.isfile() and '..' not in Path(m.name).parts and not Path(m.name).is_absolute() for m in t)
  t.extractall(tmp)
 q=Path(tmp)/root.name
 run(q,'sha256sum','-c','--quiet','SHA256SUMS')
 run(q,sys.executable,'figures.py',tmp)
 for name in manifest['proposals'].values():
  with pymupdf.open(q/name) as a,pymupdf.open(Path(tmp)/name) as b:
   assert len(a)==len(b)==1 and a[0].get_pixmap().samples==b[0].get_pixmap().samples
   print(name,'matched')
   a[0].get_pixmap().save(D/('r2_'+name+'.png'))
print(archive,sha(archive))
