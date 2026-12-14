import sys,json,hashlib,subprocess
from pathlib import Path as F
import pandas as pd
from nptdms import TdmsFile
out=F(sys.argv[1])
def save(name,rows):
 pd.DataFrame(rows).fillna('unknown').to_csv(out/(name+'.csv'),index=False)
def git(*a):
 return subprocess.check_output(['git',*a])
def sha(b):return hashlib.sha256(b).hexdigest()
p=F('Manuscript_P1');e=p/'evidence'
rev=git('-C',str(p),'rev-parse','HEAD').decode().strip()
assert rev=='9baa2a97af24938fb5c29b81197ac77ba6cbaab1'
if sys.argv[2]=='sources':
 rows=[]
 regs=[json.loads((e/(k+'_registry.json')).read_text())[k+'s'] for k in ['figure','table']]
 for f in ['figure_registry','table_registry','source_manifest','target_snapshot_manifest','full_prediction_audit_report']:
  b=(e/(f+'.json')).read_bytes()
  assert b==git('-C',str(p),'show',rev+':evidence/'+f+'.json')
  rows.append(dict(source_id=f,path='evidence/'+f+'.json',repository='P1',commit=rev,dirty=False,bytes=len(b),observed_sha256=sha(b),hash_scope='full',status='verified',role='metadata'))
 for m in ['source_manifest','target_snapshot_manifest']:
  d=json.loads((e/(m+'.json')).read_text())
  for r in d['files']:
   path=r['local_path'];b=(p/path).read_bytes();u=r['source_path'];obj=d['source_commit']+':'+u
   raw=git('show',obj);blob=git('rev-parse',obj).decode().strip()
   ok=sha(b)==r['sha256'] and len(b)==r.get('bytes',len(b)) and b==git('-C',str(p),'show',rev+':'+path) and blob==r.get('source_git_blob_sha',r.get('source_git_blob')) and (b==raw or r.get('copy_kind')=='excerpt')
   rows.append(dict(source_id=m+'/'+F(path).stem,repository='P1',commit=rev,path=path,upstream=u,upstream_revision=d['source_commit'],git_blob=blob,dirty=not F(u).exists() or F(u).read_bytes()!=raw,bytes=len(b),expected_sha256=r['sha256'],observed_sha256=sha(b),hash_scope='full local',label=' '.join(x['label'] for group in regs for x in group if F(path).name in str(x)),protocol='PRIMARY15',role=r.get('copy_kind','source'),status='verified' if ok else 'conflict'))
 save('sources',rows)
 print(pd.DataFrame(rows)[['source_id','status']])
else:
 ch=[];rot=[];al=[];cov=[]
 settings=pd.read_excel('data/parameters.xlsx')
 y=pd.read_csv(e/'source/final_evaluation_targets.csv')
 raw=pd.read_csv('data/surface roughness.csv').iloc[:,0]
 assert len(y)==319 and len(raw)==320 and not y.duplicated(['condition_id','sample_id']).any()
 for i in range(320):
  b,j=divmod(i,20);key=f'{b+1}-{j+1:02}';v=F('data/Vibration')/key/'Test_Data.tdms';a=F('data/AE')/(key+'-0.txt')
  row=y[y.source_index==i]
  assert (i==0 and row.empty) or (len(row)==1 and int(row.condition_id.iloc[0])==b+1 and int(row.sample_id.iloc[0])==j+1 and abs(row.measured_ra_um.iloc[0]-raw.iloc[i])<1e-6)
  info=dict(pass_key=key,block_id=b+1)
  try:
   t=TdmsFile.read_metadata(v);cs=[c for g in t.groups() for c in g.channels()]
  except Exception as err:
   print(key,err);cs=[]
  ticks=set()
  for c in cs:
   meta=c.properties;tick=tuple(str(meta.get(k)) for k in ['wf_start_time','wf_start_offset','wf_increment'])
   ticks.add((*tick,len(c)))
   ch.append(dict(**info,source_id=str(v),label=c.name,count=len(c),dtype=str(c.dtype),sampling_hz=1/float(tick[2]),time_origin=tick[0],offset=tick[1],units=meta.get('unit_string','unknown'),clock='TDMS header',bytes=v.stat().st_size))
  if a.exists():
   with a.open('rb') as f:pair=f.readline().split()
   for k in range(min(2,len(pair))):
    ch.append(dict(**info,source_id=str(a),label=['narrow AE','broad AE'][k],sampling_hz=4000000,clock='thesis only',bytes=a.stat().st_size))
  for pair,ev in [('TDMS channels',len(ticks)==1 and bool(cs)),('AE vs TDMS',False)]:
   al.append(dict(**info,channel_pair=pair,matching_headers=ev,offset='header only' if ev else 'unknown',drift='unknown',uncertainty='unknown',synchronized_use='relative diagnostic only' if ev else 'no',reason='no independent clock check'))
  speeds=[float(str(x).split()[0]) for x in settings.iloc[b,1:4]]
  confidence='disputed' if b+1 in [7,8,9] else 'nominal'
  for shaft,speed,unit in zip(['wheel','workpiece'],speeds,['m/s','rpm']):
   rot.append(dict(**info,shaft=shaft,nominal_speed=speed,units=unit,setting_confidence=confidence,eligibility='nominal only',blocker='no identified shaft index',diameter_source='P1 Methods',reference='unknown',pulses_per_turn='unknown',phase_origin='unknown',timing_uncertainty='unknown'))
  cov.append(dict(**info,source_id='P1 targets',source_index=i,pass_key_basis='archived row order',expected_count=int(i>0),observed_count=len(row),units='um',shape='scalar',dtype='float64',exclusion='missing P1 intermediates' if i==0 else 'none',alignment='pass only',setting_confidence=confidence,wheel=speeds[0],rpm=speeds[1],depth=speeds[2],nchannels=len(cs),ae=a.exists(),spec=F(f'data/intermediate/{key}-0_spec.npz').exists(),physics=F(f'data/intermediate/{key}-0_physics.npz').exists()))
  if i%20==19:print(i+1,flush=True)
 for r in ch:r.update(calibration='unknown',trigger='unknown',gaps='unknown',cutting_interval='unknown')
 for name,rows in [('coverage',cov),('channels',ch),('rotation',rot),('alignment',al)]:save(name,rows)
