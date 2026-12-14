from pathlib import Path
import pandas as pd,numpy as np,sys,json,hashlib
D=Path(__file__).parent
E=Path(sys.argv[1])/'evidence'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins=json.loads((E/'runs.lock.json').read_text())['runs']
for k,h in pins.items():
 r=E/'runs'/k
 assert sha(r/'manifest.json')==h
 for f,v in json.loads((r/'manifest.json').read_text())['files'].items():assert sha(r/f)==v
print('verified',len(pins),'pinned runs')
H=E/'runs/P2_history_20261212T233438Z'
M=E/'runs/P2_mechanics_20261212T230418Z'
g=pd.read_csv(H/'sequence.csv').merge(pd.read_csv(M/'passes.csv')[['pass_key','block_id','wheel','rpm','depth']],validate='1:1')
c=pd.read_csv(H/'clock.csv')
assert len(g)==320 and (c.pass_key==g.pass_key).all() and (c['rank']==g['index']).all()
assert g.step.min()>12 and g.measured_ra_um.isna().sum()==1
g[['pass_key','block_id','index','step','wheel','rpm','depth','measured_ra_um']].to_csv(D/'inputs.csv',index=False)
print('minimum interval',g.step.min(),'s')
