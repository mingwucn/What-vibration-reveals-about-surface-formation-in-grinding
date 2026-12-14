import pandas as pd,numpy as np,sys,json,hashlib,pymupdf,re
from pathlib import Path
D=Path(__file__).parent
E=Path(sys.argv[1])/'evidence'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins=json.loads((E/'runs.lock.json').read_text())['runs']
for k,h in pins.items():
 r=E/'runs'/k
 assert sha(r/'manifest.json')==h
 for f,v in json.loads((r/'manifest.json').read_text())['files'].items():assert sha(r/f)==v
print('verified all pins')
r=E/'runs/P2_20261212T222439Z-68e1a25'
x=pd.read_csv(r/'channels.csv').query("label=='X轴振动'").copy()
x['start']=pd.to_datetime(x.time_origin,format='mixed')
x['index']=x.pass_key.str.split('-').str[1].astype(int)
x['seconds']=x['count'].astype(float)/x.sampling_hz
x['step']=x.groupby('block_id').start.diff().dt.total_seconds()
x['rank']=x.groupby('block_id').start.rank()
x['global_rank']=x.start.rank()
x[['block_id','pass_key','index','start','seconds','step','rank','global_rank']].to_csv(D/'clock.csv',index=False)
print(x.groupby('block_id').agg({'start':['min','max'],'step':['min','median','max'],'global_rank':['min','max']}).to_string())
print('reversed',sum(x.step<0))
print(pd.read_excel('data/parameters.xlsx').to_string(index=False)[:1200])
p=next(Path('data').glob('*.pdf'))
print('thesis',sha(p))
with pymupdf.open(p) as pdf:
 for i,page in enumerate(pdf):
  t=''.join(page.get_text().split())
  if any(k in t for k in ['每次磨削','每组','次磨削','粗糙度测量','夹持','夹具','装夹','圆度','光磨','磨削次数','转速传感器','三爪']):
   print(i+1, ' '.join(re.findall('.{0,15}(?:每次磨削|每组|次磨削|粗糙度测量|夹持|夹具|装夹|圆度|光磨|磨削次数|转速传感器|三爪).{0,30}',t))[:180])
