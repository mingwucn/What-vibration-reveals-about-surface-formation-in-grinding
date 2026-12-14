from pathlib import Path
import numpy as np,pandas as pd,sys,pymupdf,openpyxl,itertools
D=Path(__file__).parent
M=Path(sys.argv[1])
p=pd.read_csv(M/'passes.csv')
a=np.load(M/'envelopes.npy')
r=[]
for start in [0,50]:
 u=a[:,:,start:start+750].reshape(320,3,5,2,75)
 pred=(u.sum(axis=2,keepdims=True)-u)/4
 simple=pred.mean(3,keepdims=True)
 norm=(u*u).mean((2,3,4))
 def err(x):return (((u-x)**2).mean((2,3,4))/norm).mean(1)
 for key,block,rpm,s,t in zip(p.pass_key,p.block_id,p.rpm,err(simple),err(pred)):
  r.append([key,block,rpm,start,s,t,1-t/s])
g=pd.DataFrame(r,columns='pass_key block rpm start short_error long_error gain'.split())
g.to_csv(D/'cycles.csv',index=False)
v=g.groupby(['block','rpm','start']).gain.median().unstack()
v.to_csv(D/'cycle_blocks.csv')
print(v.loc[v.index.get_level_values(1).isin([40,80])])
s=pd.read_csv(D/'votes.csv')
s=s[(s.axis=='XYZ')&s.method.isin(['ring2','wheel2'])].pivot(index='pass_key',columns='method',values='estimate')
s=s.join(p.set_index('pass_key')[['block_id','wheel','rpm']])
b=p.groupby('block_id')[['wheel','rpm']].first()
rows=[]
for perm in itertools.permutations([7,8,9]):
 z=s[s.block_id.isin([7,8,9])].copy()
 assigned=z.block_id.map(dict(zip([7,8,9],perm)))
 ring=z.ring2==assigned.map(b.rpm);wheel=z.wheel2==assigned.map(b.wheel)
 rows.append([*perm,ring.sum(),wheel.sum(),(ring&wheel).sum()])
summary=pd.DataFrame(rows,columns='b7 b8 b9 ring wheel joint'.split())
summary.to_csv(D/'agreement.csv',index=False);print(summary)
pdf=pymupdf.open(next(Path('data').glob('*.pdf')))
def nums(i):return [q.strip() for q in pdf[i].get_text().splitlines() if q.strip().replace('.','',1).isdigit()]
table=nums(65)
t=pd.read_csv(D/'disputed.csv')
y=pd.read_csv('data/surface roughness.csv').iloc[:,0].values
np.testing.assert_allclose(y[1:],p.measured_ra_um.values[1:],atol=1e-7)
for z in t.itertuples():
 i=table.index(str(z.row))
 np.testing.assert_allclose(list(map(float,table[i:i+5])),[z.row,z.printed_wheel,z.printed_rpm,z.printed_depth,z.printed_ra],atol=1e-7)
 assert abs(y[z.row-1]-z.printed_ra)<1e-7
w=openpyxl.load_workbook('data/parameters.xlsx').active
table=nums(63)+nums(64)
for row in list(w.values)[1:]:
 seq=[str(c).split()[0] for c in row]
 assert any(table[j:j+4]==seq for j in range(len(table))),seq
 np.testing.assert_allclose(np.array(seq[1:],float),p.groupby('block_id')[['wheel','rpm','depth']].first().loc[row[0]].values)
print('All 16 design rows and five disputed numeric examples verified. Raw labels 2-320 preserved.')
