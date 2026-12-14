from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(__file__).parent
x=pd.read_csv(D/'spectra.csv')
old=pd.read_csv(Path(sys.argv[1])/'real.csv').set_index('pass_key')
for i,k in enumerate(['lo','hi']):
 b=x[(x.window=='center')&(x.band==k)].set_index('pass_key')
 for pair in ['XY','XZ','YZ']:
  np.testing.assert_allclose(b.loc[old.index,pair],old['c'+str(i)+pair],atol=1e-10)
x['raw']=x[['XY','XZ','YZ']].mean(axis=1)
x['partial']=x[['partialXY','partialXZ','partialYZ']].mean(axis=1)
x['window2']=x.window.replace({'left':'edge','right':'edge'})
cols=['raw','partial','concentration','closure','residual','power','XY','XZ','YZ']
q=x.groupby(['pass_key','block','window2','band'])[cols].mean().reset_index()
b=q.groupby(['block','window2','band'])[cols].median()
b.to_csv(D/'band_blocks.csv')
rows=[]
for scope,w in [('core',b[~b.index.get_level_values(0).isin([7,8,9])]),('all',b)]:
 print(scope,w.groupby(level=[1,2]).median().iloc[:,:6].round(4))
 for win in ['center','short','edge']:
  v=w.xs(win,level=1)
  for hi,lo in [('hi','lo'),('six','five')]:
   for col in cols:
    y=v.xs(hi,level=1)[col]-v.xs(lo,level=1)[col]
    dels=[y.drop(k).mean() for k in y.index]
    rows.append([scope,win,hi,col,y.mean(),y.min(),y.max(),(y>0).sum(),len(y),min(dels),max(dels)])
r=pd.DataFrame(rows,columns='scope window upper feature mean minimum maximum positive n min_delete max_delete'.split())
r.to_csv(D/'contrasts.csv',index=False)
print(r.query('scope=="core" and feature in ["raw","partial"]').round(4).to_string(index=False))
z=q.pivot(index=['pass_key','block'],columns=['window2','band'],values='raw')
out=pd.DataFrame(index=z.index)
for win in ['center','edge','short']:
 for i,(l,h) in enumerate([('lo','hi'),('five','six')]):out[f'{win}{i}']=z[win,h]-z[win,l]
out.to_csv(D/'features.csv')
print('missing',out[out.edge0.isna()].index.tolist())
