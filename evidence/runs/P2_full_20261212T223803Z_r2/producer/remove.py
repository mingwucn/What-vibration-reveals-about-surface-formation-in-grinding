from nested import *
if __name__=='__main__':
 features['dropZ']=[k for k in features['D'] if k!='vZ_5000']
 X['dropZ']=g[features['dropZ']].values
 tasks=[(scope,'dropZ',i,j,l) for scope,blocks in scopes.items() for i,j in itertools.combinations(blocks,2) for l in [5,2]]
 with Pool(12) as pool:
  cv=pd.DataFrame([r for pair in pool.map(inner,tasks) for r in pair],columns='scope model outer inner leaf mae'.split())
  cv.to_csv(D/'drop_inner.csv',index=False)
  scores=cv.groupby(['scope','model','outer','leaf']).mae.mean().unstack()
  tasks=[(*key,5 if row[5]<=row[2] else 2,seed) for key,row in scores.iterrows() for seed in [42,43,44]]
  o=pd.concat([p for p,c in pool.map(outer,tasks)])
 o.to_csv(D/'drop_predictions.csv',index=False)
 keys=['scope','seed','block_id']
 e=pd.read_csv(D/'mae.csv').set_index(keys)[['D']]
 e['drop']=o.assign(error=abs(o.prediction-o.measured_ra_um)).groupby(keys).error.mean()
 assert e['drop'].notna().all()
 e['delta']=e['drop']-e.D
 print(e.groupby(level=[0,1]).mean())
 e.to_csv(D/'drop_mae.csv')
