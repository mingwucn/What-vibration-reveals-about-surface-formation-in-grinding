from nested import *
from scipy.stats import spearmanr
import hashlib
# Independent split integrity and OOF replay
o=pd.read_csv(D/'predictions.csv')
drop=pd.read_csv(D/'drop_predictions.csv')
assert len(drop)==1734
for table in [o,drop]:
 assert not table.duplicated(['scope','model','seed','pass_key']).any()
 for (scope,m,seed,b),t in table.groupby(['scope','model','seed','block_id']):
  assert b in scopes[scope] and set(t.pass_key)==set(g.pass_key[B==b])
  np.testing.assert_allclose(t.measured_ra_um,g.set_index('pass_key').loc[t.pass_key].measured_ra_um)
for scope,b in [('full',7),('omit789',13)]:
 tr=np.isin(B,scopes[scope])&(B!=b)
 for m in ['D','H']:
  sub=o[(o.seed==42)&(o.model==m)&(o.scope==scope)&(o.block_id==b)]
  changed=Y.copy();changed[B==b]=1234
  pred=fit(m,tr,int(sub.leaf.iloc[0]),42,changed).predict(X[m][B==b])
  np.testing.assert_allclose(pred,sub.prediction,rtol=0,atol=1e-12)
# Verify actual archived pass order before interpreting index adjustment.
original=pd.read_csv(D/'cohort.csv')
assert original.pass_key.tolist()==[f'{b}-{j:02}' for b in range(1,17) for j in range(1,21) if (b,j)!=(1,1)]
for row in original.itertuples():
 assert hashlib.sha256(Path(f'data/intermediate/{row.pass_key}-0_features.npz').read_bytes()).hexdigest()==row.cache
z=pd.read_csv(D/'harmonic_check.csv')
z=z[(z.source=='band')&(z.model=='twice')&~z.block.isin([7,8,9])]
assert len(z)==13
print(z.status.value_counts().to_dict(),z.adjusted_rho.median(),z.power_rho.median())
res=[]
for b,t in original.groupby('block_id'):
 x=t.vZ_5000.values;y=t.measured_ra_um.values
 res.append([b,spearmanr(x,y).statistic,spearmanr(np.diff(x),np.diff(y)).statistic,spearmanr(x,np.arange(len(t))).statistic,spearmanr(y,np.arange(len(t))).statistic])
r=pd.DataFrame(res,columns='block rho diff_rho band_index ra_index'.split())
r.to_csv(D/'index_sensitivity.csv',index=False)
print(r[~r.block.isin([7,8,9])].median())
print('replay passed')
