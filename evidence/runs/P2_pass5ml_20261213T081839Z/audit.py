from pathlib import Path
import pandas as pd,numpy as np
D=Path(__file__).parent
read=lambda name:pd.read_csv(D/(name+'.csv'))
p=read('predictions');s=read('selection')
k=['scope','split','fold','clock']
assert len(p)==81000 and len(s)==648
a=s.drop_duplicates(k)
assert len(a)==108
for r in a.itertuples():
 tr=set(map(int,r.training_blocks.split()));te=set(map(int,r.test_blocks.split()))
 assert not tr&te and (r.scope!='core' or not (tr|te)&{7,8,9})
b=p.merge(a[k+['chosen_hz']],on=k,validate='m:1')
assert (b.query("design in ['nested','stylusPlus']").band_hz==b.query("design in ['nested','stylusPlus']").chosen_hz).all()
assert (p.position.between(6,20)).all()
key=k+['block','design','pass_key','measured_nm']
w=p.query("learner=='forest'").pivot(index=key,columns='seed',values='predicted_nm')
np.testing.assert_allclose(w[['42','43','44']].mean(axis=1),w.ensemble,atol=1e-10)
assert len(w)==13500 and (p.groupby(key).size()==6).all()
idx=k+['block','learner','seed','design']
p['err']=p.measured_nm-p.predicted_nm
g=p.groupby(idx).err
z=read('by_block').set_index(idx).sort_index()
assert len(z)==5400 and g.size().eq(15).all()
for actual,target in [(g.mean()**2,z.mean_nm2),(g.var(ddof=0),z.within_nm2),(p.err.abs().groupby([p[u] for u in idx]).mean(),z.mae_nm)]:
 np.testing.assert_allclose(actual,target,atol=1e-9)
for key,t in z.reset_index().groupby(['scope','split','clock','learner','seed']):
 assert t.pivot(index='block',columns='design',values='mae_nm').notna().all().all()
print('Verified all 81000 rows, ensemble, identical coverage, block errors and selections')
