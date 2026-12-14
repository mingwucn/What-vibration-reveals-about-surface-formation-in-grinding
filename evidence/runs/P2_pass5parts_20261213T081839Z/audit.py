from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(__file__).parent
P=Path(sys.argv[1])/'evidence/runs/P2_mssp_20261213T010500Z'
q=pd.read_csv(D/'trajectory_components.csv')
for name,band in [('forest','5000-10000'),('lowforest','1000-3000')]:
 h=pd.read_csv(P/(name+'_held.csv'))
 for k,g in h.groupby(['split','block','model']):
  e=(g.observed-g.ensemble).to_numpy()
  X=np.c_[np.ones(15),np.arange(6,21)]
  rem=e-X@np.linalg.lstsq(X,e,rcond=None)[0]
  r=q[(q.split==k[0])&(q.block==k[1])&(q.design==k[2])&(q.band_hz==band)].iloc[0]
  np.testing.assert_allclose([r.remainder_nm2,r.slope_nm2],[np.mean(rem**2),np.var(e-rem)],atol=1e-9)
t=pd.read_csv(D/'pass5_by_block.csv')
assert len(t)==396 and len(q)==260 and pd.read_csv(D/'missing.csv').empty
for split,pair in [('block',[8.378,6.359]),('forward',[7.958,7.462])]:
 g=t[(t.split==split)&(t.clock=='earlyClock')].groupby('design').mae_nm.mean()
 np.testing.assert_array_equal(g.loc[['base','nested']].round(3),pair)
print('Independent least squares replay for 260 forest vectors and pass-5 checks passed')
