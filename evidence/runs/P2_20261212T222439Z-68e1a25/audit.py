from pathlib import Path
import numpy as np,pandas as pd,sys,subprocess,io,json,hashlib,platform
from importlib.metadata import version
r=Path(sys.argv[1]);e=Path('Manuscript_P1/evidence')
s=pd.read_csv(r/'sources.csv')
assert s.status.eq('verified').all()
print(s[['source_id','dirty']])
c=pd.read_csv(r/'coverage.csv');h=pd.read_csv(r/'channels.csv')
print(c[['observed_count','ae','spec','physics','nchannels']].sum(),h.groupby('label')['count'].agg(['size','min','max']))
print(pd.read_csv(r/'alignment.csv').groupby(['channel_pair','matching_headers']).size())
assert len(c)==320 and c.pass_key.is_unique
t=pd.read_csv(e/'source/final_evaluation_targets.csv')
t.index=[f'C{i:02}_S{j:02}' for i,j in zip(t.condition_id,t.sample_id)]
d=json.loads((e/'full_prediction_audit_report.json').read_text())
ref={x['experiment_id']:x for x in d['experiments']}
out=[]
for k in ['rf_logo15_fixed_dbz','nested_logo15_db','nested_logo15_dbz','nested_logo15_logmel','rf_logo15_freq_ablation','rf_logo15_modality_ablation']:
 path=f'reports/evidence/predictions/{k}_predictions.csv'
 obj=d['source_commit']+':'+path
 data=subprocess.check_output(['git','show',obj])
 for name,g in pd.read_csv(io.BytesIO(data)).groupby('experiment_id'):
  assert g.sample_id.is_unique and set(g.sample_id)==set(t.index)
  q=t.loc[g.sample_id]
  assert np.allclose(q.measured_ra_um,g.y_true,atol=1e-7,rtol=0) and np.array_equal(q.condition_id,g.test_condition)
  assert np.allclose(abs(g.y_true-g.y_pred),g.absolute_error)
  means=g.groupby('test_condition').absolute_error.mean()
  if name in ref:assert np.isclose(means.mean(),ref[name]['condition_mean_mae'])
  if k=='rf_logo15_fixed_dbz':
   assert np.allclose(means,pd.read_csv(e/'source/rf_logo15_fixed_dbz_fold_metrics.csv').fold_mae)
   assert np.allclose(means,pd.read_csv(e/'source/rf_logo15_oof_shap_per_fold.csv').fold_mae)
  out.append(dict(path=path,commit=d['source_commit'],sha256=hashlib.sha256(data).hexdigest(),experiment=name,passes=len(g),blocks=len(means),mae_um=means.mean(),audit_match=name in ref))
print(pd.DataFrame(out)[['experiment','passes','mae_um']].to_string(index=False))
pd.DataFrame(out).to_csv(r/'prediction_check.csv',index=False)
print(platform.platform(),sys.executable,sys.version,{k:version(k) for k in ['numpy','scipy','pandas','nptdms','scikit-learn','matplotlib']})
