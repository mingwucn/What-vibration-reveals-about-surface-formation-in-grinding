"""Reproduce the portable display CSVs. No model fits or raw waveform access."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
src=Path(__file__).resolve().parents[2]
out=Path(sys.argv[1])
out.mkdir(exist_ok=True,parents=True)
pins=json.loads(Path(__file__).with_name('pins.json').read_text())
def get(group,name):
    key,=[k for k in pins if '/P2_'+group+'_' in k and k.endswith('/'+name)]
    f=src/key
    assert hashlib.sha256(f.read_bytes()).hexdigest()==pins[key]['sha256']
    return f
def read(group,name):
    return pd.read_csv(get(group,name+'.csv'),float_precision='round_trip')
def write(df,name):
    assert len(df)>0
    df.to_csv(out/(name+'.csv'),index=False,lineterminator='\n')
    print(name,df.shape)
p=read('mechanics','passes')
rows=[]
with np.load(get('mechanics','turns.npz')) as z:
    assert len(z.files)==len(p)==320 and set(z.files)==set(p.pass_key)
    for r in p.itertuples():
        a=z[r.pass_key]
        assert a.shape==(3,r.turns,32) and a.min()>0
        np.testing.assert_allclose(r.turns,int(8*r.rpm/60))
        if r.pass_key not in ('3-01','4-01'):continue
        rel=20*np.log10(a/np.median(a,axis=(1,2),keepdims=True))
        for axis,t,i in np.ndindex(a.shape):
            rows.append((r.pass_key,r.block_id,r.wheel,r.rpm,r.depth,'XYZ'[axis],t+1,i,i*11.25,(i+1)*11.25,a[axis,t,i],rel[axis,t,i]))
write(pd.DataFrame(rows,columns='pass_key block wheel_m_s workpiece_rpm depth_um axis turn bin start_deg end_deg rms_recorded relative_db'.split()),'polar')
b=read('mechanics','block_medians')
cols=['block_id','wheel','rpm','depth','turns']+[a+s for s in ('corr','shift','detune') for a in 'XYZ']
eligible=b[(b.turns>=6)&~b.block_id.isin([7,8,9])]
assert len(eligible)==6
write(eligible[cols],'angular_controls')
write(read('mechanics','settings'),'settings')
o=read('mssp','outer').query("scope=='core' and split=='block' and clock=='time' and model in ['base','nested']")
assert len(o)==26 and (o.query("model=='nested'").band=='1000-3000').sum()==12
write(o,'block_errors')
d=read('mssp','decomposition').query("split=='block' and model in ['base','high','nested','stylus','stylusPlus']")
for m,g in o.groupby('model'):
    np.testing.assert_allclose(g[['mae','bias2','within']].mean(),d[d.model==m][['mae','bias2','within']].iloc[0])
write(d,'error_components')
n=read('mssp','nested_scores')
write(n[((n.clock=='time')&((n.scope=='core')|(n.split=='block')))|((n.scope=='core')&(n.clock=='index')&(n.split=='block'))],'validation')
write(read('mssp','scores').query("scope=='core' and split=='block' and clock=='time' and model in ['base','level','balance','k5'] and band in ['1000-3000','5000-10000']"),'direction')
write(read('mssp','specificity_scores').query("scope=='core' and features=='joint' and match in ['rpm','depth','wheel']"),'matching')
write(read('mssp','residual_test').query("scope=='core' and split=='block'"),'residuals')
s=read('bridge','scores').query("scope=='core' and model in ['progress','joint'] and split in ['block','rpm']").copy()
s.insert(4,'unit',np.where(s.outcome=='Ra','um','log RMS'))
write(s,'simulation')
