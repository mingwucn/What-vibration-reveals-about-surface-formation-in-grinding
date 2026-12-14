"""TASK-006 B. Run with a repository at dispatch and an empty output path."""
import hashlib, json, platform, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd

if not __debug__:
    raise RuntimeError("Enable assertions")
root, out = map(Path, sys.argv[1:])
out.mkdir(exist_ok=False)
D = "b0db780326c72b9987ca514f62da3381462fcfad"
def git(*args):
    return subprocess.check_output(['git','-C',root,*args])

def digest(data):
    return hashlib.sha256(data).hexdigest()

def verify(path, rev=D):
    data = git('cat-file','blob',rev+':'+path)
    assert data == (root/path).read_bytes(), path
    return dict(blob=git('rev-parse',rev+':'+path).decode().strip(),
                bytes=len(data),sha256=digest(data))

registry='research/registry/tasks.json'
verify(registry)
task,=[x for x in json.loads((root/registry).read_text())['records'] if x['id']=='TASK-006']
job,=[x for x in task['jobs'] if x['id']=='offset']
queue='research/handoffs/README.md'
sheet, inventory=job['instructions'],task['input_inventory']
inputs={}
for path,sha in [(queue,task['queue_sha256']),(task['request'],task['request_sha256']),
                 (sheet,job['sha256']),(inventory,task['input_inventory_sha256'])]:
    inputs[path]=verify(path)
    assert inputs[path]['sha256']==sha
inv=json.loads((root/inventory).read_text())
assert inv['archive_commit']==task['archive_commit']
pins=inv['jobs']['offset']
assert len(pins)==18
for path,pin in pins.items():
    inputs[path]=verify(path)
    assert inputs[path]==verify(path,inv['archive_commit'])=={k:pin[k] for k in inputs[path]}

def read(name):
    path,=[p for p in pins if Path(p).name==name+'.csv']
    return pd.read_csv(root/path,float_precision='round_trip',keep_default_na=False)

checks=[]
def check(name,a,b):
    np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-9,err_msg=name)
    checks.append(dict(check=name,count=np.size(a),max_abs=float(np.max(np.abs(np.asarray(a)-b))),passed=True))

def compare(name,df,keys):
    old=read(name)
    x,y=[z[old.columns].sort_values(keys).reset_index(drop=True) for z in (df,old)]
    assert not x.duplicated(keys).any() and len(x)==len(y)
    for k in y:
        if k=='cosine':
            assert np.array_equal(x[k].isna(),y[k]=='')
            ok=x[k].notna()
            check(name+'.cosine',x.loc[ok,k],y.loc[ok,k].astype(float))
        elif y[k].dtype.kind=='f':
            check(name+'.'+k,x[k],y[k])
        else:
            assert x[k].astype(str).tolist()==y[k].astype(str).tolist(), (name,k)
    checks.append(dict(check=name+' keys and metadata',count=len(x),max_abs=0,passed=True))

def ids(v):
    return ' '.join(map(str,v))

cases='reference loss01 loss04 soft stiff mesh3 step25'.split()
models=['measured','structural','flat']
pairs=[('flat','structural'),('zero','structural'),('zero','flat')]
metrics=['mae_db','mse_db2','magnitude_db2','pattern_db2']
groups=['scenario','cohort','split']
keys=groups+['block']
blocks=list(range(1,17))
hz=np.arange(1000,3001)
s=read('spectra')
assert len(s)==7*16*2001
raw=read('scores')
assert raw.groupby('block').rpm.nunique().eq(1).all()
rpm=raw.groupby('block').rpm.first().to_dict()
assert set(rpm.values())=={20,40,60,80}
scores, contrasts, arrays, components, offsets=[],[],[],[],[]
for case in cases:
    z=s[s.scenario==case].sort_values(['block','hz'])
    np.testing.assert_array_equal(z.block,np.repeat(blocks,len(hz)))
    np.testing.assert_array_equal(z.hz,np.tile(hz,16))
    power=z[models].to_numpy().reshape(16,2001,3)
    db=z[[m+'_db' for m in models]].to_numpy().reshape(power.shape)
    assert np.isfinite(power).all() and np.isfinite(db).all() and power.min()>=0
    check(case+' mean relative power',power.mean(axis=1),1.)
    check(case+' archived dB',db,10*np.log10(np.maximum(1e-12,power)))
    if case=='reference':
        reference=power[:,:,0],db[:,:,0]
    for v,w in zip((power[:,:,0],db[:,:,0]),reference):
        np.testing.assert_array_equal(v,w)
    for j,m in enumerate(models):
        hits=np.argwhere(power[:,:,j]<=1e-12)
        checks.append(dict(check=case+' '+m+' floor <=1e-12',count=len(hits),passed=True,
                           minimum_power=power[:,:,j].min(),block_hz=' '.join(f'{b+1}:{hz[h]}' for b,h in hits)))
    for cohort,eligible in [('core',[i for i in blocks if i not in (7,8,9)]),('all',blocks)]:
        for split in ('block','rpm'):
            def fold(i):
                return i if split=='block' else rpm[i]
            for b in eligible:
                tr=[i for i in eligible if fold(i)!=fold(b)]
                key=dict(scenario=case,cohort=cohort,split=split,block=b,fold=fold(b),rpm=rpm[b])
                info=dict(key,training_blocks=ids(tr),training_count=len(tr),bins=len(hz))
                held=db[b-1]
                mean=db[np.array(tr)-1].mean(axis=0)
                x,ring,flat=(held-mean).T
                if case=='reference':
                    arrays.append(pd.DataFrame(dict(key,hz=hz,measured_delta_db=x,
                                                    structural_delta_db=ring,flat_delta_db=flat)))
                row=info.copy()
                for model,y,pred in [('structural',ring,held[:,1]),('flat',flat,held[:,2]),
                                     ('zero',np.zeros_like(x),mean[:,0])]:
                    raw_mae=np.abs(held[:,0]-pred).mean()
                    scores.append(dict(key,model='empirical' if model=='zero' else model,
                                       empirical_training_blocks=ids(tr),mae_db=raw_mae))
                    meta=dict(info,candidate=model,raw_mae_db=raw_mae)
                    row['raw_'+model+'_db']=raw_mae
                    def offset(v):
                        return v[0] if np.all(v==v[0]) else v.mean()
                    u,v=offset(x),offset(y)
                    for convention,X,Y in [('original',x,y),('centred',x-u,y-v)]:
                        a,beta=[np.sqrt(np.mean(t*t)) for t in (X,Y)]
                        defined=a>0 and beta>0
                        c=np.mean(X*Y)/(a*beta) if defined else None
                        assert not defined or abs(c)<=1+1e-12
                        mag=(a-beta)**2
                        pat=2*a*beta*(1-c) if defined else 0.
                        mae=np.abs(X-Y).mean()
                        mse=np.mean((X-Y)**2)
                        components.append(dict(meta,convention=convention,a_db=a,b_db=beta,
                            defined=defined,cosine=c,mae_db=mae,mse_db2=mse,magnitude_db2=mag,
                            pattern_db2=pat,identity_residual_db2=mse-mag-pat,
                            near_zero_x=0<a<=1e-9,near_zero_y=0<beta<=1e-9))
                        if convention=='original':
                            row[model+'_db']=old_mae=mae
                            old_mse=mse
                    offsets.append(dict(meta,x_offset_db=u,y_offset_db=v,x_minus_y_db=u-v,
                        offset_squared_db2=(u-v)**2,original_mae_db=old_mae,centred_mae_db=mae,
                        original_mse_db2=old_mse,centred_mse_db2=mse,change_mae_db=mae-old_mae,
                        change_mse_db2=mse-old_mse,residual_db2=old_mse-mse-(u-v)**2))
                for i,j in pairs:
                    row[i+'_minus_'+j+'_db']=row[i+'_db']-row[j+'_db']
                row['beats_both']=row['structural_db']<min(row['flat_db'],row['zero_db'])
                contrasts.append(row)

C,O=pd.DataFrame(components),pd.DataFrame(offsets)
assert len(C)==2436 and len(O)==1218 and len(contrasts)==406
compare('scores',pd.DataFrame(scores),keys+['model'])
compare('h2_scores',pd.DataFrame(contrasts),keys)
compare('spectral_differences',pd.concat(arrays),keys+['hz'])
compare('spectral_components',C[C.convention=='original'],keys+['candidate'])
check('MSE decomposition db2',C.identity_residual_db2,0.)
check('offset decomposition db2',O.residual_db2,0.)
for conv,g in C.groupby('convention'):
    print(conv,g[['defined','near_zero_x','near_zero_y']].sum())
    for k in ['a_db','b_db']:
        print(k,g.loc[g[k]>0,k].min())
print('floor',sum(i['count'] for i in checks if 'floor' in i['check']))

S=[]; P=[]; L=[]; archived=[]
def flags(d,e):
    return dict(near_tie=abs(d)<=1e-9,reversal=d*e<0,other_convention_gain=e)

for key,g in C.groupby(groups,sort=False):
    base=dict(zip(groups,key))
    for conv,h in g.groupby('convention',sort=False):
        info=dict(base,convention=conv)
        other=g[g.convention!=conv]
        for m,t in h.groupby('candidate',sort=False):
            S.append(dict(info,candidate=m,blocks=len(t),defined_blocks=t.defined.sum(),
                          block_ids=ids(t.block),**t[['a_db','b_db','cosine']+metrics].mean().to_dict()))
        for i,j in pairs:
            def select(frame,name):
                return frame[frame.candidate==name].set_index('block')
            a,b=select(h,i),select(h,j)
            for metric in metrics:
                d=a[metric]-b[metric]
                e=select(other,i)[metric]-select(other,j)[metric]
                om=pd.Series({k:d.drop(k).mean() for k in d.index})
                gain=d.mean()
                stats=dict(control=i,candidate=j,blocks=len(d),wins=(d>0).sum(),losses=(d<0).sum(),
                           ties=(d==0).sum(),win_ids=ids(d.index[d>0]),loss_ids=ids(d.index[d<0]),
                           tie_ids=ids(d.index[d==0]),omit_min_ids=ids(om.index[om==om.min()]),
                           omit_max_ids=ids(om.index[om==om.max()]))
                if conv=='original' and metric=='mae_db':
                    archived.append(dict(base,**stats,control_db=a[metric].mean(),candidate_db=b[metric].mean(),
                                         gain_db=gain,omit_min_db=om.min(),omit_max_db=om.max()))
                pair=dict(info,control=i,candidate=j,metric=metric,unit='dB' if metric=='mae_db' else 'dB²')
                P.append(dict(pair,**{k:v for k,v in stats.items() if k not in pair},scope='mean',
                              control_error=a[metric].mean(),candidate_error=b[metric].mean(),gain=gain,
                              omit_min=om.min(),omit_max=om.max(),**flags(gain,e.mean())))
                for k in d.index:
                    run=dict(pair,block=k,**a.loc[k,['fold','rpm','training_blocks','bins']].to_dict())
                    P.append(dict(run,scope='run',control_error=a.at[k,metric],candidate_error=b.at[k,metric],
                                  gain=d[k],**flags(d[k],e[k])))
                    L.append(dict(run,omitted_block=k,remaining=len(d)-1,gain=om[k],full_gain=gain,
                                  omission_reversal=om[k]*gain<0,**flags(om[k],e.drop(k).mean())))

compare('summary',pd.DataFrame(archived),groups+['control','candidate'])
S,P,L=map(pd.DataFrame,(S,P,L))
assert len(S)==168 and len(P)==10416 and len(L)==9744
ref=S.query("scenario=='reference' and cohort=='core'")
print(ref.to_string(index=False))
for split,expected in [('block',[2.699,1.069,.977]),('rpm',[2.656,1.113,1.027])]:
    t=ref[(ref.split==split)&(ref.convention=='original')]
    assert t.mae_db.round(3).tolist()==expected
    flat=O.query("scenario=='reference' and cohort=='core' and candidate=='flat' and split==@split").raw_mae_db.mean()
    check('raw flat '+split,flat,2.3334982903152497)
    assert round(flat,3)==2.333
    print('raw flat',flat)

for name,df in [('offsets',O),('components',C),('summary',S),('paired_effects',P),
                ('omissions',L),('checks',pd.DataFrame(checks))]:
    df.to_csv(out/(name+'.csv'),index=False,lineterminator='\n')
for name,df in [('mean',P[P.scope=='mean']),('run',P[P.scope=='run']),('omit',L)]:
    t=df[df.convention=='centred']
    print(name,t.groupby(['metric','control','candidate']).agg(
        lo=('gain','min'),hi=('gain','max'),wins=('gain',lambda v:(v>0).sum()),
        rev=('reversal','sum'),near=('near_tie','sum')).to_string())
    if name=='mean':
        print(t.loc[t.groupby(['metric','control','candidate']).gain.idxmax(),
                    groups+['control','candidate','metric','gain','other_convention_gain']].to_string(index=False))
print(O.groupby('candidate').offset_squared_db2.agg(['min','max','mean']))
print(pd.DataFrame(checks).nlargest(6,'max_abs'))

roles={'analyze.py':'Reproducible archived-array arithmetic and validation',
       'README.md':'Reproduction, findings and qualifications',
       'summary.csv':'Equal-run candidate summaries under both conventions',
       'components.csv':'Per-run RMS and pattern decomposition under both conventions',
       'offsets.csv':'Per-run offsets, changes and identity residuals',
       'paired_effects.csv':'Run and aggregate paired comparisons with ranking changes',
       'omissions.csv':'Influence when each scored run is omitted',
       'checks.csv':'Replay diagnostics, power floors and identities'}
for path in ('README.md','analyze.py'):
    (out/path).write_bytes(Path(__file__).with_name(path).read_bytes())
files={p:dict(role=r,bytes=(out/p).stat().st_size,sha256=digest((out/p).read_bytes())) for p,r in roles.items()}
manifest=dict(task='TASK-006',job='offset',run='P2_offset_20261214T014026Z',
              status='complete',failed_checks=[],missing_inputs=[],project=inv['project'],
              repository=inv['repository'],base_sha=D,request_commit=D,archive_commit=inv['archive_commit'],
              request=task['request'],request_sha256=task['request_sha256'],queue_sha256=task['queue_sha256'],
              inputs=inputs,files=files,scope='Archived 1000-3000 Hz spectra only, all 7 scenarios, core and all, block and rpm',
              result='Newly calculated frequency centring and replay of archived contrasts',
              environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                               system=platform.system(),machine=platform.machine(),threads=1),
              checks=dict(replay='passed',details='checks.csv',held_runs=406,components=len(C),
                          checks_rows=len(checks),pinned_files=len(pins),summaries=len(S)))
(out/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
(out/'SHA256SUMS').write_text(''.join(f'{digest((out/p).read_bytes())}  {p}\n' for p in sorted([*files,'manifest.json'])))
