"""TASK-006 A. python3 -Bu progression.py DISPATCH_CHECKOUT EMPTY_OUT"""
from pathlib import Path
import numpy as np, pandas as pd
import hashlib, json, subprocess, sys
if not __debug__: raise RuntimeError("Enable assertions")
root=Path(sys.argv[1])
D='b0db780326c72b9987ca514f62da3381462fcfad'
def git(*args):
    return subprocess.check_output(['git','-C',root,*args])
def sha(b):return hashlib.sha256(b).hexdigest()
def get(path):
    b=git('cat-file','blob',D+':'+path)
    assert (root/path).read_bytes()==b,path
    return b
task=next(r for r in json.loads(get('research/registry/tasks.json'))['records'] if r['id']=='TASK-006')
for path,h in [(task['request'],task['request_sha256']),('research/handoffs/README.md',task['queue_sha256']),
               (task['input_inventory'],task['input_inventory_sha256'])]+[(r['instructions'],r['sha256']) for r in task['jobs']]:
    assert sha(get(path))==h,path
inv=json.loads(get(task['input_inventory']))
assert inv['archive_commit']==task['archive_commit']
paths={}
for job in (inv['jobs'] if len(sys.argv)==2 else ['progression']):
    for path,m in inv['jobs'][job].items():
        b=get(path)
        assert len(b)==m['bytes'] and sha(b)==m['sha256']
        for c in [D,inv['archive_commit']]:
            assert git('rev-parse',c+':'+path).decode().strip()==m['blob']
        paths[Path(path).name]=root/path
    print(job,len(inv['jobs'][job]),'verified')
if len(sys.argv)==2:sys.exit(0)
out=Path(sys.argv[2])
out.mkdir(parents=True,exist_ok=True)
assert not any(out.iterdir()),'Use an empty output directory'
def read(n):
    return pd.read_csv(paths[n+'.csv'],float_precision='round_trip',dtype={'min_omit_ids':str,'max_omit_ids':str,'both_ids':str,'win_ids':str},keep_default_na=False,na_values=[''] if n=='observed' else [])
def ids(values):return ' '.join(map(str,values))
def frame(rows):return pd.DataFrame(rows)
def save(data,n):data.to_csv(out/(n+'.csv'),index=False)
checks=[]
def verify(label,x,y,atol=1e-9,rtol=1e-9):
    x,y=np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float))
    assert np.isfinite(x).all() and np.isfinite(y).all()
    np.testing.assert_allclose(x,y,atol=atol,rtol=rtol,err_msg=label)
    checks.append(dict(check=label,count=x.size,max_absolute_error=np.max(abs(x-y)),atol=atol,rtol=rtol,status='pass'))
def exact(label,n):checks.append(dict(check=label,count=n,max_absolute_error=0,atol=0,rtol=0,status='pass'))
def compare(name,df,keys,cols,labels):
    ref=read(name)
    u=ref.merge(df,on=keys,validate='1:1',suffixes=('_ref',''))
    assert len(u)==len(ref)==len(df),name
    for col in labels:
        assert (u[col]==u[col+'_ref']).all(),(name,col,u[u[col]!=u[col+'_ref']].head())
    for col in cols:
        verify(name+' '+col,u[col],u[col+'_ref'])
    exact(name+' keys and labels',len(u))
def centre(v):return v-v.mean() if np.ptp(v) else np.zeros_like(v)
cols=['wheel','rpm','depth','position','turns']
targets=['Ra','V']
units=['nm','ln_RMS']
models=['progress','joint','mean','settings']
new='progress_no_elapsed'
fk=['scope','split','fold']
sk=fk+['block','outcome','model']
metrics=['mae','mse','mean_sq','centred_mse']
obs=read('observed').set_index('pass_key',verify_integrity=True)
assert list(obs.index)==[f'{b}-{p:02}' for b in range(1,17) for p in range(1,21)]
assert list(obs[obs.Ra.isna()].index)==['1-01']
assert list(obs.block)==list(np.repeat(range(1,17),20))
assert list(obs.position)==list(np.tile(range(1,21),16))
assert obs.groupby('block').rpm.nunique().eq(1).all()
verify('V log norm',obs.V,np.log(np.linalg.norm(obs[['Xrms','Yrms','Zrms']].values,axis=1)),1e-12,0)
verify('turns',obs.turns,obs.position*obs.rpm,0,0)
obs=obs.drop(index='1-01')
assert np.isfinite(obs[cols+targets]).all().all()
raw=read('held')
assert not raw.duplicated(fk+['model','outcome','id']).any()
assert set(raw.id)==set(obs.index) and np.isfinite(raw[['observed','predicted']]).all().all()
for (split,o),g in raw.groupby(['split','outcome']):
    verify(split+' '+o+' saved targets',g.observed,obs.loc[g.id,o],1e-12,0)
    verify(split+' '+o+' fold',g.fold,obs.loc[g.id,split],0,0)
held=raw[raw.model.isin(models)]
assert len(held)==2312*4
fits=read('fits')
assert fits.selected.sum()==37 and not fits.duplicated(fk+['model']).any()
ties=read('physical_trajectory_components')
parts=[]
def score(z,model,yhat):
    result=[]
    for b,g in z.groupby('block'):
        assert len(g)==(19 if b==1 else 20)
        for o,scale,unit in zip(targets,[1000.,1.],units):
            y=g[o].to_numpy()*scale
            p=yhat.loc[g.index,o].to_numpy()*scale
            e=y-p
            a,h=centre(y),centre(p)
            ar,br=np.sqrt((a*a).mean()),np.sqrt((h*h).mean())
            mag=(ar-br)**2
            pat=2*(ar*br-(a*h).mean()) if ar*br else 0.
            result.append(dict(info,model=model,block=int(b),rpm=int(g.rpm.iloc[0]),wheel_m_s=g.wheel.iloc[0],
                depth_um=g.depth.iloc[0],n=len(g),outcome=o,unit=unit,observed_mean=y.mean(),
                predicted_mean=p.mean(),signed_error=e.mean(),mae=abs(e).mean(),mse=(e*e).mean(),
                mean_sq=e.mean()**2,centred_mse=((a-h)**2).mean(),constant_predicted=np.ptp(p)==0,
                magnitude=mag,pattern=pat,observed_rms=ar,predicted_rms=br,zero_beta=info['zero'+o]))
    return result
old=[]
for (scope,split,f),group in held.groupby(fk):
    fold=int(f)
    universe=obs if scope=='all' else obs[~obs.block.isin([7,8,9])]
    assert len(universe)=={'core':259,'all':319}[scope]
    tr=universe[universe[split]!=f];te=universe[universe[split]==f]
    assert set(group.id)==set(te.index) and len(group)==len(te)*8 and not set(tr.block)&set(te.block)
    sel=(fits.scope==scope)&(fits.split==split)&(fits.fold==f)
    candidates=fits[sel&fits.model.str.startswith('FE_')&~fits.model.str.contains('_3_')]
    r,=list(candidates[candidates.selected].itertuples())
    assert len(candidates)==9 and r.loss==candidates.loss.min()
    recorded=ties[(ties.scope==scope)&(ties.split==split)&(ties.fold==f)]
    assert set(recorded.selected_case)=={r.model}
    other=candidates[(abs(candidates.loss-r.loss)<=1e-10)&~candidates.selected]
    assert set(recorded.exact_other)=={sum(other.loss==r.loss)}
    for text in recorded.other_pairs_1e10:
        assert set(filter(None,text.split('|')))==set(m+'/'+m for m in other.model),text
    assert (candidates.loc[:candidates[candidates.selected].index[0]].loss==r.loss).sum()==1
    stats=[r.meanRa,r.meanV]
    verify(f'{scope} {split} {fold} training complement',tr[targets].mean(),stats)
    info=dict(scope=scope,split=split,fold=fold,selected_case=r.model,betaRa=r.betaRa,betaV=r.betaV,
              zeroRa=r.betaRa==0,zeroV=r.betaV==0,exact_other=int(recorded.exact_other.iloc[0]),
              other_pairs_1e10=recorded.other_pairs_1e10.iloc[0])
    preds={m:group[group.model==m].pivot(index='id',columns='outcome',values='predicted').loc[te.index,targets] for m in models}
    verify(f'{scope} {split} {fold} mean control',preds['mean'],stats,1e-12,0)
    for o in targets:
        if info['zero'+o]:assert np.array_equal(preds['mean'][o],preds['joint'][o])
    for m in models:old.extend(score(te,m,preds[m]))
    parts.append((info,tr,te))
assert len(parts)==37
exact('selected cases, ties, zero slopes, test keys',37)
old=frame(old)
compare('joint_components',old.assign(zero_betaV=old.zeroV),sk,metrics+['signed_error','observed_mean','predicted_mean','betaRa','betaV'],['selected_case','n','unit','zero_betaV','rpm','wheel_m_s','depth_um'])
compare('physical_trajectory_components',old,sk,metrics+['magnitude','pattern','observed_rms','predicted_rms','betaRa','betaV'],['n','unit','rpm','selected_case','zeroRa','zeroV','zero_beta','constant_predicted','exact_other','other_pairs_1e10'])
def effects(df,comparisons,measures=metrics):
    res=[]
    for (s,k),g in df.groupby(['scope','split']):
        meta=g[(g.model=='joint')&(g.outcome=='Ra')].set_index('block')
        for metric in measures:
            w=g.pivot(index='block',columns=['model','outcome'],values=metric)
            for ref,can in comparisons:
                delta=w[ref]-w[can]
                for b,r in meta.iterrows():
                    a,v=delta.loc[b,targets]
                    res.append(dict(scope=s,split=k,fold=r.fold,block=b,n=r.n,rpm=r.rpm,wheel_m_s=r.wheel_m_s,
                        depth_um=r.depth_um,reference=ref,candidate=can,metric=metric,selected_case=r.selected_case,
                        zeroRa=r.zeroRa,zeroV=r.zeroV,zero_betaV=r.zeroV,reference_Ra=w.at[b,(ref,'Ra')],
                        candidate_Ra=w.at[b,(can,'Ra')],reference_V=w.at[b,(ref,'V')],candidate_V=w.at[b,(can,'V')],
                        gain_Ra=a,gain_V=v,both_win=a>0 and v>0,both_loss=a<0 and v<0,
                        near_Ra=abs(a)<=1e-9,near_V=abs(v)<=1e-9))
    return frame(res)
pairkey=['scope','split','reference','metric']
replay=effects(old,[(m,'joint') for m in ['progress','mean','settings']])
compare('joint_wins',replay,pairkey+['block'],['gain_Ra','gain_V'],['fold','n','rpm','both_win','zero_betaV','wheel_m_s','depth_um'])
extra=effects(old,[(m,'joint') for m in ['progress','mean','settings']],['magnitude','pattern'])
allpairs=pd.concat([replay,extra],ignore_index=True)
compare('joint_outcomes',allpairs.assign(both_win=(allpairs.gain_Ra>1e-9)&(allpairs.gain_V>1e-9)),pairkey+['block'],['gain_Ra','gain_V'],['fold','n','both_win','zeroRa','zeroV'])
def legacy(g):
    stats=[]
    for key,u in g.groupby(pairkey):
        u=u.set_index('block').sort_index()
        for o in targets:
            v=u['gain_'+o]
            loo=pd.Series({b:v.drop(b).mean() for b in v.index})
            stats.append(dict(zip(pairkey,key),outcome=o,blocks=len(u),pairs=u.n.sum(),
                joint=u['candidate_'+o].mean(),control=u['reference_'+o].mean(),gain=v.mean(),
                wins=sum(v>0),ties=sum(v==0),win_ids=ids(v[v>0].index),both_wins=u.both_win.sum(),
                both_ids=ids(u[u.both_win].index),min_delete=loo.min(),max_delete=loo.max(),
                min_omit_ids=ids(loo[loo==loo.min()].index),max_omit_ids=ids(loo[loo==loo.max()].index)))
    return frame(stats)
summary0=legacy(replay)
compare('h3_scores',summary0,pairkey+['outcome'],['joint','control','gain','min_delete','max_delete'],['blocks','pairs','wins','ties','win_ids','both_wins','both_ids','min_omit_ids','max_omit_ids'])
main=summary0.query("scope=='core' and split=='block' and reference=='progress'")
assert list(main.query("metric=='mae'")[['control','joint']].round(3).values.ravel())==[7.696,8.738,.288,.366]
assert set(main.query("metric=='mae'").both_ids)=={'2 5 12 16'}
assert set(main.query("metric=='centred_mse'").both_ids)=={'13'}
speed=replay.query("scope=='all' and split=='rpm' and reference=='progress' and metric=='mae'")
assert speed.gain_Ra.mean()>0 and speed.gain_V.mean()>0 and speed[speed.block!=7].gain_V.mean()<0
print('Full archival replay passed. Ready for fixed ridge.')
folds,heldout,added=[],[],[]
for info,tr,te in parts:
    x=tr[cols].values
    y=tr[targets].values
    mu=x.mean(0)
    sd=x.std(0,ddof=0)
    scale=np.where(sd==0,1.,sd)
    ym=y.mean(0)
    z=(x-mu)/scale
    H=z.T@z+np.eye(len(cols))
    rhs=z.T@(y-ym)
    coef=np.linalg.solve(H,rhs)
    rawcoef=coef/scale[:,None]
    intercept=ym-mu@rawcoef
    # Check first-order optimality directly from penalized residuals.
    resid=z@coef-(y-ym)
    norm=lambda mat:np.max(abs(mat),axis=0)
    denom=np.linalg.norm(H,np.inf)*norm(coef)+norm(rhs)
    err=norm(z.T@resid+coef)/np.maximum(denom,np.finfo(float).tiny)
    tag=' '.join(str(info[k]) for k in fk)
    verify(tag+' scaled slope residual',err,0,1e-12,0)
    verify(tag+' intercept gradient per pass',resid.mean(0),0,1e-12,0)
    pred=((te[cols].values-mu)/scale)@coef+ym
    verify(tag+' raw prediction form',pred,te[cols].values@rawcoef+intercept)
    detail=dict(info,model=new,columns=ids(cols),penalty=1,n_train=len(tr),n_test=len(te),
                train_blocks=ids(tr.block.unique()),test_blocks=ids(te.block.unique()),
                train_rpm=ids(sorted(tr.rpm.unique())),test_rpm=ids(sorted(te.rpm.unique())),
                train_keys=ids(tr.index),test_keys=ids(te.index))
    for j,o in enumerate(targets):
        detail.update({o+'_mean':ym[j],o+'_intercept':intercept[j],o+'_scaled_residual':err[j]})
        for i,col in enumerate(cols):
            detail.update({col+'_mean':mu[i],col+'_sd':sd[i],col+'_scale':scale[i],
                           o+'_coef_z_'+col:coef[i,j],o+'_coef_raw_'+col:rawcoef[i,j]})
        mult=1000 if o=='Ra' else 1
        for ix,(p,r) in enumerate(te.iterrows()):
            heldout.append(dict(info,model=new,block=int(r.block),rpm=int(r.rpm),position=int(r.position),id=p,
                                outcome=o,fit_unit=['um','ln_RMS'][j],observed=r[o],predicted=pred[ix,j],
                                score_unit=units[j],observed_score=r[o]*mult,predicted_score=pred[ix,j]*mult))
    folds.append(detail)
    added.extend(score(te,new,pd.DataFrame(pred,index=te.index,columns=targets)))
h=frame(heldout)
assert len(h)==2312 and not h.duplicated(['scope','split','outcome','id']).any()
assert len(folds)==37 and len(added)==116
scores=pd.concat([old,frame(added)],ignore_index=True)
verify('per-run MSE identity',scores.mse,scores.mean_sq+scores.centred_mse)
exact('held predictions and memberships',len(h))
pairs=effects(scores,[('progress','joint'),(new,'joint'),('settings','joint'),(new,'progress')])
assert len(pairs)==928
summary,omits=[],[]
for k,g in pairs.groupby(['scope','split','reference','candidate','metric']):
    g=g.set_index('block').sort_index()
    def aggregate(x):
        row=dict(scope=k[0],split=k[1],reference=k[2],candidate=k[3],metric=k[4],blocks=len(x),pairs=x.n.sum(),
                 both_wins=x.both_win.sum(),both_win_ids=ids(x.index[x.both_win]),
                 both_losses=x.both_loss.sum(),both_loss_ids=ids(x.index[x.both_loss]))
        for o in targets:
            v=x['gain_'+o]
            row['reference_'+o]=x['reference_'+o].mean()
            row['candidate_'+o]=x['candidate_'+o].mean()
            row['gain_'+o]=v.mean()
            row['unit_'+o]=units[targets.index(o)]+('' if k[4]=='mae' else '^2')
            for name,mask in [('win',v>0),('loss',v<0),('tie',v==0),('near',abs(v)<=1e-9)]:
                row[o+'_'+name+'_count']=mask.sum()
                row[o+'_'+name+'_ids']=ids(v.index[mask])
        row['both_improve']=row['gain_Ra']>0 and row['gain_V']>0
        return row
    full=aggregate(g)
    loo=[]
    for b in g.index:
        row=aggregate(g.drop(b))
        row['omitted']=b
        row['omitted_fold']=g.loc[b,'fold']
        for o in targets:
            row['reversal_'+o]=row['gain_'+o]*full['gain_'+o]<0
            row['near_mean_'+o]=abs(row['gain_'+o])<=1e-9
        row['conjunction_changed']=row['both_improve']!=full['both_improve']
        loo.append(row)
    for o in targets:
        v=[r['gain_'+o] for r in loo]
        full[o+'_min_omit']=min(v)
        full[o+'_max_omit']=max(v)
        full[o+'_reversals']=ids(r['omitted'] for r in loo if r['reversal_'+o])
        full[o+'_near_mean']=abs(full['gain_'+o])<=1e-9
    full['every_omission_both']=all(r['both_improve'] for r in loo)
    full['conjunction_changes']=ids(r['omitted'] for r in loo if r['conjunction_changed'])
    full['ranking_change_from_progress']=False
    if k[2]==new and k[3]=='joint':
        original=replay[(replay.scope==k[0])&(replay.split==k[1])&(replay.metric==k[4])&(replay.reference=='progress')]
        full['ranking_change_from_progress']=any(original['gain_'+o].mean()*full['gain_'+o]<0 for o in targets)
    summary.append(full)
    omits.extend(loo)
assert len(summary)==64 and len(omits)==928
exact('original replay anchor and sensitivity assertions',len(summary0))
exact('request, queue, inventory and worker sheets',5)
exact('progression pins at both revisions',17)
for data,n in [(frame(folds),'folds'),(h,'predictions'),(scores,'run_scores'),(pairs,'paired_effects'),
               (frame(summary),'summary'),(frame(omits),'omissions'),(frame(checks),'checks')]:save(data,n)
print(frame(summary).query("metric=='mae'")[['scope','split','reference','candidate','reference_Ra','candidate_Ra','gain_Ra','reference_V','candidate_V','gain_V','both_win_ids','Ra_reversals','V_reversals']].to_string(index=False))
