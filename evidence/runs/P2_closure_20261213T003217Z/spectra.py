from pathlib import Path
import numpy as np,pandas as pd,sys,hashlib,io,time,resource
from nptdms import TdmsFile
from multiprocessing import Pool
D=Path(__file__).parent
M=Path(sys.argv[1])
g=pd.read_csv(M/'passes.csv')
def task(i):
 r=g.iloc[i]
 raw=Path('data/Vibration',r.pass_key,'Test_Data.tdms').read_bytes()
 assert hashlib.sha256(raw).hexdigest()==r.sha256
 t=TdmsFile.read(io.BytesIO(raw)).groups()[0]
 ch=[t[k] for k in ['X轴振动','Y轴振动','Z轴振动','AI3','AI7']]
 assert len({(len(c),c.properties['wf_start_time'],c.properties['wf_start_offset'],c.properties['wf_increment']) for c in ch})==1
 n=len(ch[0]);fs=51200;offset=(n-8*fs)//2
 assert offset>=0
 rows=[];compact=[]
 for label,start,size in [('center',offset,8),('short',(n-fs)//2,1),('left',0,1),('right',n-fs,1)]:
  if label in ['left','right'] and offset<fs:continue
  x=np.stack([c[start:start+size*fs] for c in ch])
  y=np.fft.rfft(x.reshape(5,-1,2048)*np.hanning(2048),axis=-1)[:,:,200:400].transpose(2,0,1)
  s=y@y.conj().transpose(0,2,1)/y.shape[-1]
  scale=np.sqrt(np.maximum(s.diagonal(axis1=1,axis2=2).real,1e-30))
  h=s/scale[:,:,None]/scale[:,None,:]
  v=h[:,:3,:3]
  if label=='center': compact=v.astype('complex64')
  w=v-h[:,:3,3:]@np.linalg.pinv(h[:,3:,3:],rcond=1e-8,hermitian=True)@h[:,3:,:3]
  d=np.sqrt(np.maximum(w.diagonal(axis1=1,axis2=2).real,1e-14))
  u=w/d[:,:,None]/d[:,None,:]
  assert np.linalg.eigvalsh(v).min()>-1e-8
  for band,l,a in [('lo',0,100),('hi',100,200),('five',0,40),('six',40,80)]:
   sl=slice(l,a)
   z=v[sl]
   ph=np.angle(z[:,0,1]*z[:,1,2]*z[:,2,0])
   coh=[np.median(abs(mat[sl,j,k])**2) for mat in [v,u] for j,k in [(0,1),(0,2),(1,2)]]
   rows.append([r.pass_key,r.block_id,n,start,label,band,*coh,np.median(np.linalg.eigvalsh(z)[:,-1])/3,np.median(abs(ph)),np.mean(d[sl]**2),np.mean(scale[sl,:3]**2)])
 return rows,compact
if __name__=='__main__':
 t=time.time();a=task(40)
 print('one',time.time()-t,resource.getrusage(0).ru_maxrss,len(a[0]))
 if len(sys.argv)>2:sys.exit()
 with Pool(4) as pool:
  out=[]
  for i,q in enumerate(pool.imap(task,range(len(g)))):
   out.append(q)
   if i%40==39:print(i+1)
 b=pd.DataFrame([r for rows,_ in out for r in rows],columns='pass_key block samples start window band XY XZ YZ partialXY partialXZ partialYZ concentration closure residual power'.split())
 assert np.isfinite(b.select_dtypes('number')).all().all()
 b.to_csv(D/'spectra.csv',index=False)
 np.savez_compressed(D/'coherency.npz',id=g.pass_key.to_numpy(dtype='U8'),H=np.stack([a for _,a in out]))
 print(b.groupby('window').size())
