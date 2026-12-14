from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).parent
a=np.load(D/'coherency.npz')
H=a['H'].astype(complex)
ids=a['id']
v=H[:,:,0,1]*H[:,:,1,2]*H[:,:,2,0]
assert np.max(abs(H-H.conj().transpose(0,1,3,2)))<1e-6
rows=[]
for b in range(1,17):
 z=v[[list(ids).index(f'{b}-{j:02d}') for j in range(1,21)]].imag
 for split,mask in [('time',np.arange(20)<10),('parity',np.arange(20)%2==0)]:
  pred=np.where(mask[:,None],z[~mask].mean(0),z[mask].mean(0))
  for band,l,h in [('lo',0,100),('hi',100,200),('five',0,40),('six',40,80)]:
   x=z[:,l:h];y=pred[:,l:h]
   zero=np.mean(x*x);err=np.mean((x-y)**2)
   rows.append([b,split,band,zero,err,1-err/zero])
r=pd.DataFrame(rows,columns='block split band zero_mse held_mse gain'.split())
r.to_csv(D/'closure.csv',index=False)
print(r[~r.block.isin([7,8,9])].groupby(['split','band']).gain.agg(['min','median','max',lambda x:(x>0).sum()]))
