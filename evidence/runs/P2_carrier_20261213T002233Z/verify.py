from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).parent
b=pd.read_csv(D/'blocks.csv')
for name in ['aX','aY','aZ','cXY','cXZ','cYZ']:
 v=b[name[0]+'1'+name[1:]]-b[name[0]+'0'+name[1:]]
 print(name,v.min(),v.max());assert (v>0).all()
h=pd.read_csv(D/'held.csv')
for (scope,split,k),g in h.groupby(['scope','split','block']):
 assert len(g)==144
 z=h[(h.scope==scope)&(h.split==split)&(~h.model.isin(['mean','selected']))]
 w=z[z.block!=k] if split=='block_id' else z[~z.block.isin(b[b.rpm==b[b.block_id==k].rpm.iloc[0]].block_id)]
 losses=w.groupby('model').error.mean()
 assert np.isclose(losses[g.selected.iloc[0]],losses.min())
 np.testing.assert_allclose(g[g.model=='selected'].prediction,g[g.model==g.selected.iloc[0]].prediction)
print('fold selection passed')
