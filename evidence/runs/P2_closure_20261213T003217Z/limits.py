from pathlib import Path
import numpy as np,json,hashlib
D=Path(__file__).parent
out={}
for f,expected in [('data_audit/g1/G1_GATE.json','2042eeb875cabd222088b96df7fad757eee667f98ef6117102d20ec76fc311b5'),('process_basis/g2/G2_GATE.json','267477b7e0474f7c2a1f867772eb69c1025cc8090fcf6b541339901cf29f46d1')]:
 p=Path('reports/evidence/p2')/f
 assert expected in (p.parent/'RUN_MANIFEST.json').read_text()
 assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
 v=json.loads(p.read_bytes())
 out[str(p)]=dict(bytes=p.stat().st_size,sha256=expected,extract={k:v[k] for k in ['passed','base_record_count','common_complete_case_count','same_linear_span_as_raw_log_settings'] if k in v})
# Algebraic observational equivalence, no generated signals
H=np.load(D/'coherency.npz')['H'].astype(complex)
a,V=np.linalg.eigh(H)
assert a.min()>0
B=V*np.sqrt(a)[:,:,None,:]
U=np.fft.fft(np.eye(3))/np.sqrt(3)
out['min_eigenvalue']=a.min()
for name,L in [('identity',B),('unitary',B@U)]:
 out[name]=abs(H-L@L.conj().transpose(0,1,3,2)).max()
 assert out[name]<1e-6
print(out)
(D/'limits.json').write_text(json.dumps(out,indent=2)+'\n')
