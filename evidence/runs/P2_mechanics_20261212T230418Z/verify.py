from pathlib import Path
import sys,json,hashlib
D=Path(__file__).parent
E=Path(sys.argv[1])/'evidence'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins=json.loads((E/'runs.lock.json').read_text())['runs']
for name,h in pins.items():
 r=E/'runs'/name
 assert sha(r/'manifest.json')==h
 files=json.loads((r/'manifest.json').read_text())['files']
 for k,v in files.items():assert sha(r/k)==v,k
 print(name,len(files))
(D/'pins.json').write_text(json.dumps(dict(runs=pins,protocol=sha(D/'protocol.md')),indent=2))
