from pathlib import Path
import pandas as pd,numpy as np,sys,json,hashlib
D=Path(__file__).parent
E=Path(sys.argv[1])/'evidence'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins=json.loads((E/'runs.lock.json').read_text())['runs']
for k,h in pins.items():
 r=E/'runs'/k
 assert sha(r/'manifest.json')==h
 for f,v in json.loads((r/'manifest.json').read_text())['files'].items():assert sha(r/f)==v
print('verified',len(pins),'pinned runs')
H=E/'runs/P2_history_20261212T233438Z'
M=E/'runs/P2_mechanics_20261212T230418Z'
print('verified',len(pins))
from nptdms import TdmsFile
from openpyxl import load_workbook
for s in load_workbook('data/parameters.xlsx',read_only=True):print(s.title,next(s.values))
print(set(tuple(c.name for g in TdmsFile.read_metadata(p).groups() for c in g.channels()) for p in Path("data/Vibration").glob("*/Test_Data.tdms")))
