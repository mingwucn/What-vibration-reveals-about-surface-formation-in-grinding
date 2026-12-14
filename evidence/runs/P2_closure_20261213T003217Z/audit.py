from pathlib import Path
import pymupdf,numpy as np
from nptdms import TdmsFile
doc=pymupdf.open(next(Path('data').glob('*.pdf')))
for i,p in enumerate(doc):
 for l in p.get_text().splitlines():
  if any(k in l for k in ['每组','每次磨削','同一工件','砂轮修整','传感器安装','安装位置','加速度传感器','空转','内径','外径','宽度','砂轮粒度','工件编号','径向力','测力','磨削力传感器']): print(i+1,l[:120])
t=TdmsFile.read('data/Vibration/3-01/Test_Data.tdms')
for c in t.groups()[0].channels():
 print(c.name,len(c),str(c.properties)[:260],np.std(c[:]))
