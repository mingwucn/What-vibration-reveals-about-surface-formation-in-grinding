from pathlib import Path
import pymupdf,openpyxl,zipfile
from nptdms import TdmsFile
from collections import Counter
p=Path("data/parameters.xlsx")
print(zipfile.ZipFile(p).namelist())
for w in openpyxl.load_workbook(p):
 print(w.title,w.sheet_state,w.max_row,w.max_column)
 print(list(w.values)[:18])
 print('comments',[(c.coordinate,c.comment.text[:100]) for row in w for c in row if c.comment][:5])
d=pymupdf.open(next(Path("data").glob('*.pdf')))
for i in [63,64,65]:
 print(i+1,d[i].get_text()[:1450])
print('attachments',d.embfile_names())
meta=Counter()
for f in Path("data/Vibration").glob("*/Test_Data.tdms"):
 t=TdmsFile.read_metadata(f)
 meta[(tuple(t.properties),tuple((g.name,tuple(g.properties),tuple((c.name,tuple(c.properties)) for c in g.channels())) for g in t.groups()))]+=1
print(meta.most_common(2))
