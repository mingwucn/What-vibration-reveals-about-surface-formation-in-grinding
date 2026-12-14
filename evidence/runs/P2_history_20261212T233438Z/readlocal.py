from pathlib import Path
import pymupdf
with pymupdf.open(next(Path('data').glob('*.pdf'))) as p:
 for i in [26,27,30,31,65,66]:
  t=''.join(p[i-1].get_text().split())
  print(i,t[-550:] if i==26 else t[:730])
