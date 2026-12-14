# Reuse identical model definitions without running full sweep.
from pathlib import Path
exec((Path(__file__).parent/'dynamics.py').read_text().split('\nrun(1,128')[0])
n,rpm=map(int,sys.argv[2:])
run(1,n,rpm)
pd.DataFrame(rows,columns='key h n rpm kg damping roundcase depth min_free_hz dynamic static drift residual open_fraction'.split()).drop(columns='key').to_csv(D/f'fine{rpm}_{n}.csv',index=False)
