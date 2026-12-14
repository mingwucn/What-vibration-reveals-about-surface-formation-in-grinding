from pathlib import Path
import numpy as np,pandas as pd,sys,hashlib,io
from nptdms import TdmsFile
from scipy.signal import butter,sosfiltfilt
from multiprocessing import Pool
D=Path(sys.argv[1])
sos=butter(6,[5000,10000],fs=51200,btype='bandpass',output='sos')
def one(row):
 key,h=row
 raw=Path(f'data/Vibration/{key}/Test_Data.tdms').read_bytes()
 assert hashlib.sha256(raw).hexdigest()==h
 c=TdmsFile.read(io.BytesIO(raw)).groups()[0]['Z轴振动']
 start=(len(c)-409600)//2
 x=c[start:start+409600]
 return np.sqrt((sosfiltfilt(sos,x)**2).reshape(800,512).mean(1))
with Pool(5) as pool:
 y=pool.map(one,pd.read_csv(D/'cohort.csv')[['pass_key','sha256']].values)
np.save(D/'band.npy',y)
