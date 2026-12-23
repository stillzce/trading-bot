from ladder import *
from month import lm
from multiprocessing import Pool
EN=[1,3,5,7,10,15,20,30,45,60,120,240]
def go(s):
    d=lm(s);B={m:(d if m==1 else X.res(d,m)) for m in ALL};r=cand(B,EN);r['s']=s;return r
if __name__=='__main__':
    with Pool(2) as p: r=pd.concat(p.map(go,['EURUSD','GBPUSD','XAUUSD'],chunksize=1),ignore_index=True)
    r.to_pickle('lad.pkl');print(r.groupby(['s','f']).size().unstack().to_string())
