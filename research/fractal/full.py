# ТОЧНИЙ сетап «Фракталу» від S15 в обидва боки. Час розтягнуто ×4: S15 = «1 хв»
import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,pickle,time,lad as LD,fractal as X
from multiprocessing import Pool
T0=1764547200-3600*0
SECS=[15,30,45,60,120,180,300,600,900,1800,3600,7200,14400]
X.STD={m//15 for m in SECS}
def one(s):
    t0=time.time();D,_=LD.load(s,'s15');t=D.index.values;ny=(pd.to_datetime(t,unit='s').tz_localize('UTC').tz_convert('America/New_York').tz_localize(None)+pd.Timedelta(hours=7));n=ny.values.astype('datetime64[s]').astype('int64');B={}
    base=n[0]//86400*86400
    for m in SECS:
        k=n//m;i=np.flatnonzero(np.r_[True,k[1:]!=k[:-1]]);j=np.r_[i[1:]-1,len(D)-1]
        B[m//15]=pd.DataFrame({'o':D.bo.values[i],'h':np.maximum.reduceat(D.bh.values,i),'l':np.minimum.reduceat(D.bl.values,i),'c':D.bc.values[j]},index=pd.Timestamp('2026-01-01')+pd.to_timedelta((k[i]*m-base)*4,unit='s'))
    r=X.signals(B,[1,2,3,4,8,12,20,40,60]);r['ts']=((r.now-pd.Timestamp('2026-01-01')).dt.total_seconds()/4+base).astype('int64')
    off=pd.Series(t,index=n);off=off[~off.index.duplicated()];ix=np.minimum(np.searchsorted(off.index.values,r.ts.values),len(off)-1);r['u']=off.values[ix];r['s']=s;r['f']=r.f*15
    return r[['s','f','sd','u','ts','e','sl','base','blk','sweep']],round(time.time()-t0)
if __name__=='__main__':
    with Pool(2) as p:
        R=[]
        for r,sec in p.imap_unordered(one,LD.Q.s.unique()): R.append(r);print(r.s.iloc[0],len(r),(r.blk==0).sum(),sec,flush=True)
    pd.concat(R).to_pickle('full_s15.pkl')
