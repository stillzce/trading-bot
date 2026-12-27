import sys;sys.path.insert(0,'/home/claude/wtf')
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
def inds(b):
    o,h,l,c=b.o,b.h,b.l,b.c;I={};em=lambda s,n:s.ewm(span=n,adjust=False).mean();rm=lambda s,n:s.ewm(alpha=1/n,adjust=False).mean();d=c.diff();tr=np.maximum(h-l,np.maximum((h-c.shift()).abs(),(l-c.shift()).abs()));at=rm(tr,14)
    rsi=lambda n:100*rm(d.clip(lower=0),n)/rm(d.abs(),n)-50;r14=rsi(14);I['RSI14']=r14;I['RSI2']=rsi(2);I['RSI14 зміна']=r14.diff(3)
    ll,hh=l.rolling(14).min(),h.rolling(14).max();k=(100*(c-ll)/(hh-ll)-50);I['Stochastic']=k.rolling(3).mean();I['Stoch K-D']=k.rolling(3).mean()-k.rolling(3).mean().rolling(3).mean()
    rl,rh=r14.rolling(14).min(),r14.rolling(14).max();I['StochRSI']=(100*(r14-rl)/(rh-rl)-50).rolling(3).mean()
    m=em(c,12)-em(c,26);sg=em(m,9);I['MACD']=m/at;I['MACD гістограма']=(m-sg)/at;I['MACD гіст. зміна']=(m-sg).diff()/at
    up,dn=h.diff(),-l.diff();pdm=rm(pd.Series(np.where((up>dn)&(up>0),up,0),b.index),14)/at;mdm=rm(pd.Series(np.where((dn>up)&(dn>0),dn,0),b.index),14)/at;I['DI+ − DI−']=pdm-mdm;dx=(pdm-mdm).abs()/(pdm+mdm);I['~ADX']=rm(dx,14)
    tp=(h+l+c)/3;I['CCI']=(tp-tp.rolling(20).mean())/(.015*(tp-tp.rolling(20).mean()).abs().rolling(20).mean())
    s=c.rolling(20).std();I['Bollinger %b']=(c-c.rolling(20).mean())/s;I['~Bollinger ширина']=s/s.rolling(100).mean()
    I['Donchian 20']=(c-l.rolling(20).min())/(h.rolling(20).max()-l.rolling(20).min())-.5;I['Donchian 55']=(c-l.rolling(55).min())/(h.rolling(55).max()-l.rolling(55).min())-.5
    I['~Choppiness']=np.log10(tr.rolling(14).sum()/(hh-ll))/np.log10(14)
    ten=(h.rolling(9).max()+l.rolling(9).min())/2;kij=(h.rolling(26).max()+l.rolling(26).min())/2;sa=((ten+kij)/2).shift(26);sb=((h.rolling(52).max()+l.rolling(52).min())/2).shift(26);I['Ichimoku хмара']=(c-(sa+sb)/2)/at;I['Tenkan−Kijun']=(ten-kij)/at
    I['Aroon']=pd.Series(h.rolling(26).apply(np.argmax,raw=True)-l.rolling(26).apply(np.argmin,raw=True),b.index)
    ts=em(em(d,25),13)/em(em(d.abs(),25),13);I['TSI']=ts;I['ROC10']=c.diff(10)/at;I['Awesome']=(((h+l)/2).rolling(5).mean()-((h+l)/2).rolling(34).mean())/at
    # Supertrend 10/3
    H2=((h+l)/2).values;A=(rm(tr,10)*3).values;C=c.values;n=len(C);ub,lb=H2+A,H2-A;st=np.ones(n);fu,fl=ub.copy(),lb.copy()
    for i in range(1,n):
        fu[i]=ub[i] if (ub[i]<fu[i-1] or C[i-1]>fu[i-1]) else fu[i-1];fl[i]=lb[i] if (lb[i]>fl[i-1] or C[i-1]<fl[i-1]) else fl[i-1];st[i]=1 if C[i]>fu[i-1] else -1 if C[i]<fl[i-1] else st[i-1]
    I['Supertrend']=pd.Series(np.where(st>0,(C-fl),(C-fu))/at.values,b.index)
    w=5;I['RSI дивергенція']=((l-l.rolling(30).min()).abs()<.3*at)*(r14-r14.rolling(30).min())-((h-h.rolling(30).max()).abs()<.3*at)*(r14.rolling(30).max()-r14)
    return I
A=pd.read_pickle('nctx.pkl');A=A[A.bars_from_low.notna()].sort_values('now').reset_index(drop=True)
def one(s):
    d,_=get(s);z=A[A.s==s];n=z.now.values.astype('datetime64[ns]');sd=z.sd.values;F={}
    for m in(5,15,60,240,1440):
        b=d if m==5 else X.res(d,m);b=b[['o','h','l','c']].astype(float);E=b.index.values.astype('datetime64[ns]')+np.timedelta64(m,'m');k=np.maximum(np.searchsorted(E,n,side='right')-1,0)
        for a,v in inds(b).items(): F[f'{a} {("M"+str(m)) if m<60 else "H1" if m==60 else "H4" if m==240 else "D"}']=v.values[k]*(1 if a[0]=='~' else sd)
    return pd.DataFrame(F,index=z.index).astype('float32')
if __name__=='__main__':
    with Pool(2) as p: pd.concat(p.map(one,list(A.s.unique()),chunksize=1)).sort_index().to_pickle('ind.pkl');print('ok')
