import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,time,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
def asof(t,mt,v): i=np.searchsorted(mt,t,side='right')-1;r=np.where(i>=0,v[np.maximum(i,0)],np.nan);return r
def one(s):
    T0=time.time();z=np.load(f'flow/{s}.npz');ix=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True))
    q=pd.DataFrame({k:z[k].astype(float) for k in('o','h','l','c','v','n','b')},index=ix);q['u']=z['t'];q=q[~q.index.duplicated()].sort_index();q=q[q.index.dayofweek<5];q=q[q.o>0]
    d=q[list('ohlc')];B={m:X.res(d,m) if m>1 else d for m in X.CHECK};E=[m for m in X.ENTRY if m in B]
    r=X.signals(B,E);r=r[(r.blk==0)&~r.sweep.astype(bool)].sort_values(['now','f'],ascending=[True,False])
    h,l,c=(q[k].values for k in'hlc');v,b,n=(q[k].values for k in'vbn');u=q.u.values;N=len(q);end=(q.index+pd.Timedelta(minutes=1)).values
    dl=2*b-v;cs=lambda a:np.r_[0,np.cumsum(a)];CD,CV,CN=cs(dl),cs(v),cs(n);S=lambda C,a,e:C[e]-C[max(a,0)]
    tv=pd.Series(v).rolling(1440,min_periods=300).mean().shift(1).values;tn=pd.Series(v/np.maximum(n,1)).rolling(1440,min_periods=300).mean().shift(1).values
    vol=pd.Series(np.abs(np.diff(np.log(c),prepend=np.log(c[0])))).rolling(1440,min_periods=300).mean().shift(1).values
    M={}
    if 'mt' in z:
        o=np.argsort(z['mt'],kind='stable');mt=z['mt'][o]+300;M={k:z['m_'+k][o].astype(float) for k in('oi','topacc','toppos','crowd','taker')}
    dt=z['dt'] if 'dt' in z else None;dk=[k for k in z.files if k.startswith('d_')] if dt is not None else [];Dp={k:z[k].astype(float) for k in dk}
    last={};out=[]
    for x in r.itertuples():
        j=int(np.searchsorted(end,np.datetime64(x.now),side='right'))      # перша хвилинка після входу
        if j<3000 or j>=N-60 or not tv[j-1]>0: continue
        sd=x.sd;R=abs(x.e-x.sl)
        if R/x.e<2e-4: continue
        L=last.setdefault(sd,[]);t=u[j-1]+60
        if any(t-tt<172800 and abs(a-x.sl)<.25*R for a,tt in L[-40:]): continue
        L.append((x.sl,t))
        W=min(max(int(x.base)*30,40),2500);seg=l[j-W:j] if sd>0 else -h[j-W:j];k=j-W+int(np.argmin(seg))   # хвилинка дна/вершини
        up,dn=(h[j:j+20000]-x.e,l[j:j+20000]-x.e) if sd>0 else (x.e-l[j:j+20000],x.e-h[j:j+20000])
        st=np.flatnonzero(dn<=-R);st=st[0] if len(st) else len(up);pk=max(up[:st].max(),0)/R if st else 0.
        f=dict(s=s,t=t,f=x.f,base=x.base,sd=sd,R=R/x.e,pk=pk,open=st==len(up),near=min(x.near,20),dur=j-k)
        for w in(5,15,60,240):
            a=k+1-w;V=S(CV,a,k+1);f[f'dleg{w}']=sd*S(CD,a,k+1)/max(V,1);f[f'vleg{w}']=np.log(max(V,1)/w/tv[j-1])
            mv=-sd*(c[k]-c[a-1])/c[k]/(vol[j-1]*w**.5);f[f'eff{w}']=mv/(1e-3+abs(S(CD,a,k+1))/w/tv[j-1]) if w>5 else mv
        f['dbot']=sd*S(CD,k-1,k+2)/max(S(CV,k-1,min(k+2,j)),1) if k+2<=j else np.nan;f['vbot']=np.log(max(S(CV,k-1,min(k+2,j)),1)/3/tv[j-1])
        f['size']=np.log(max(S(CV,k-1,min(k+2,j)),1)/max(S(CN,k-1,min(k+2,j)),1)/tn[j-1])
        V=S(CV,k+1,j);f['drev']=sd*S(CD,k+1,j)/max(V,1) if j>k+1 else 0;f['vrev']=np.log(max(V,1)/max(j-k-1,1)/tv[j-1]);f['revpow']=sd*S(CD,k+1,j)/tv[j-1]/max(j-k,1)
        f['dlast']=sd*S(CD,j-3,j)/max(S(CV,j-3,j),1)
        # дивергенція: попереднє дно за вікно до ноги, і чи нижча там накопичена дельта
        a=max(k-6*W,0);b_=k-max(W//6,10)
        if b_-a>30: g=l[a:b_] if sd>0 else -h[a:b_];p=a+int(np.argmin(g));f['cvddiv']=sd*(CD[k+1]-CD[p+1])/max(S(CV,p,k+1),1);f['newlow']=float(sd*(c[k]-c[p])<0)
        for nm,A in M.items():
            y=asof(np.array([t,t-1800,t-3600*2,t-86400,u[k]-1800,u[k]+60]),mt,A)
            if nm=='oi': f.update(oi30=np.log(y[0]/y[1]),oi120=np.log(y[0]/y[2]),oiday=np.log(y[0]/y[3]),oileg=np.log(y[5]/y[4]),oirev=np.log(y[0]/y[5]))
            else: f[nm]=np.log(y[0])*sd;f[nm+'d']=np.log(y[0]/y[3])*sd
        for a_ in('0.2','1'):
            if f'd_{a_}' in Dp and f'd_-{a_}' in Dp:
                y=asof(np.array([t,u[k]]),dt,Dp[f'd_-{a_}']);w_=asof(np.array([t,u[k]]),dt,Dp[f'd_{a_}']);f['bk'+a_]=sd*np.log(y[0]/w_[0]);f['bkb'+a_]=sd*np.log(y[1]/w_[1])
        out.append(f)
    o=pd.DataFrame(out).replace([np.inf,-np.inf],np.nan);print(s,len(r),len(o),'≥1R',round((o.pk>=1).mean(),3),'≥5R',round((o.pk>=5).mean(),3),round(time.time()-T0),'c',flush=True);return o
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,['BTC','ETH','SOL','XAU','XAG','QQQ','SPY','CL','NVDA'],chunksize=1),ignore_index=True)
    q.to_pickle('flow1.pkl');print(q.shape);print(q.isna().mean().sort_values().tail(8))
