import sys;sys.path.insert(0,'/home/claude/wtf')
import numpy as np,pandas as pd,fractal as X
from month import lm
from scipy.signal import lfilter
def rma(x,n):
    a=1/n;return lfilter([a],[1,a-1],x)
def em(x,n):
    a=2/(n+1);return lfilter([a],[1,a-1],x,zi=[(1-a)*x[0]])[0]
def rsi(p,n):
    d=np.diff(p,prepend=p[0]);u=rma(np.maximum(d,0),n);v=rma(np.maximum(-d,0),n);return 100*u/np.maximum(u+v,1e-15)
def rci(p,n):
    w=np.lib.stride_tricks.sliding_window_view(p,n);r=w.argsort(1,kind='stable').argsort(1);t=np.arange(n)
    q=((r-t)**2).sum(1)*6./(n*(n*n-1));return np.r_[np.zeros(n-1),100*(1-q)]
def ep(z):
    s=np.flatnonzero(z&~np.r_[False,z[:-1]]);e=np.flatnonzero(z&~np.r_[z[1:],False]);return s,e
def hit(a,b,k=3):
    s,e=ep(a);c=np.r_[0,np.cumsum(b)];n=len(b);return ((c[np.minimum(e+1+k,n)]-c[np.maximum(s-k,0)])>0).sum(),len(s)
B={}
for s in('EURUSD','GBPUSD','XAUUSD'):
    try:d=lm(s)
    except Exception: d=lm('XAU')
    for m in(1,3,5,15,60): B[s,m]=X.res(d,m) if m>1 else d
W={k:np.asarray(X.wt(b)) for k,b in B.items()}
print({k:len(v) for k,v in W.items()})
frac=np.mean([np.mean(np.abs(w[300:])>=60) for w in W.values()]);print('share in zone',frac)
def ev(f,keys):
    V={k:f(B[k]) for k in keys};cor=np.mean([np.corrcoef(V[k][300:],W[k][300:])[0,1] for k in keys])
    # one common level L (distance from mid) chosen so total zone time equals WT's
    al=np.concatenate([np.abs(V[k][300:]) for k in keys]);aw=np.concatenate([np.abs(W[k][300:]) for k in keys]);L=np.quantile(al,1-np.mean(aw>=60))
    r=[0]*4;io=[0,0]
    for k in keys:
        for sd in(1,-1):
            a=sd*W[k][300:]>=60;b=sd*V[k][300:]>=L;x=hit(a,b);y=hit(b,a);r[0]+=x[0];r[1]+=x[1];r[2]+=y[0];r[3]+=y[1];io[0]+=(a&b).sum();io[1]+=(a|b).sum()
    return cor,L,r[0]/r[1],1-r[2]/r[3],io[0]/io[1],r[1],r[3]
hl=lambda b:((b.h+b.l+b.c)/3).to_numpy()
K=[k for k in B if k[1] in(3,15,60)]
sm=lambda x,m:pd.Series(x).rolling(m,min_periods=1).mean().to_numpy()
C=lambda b:b.c.to_numpy()
def fx(f,L):
    r=[0]*4;i=u=0
    for k in K:
        v=f(B[k])
        for sd in(1,-1):
            a=sd*W[k][300:]>=60;b=sd*v[300:]>=L;x=hit(a,b);y=hit(b,a);r[0]+=x[0];r[1]+=x[1];r[2]+=y[0];r[3]+=y[1];i+=(a&b).sum();u+=(a|b).sum()
    return r[0]/r[1],1-r[2]/r[3],i/u
o=[]
for sn,src in(('close',C),('hlc3',hl)):
  for n in range(8,21):
    R={k:rsi(src(B[k]),n)-50 for k in K}
    for mt,g in(('EMA',em),('SMA',sm)):
      for m in(1,3,5,7,9,12,14):
        V={id(B[k]):g(R[k],m) for k in K}
        o.append((sn,n,mt,m)+fx(lambda b:V[id(b)],20))
q=pd.DataFrame(o,columns='src n ma m found extra iou'.split()).round(3)
for s in('close','hlc3'):
  for t in('EMA','SMA'): print(q[(q.src==s)&(q.ma==t)].sort_values('iou',ascending=False).head(4).to_string(header=False))
print('raw',q[(q.m==1)&(q.ma=='EMA')].sort_values('iou',ascending=False).head(3).to_string(header=False));print(q[(q.n==20)&(q.m==5)].to_string(header=False))
