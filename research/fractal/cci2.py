import sys;sys.path.insert(0,'/home/claude/wtf')
src=open('rsi_wt.py').read().split('\nB={}')[0];exec(src)
import itertools
def sec(s):
    z=np.load(f'{s}_s15.npz');d=pd.DataFrame({k:z['b'+k] for k in'ohlc'},index=pd.to_datetime(z['t'],unit='s'));return d
B={}
for s in('EURUSD','AUDUSD','NAS100'):
    d=sec(s)
    for m in(15,30,45,60,180,300): B[s,m]=d if m==15 else d.resample(f'{m}s').agg(X.AG).dropna()
W={k:np.asarray(X.wt(b)) for k,b in B.items()}
sm=lambda x,m:x if m==1 else pd.Series(x).rolling(m,min_periods=1).mean().to_numpy()
hl=lambda b:((b.h+b.l+b.c)/3).to_numpy()
C=lambda b:b.c.to_numpy()
def cci(p,n):
    w=np.lib.stride_tricks.sliding_window_view(p,n);a=w.mean(1);d=np.abs(w-a[:,None]).mean(1);return np.r_[np.zeros(n-1),(p[n-1:]-a)/(.015*np.maximum(d,1e-9*p[n-1:]))]
def sc(V,keys,L):
    r=[0]*4;i=u=0
    for k in keys:
        v=V[k]
        for sd in(1,-1):
            a=sd*W[k][300:]>=60;b=sd*v[300:]>=L;x=hit(a,b);y=hit(b,a);r[0]+=x[0];r[1]+=x[1];r[2]+=y[0];r[3]+=y[1];i+=(a&b).sum();u+=(a|b).sum()
    return round(r[0]/r[1],3),round(1-r[2]/max(r[3],1),3),round(i/u,3)
S=[k for k in B if k[1] in(30,45)];A=list(B)
def lev(V,keys): return np.quantile(np.concatenate([np.abs(V[k][300:]) for k in keys]),1-np.mean(np.concatenate([np.abs(W[k][300:])>=60 for k in keys])))
for mt,g in(('EMA',em),('SMA',sm)):
    o=[]
    for n in(16,18,20,22,24,26,28,30,32):
        R={k:cci(C(B[k]),n) for k in S}
        for m in(12,14,16,18,20,22,24,28): V={k:g(R[k],m) for k in S};o.append((n,m)+sc(V,S,100))
    print(mt,sorted(o,key=lambda x:-x[-1])[:5])
