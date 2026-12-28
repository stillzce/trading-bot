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
sma=sm
def st(b,n):
    h=b.h.rolling(n,min_periods=1).max();l=b.l.rolling(n,min_periods=1).min();return (100*(b.c-l)/(h-l).replace(0,np.nan)).fillna(50).to_numpy()-50
o=[]
for n in(14,20,28,34,40,50,60,80,100):
    R={k:st(B[k],n) for k in S}
    for a in(1,3,5,9,14,20):
        P={k:sma(R[k],a) for k in S}
        for d in(1,3,5,9,14,20):
            if a*d>200: continue
            V={k:sma(P[k],d) for k in S};L=lev(V,S);o.append((n,a,d,round(50+L,1))+sc(V,S,L)+sc(V,S,30))
q=pd.DataFrame(o,columns='n k d L f x iou f80 x80 iou80'.split());print(q.sort_values('iou',ascending=False).head(6).to_string());print(q.sort_values('iou80',ascending=False).head(8).to_string())
# MACD-type normalised not possible (no fixed zones). RSI all sources
SRC=dict(close=C,hlc3=hl,hl2=lambda b:((b.h+b.l)/2).to_numpy(),ohlc4=lambda b:((b.o+b.h+b.l+b.c)/4).to_numpy())
o=[]
for s,f in SRC.items():
    for n in range(8,20):
        R={k:rsi(f(B[k]),n)-50 for k in S}
        for mt,g in(('EMA',em),('SMA',sm)):
            for m in range(2,12): V={k:g(R[k],m) for k in S};o.append((s,n,mt,m)+sc(V,S,20))
q=pd.DataFrame(o,columns='src n ma m f x iou'.split())
for s in SRC: print(q[q.src==s].sort_values('iou',ascending=False).head(3).to_string(header=False))
