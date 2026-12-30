# WaveTrend старшого ТФ як база. Угоди на H1-барах, стоп за дном, R після витрат і свопів
from mods import *
from multiprocessing import Pool
import sys
ema=lambda x,n:pd.Series(x).ewm(span=n,adjust=False).mean().values
def wt(h,l,c):
    p=(h+l+c)/3;e=ema(p,14);d=ema(np.abs(p-e),14);return ema((p-e)/(.015*np.maximum(d,1e-12)),28)
def agg(d,hrs):   # d: H1 з ny; повертає бари + індекс останнього H1 у кожному
    n=d.ny.values.astype('datetime64[h]').astype('int64')
    if hrs==168: k=(n//24+3)//7   # тиждень з понеділка
    elif hrs==24: k=n//24
    else: k=n//hrs
    i=np.flatnonzero(np.r_[True,k[1:]!=k[:-1]]);j=np.r_[i[1:]-1,len(d)-1];h=np.maximum.reduceat(d.h.values,i);l=np.minimum.reduceat(d.l.values,i);c=d.c.values[j];return dict(o=d.o.values[i],h=h,l=l,c=c,j=j,w=wt(h,l,c))
def sigs(b,sd,Z=60,kind='exit',look=20):
    """k — бар ТФ, на закритті якого вхід; low — стоп за дном зони"""
    w=sd*b['w'];L=b['l'] if sd>0 else -b['h'];C=sd*b['c'];H=b['h'] if sd>0 else -b['l'];n=len(w);z=pd.Series(w).rolling(5,min_periods=1).min().values<=-Z
    if kind=='exit': k=np.flatnonzero((w[1:]>-Z)&(w[:-1]<=-Z))+1
    elif kind=='turn': k=np.flatnonzero((w[2:]>w[1:-1])&(w[1:-1]<=w[:-2])&(w[1:-1]<=-Z))+2
    elif kind=='fvg':   # тіло закрилось за найближчим FVG проти, WT був у зоні
        g=np.r_[False,False,L[:-2]>H[2:]];lv=pd.Series(np.where(g,np.r_[np.nan,np.nan,L[:-2]],np.nan)).ffill(limit=30).values;k=np.flatnonzero(z[1:]&(C[1:]>lv[1:])&(C[:-1]<=lv[:-1]))+1
    elif kind=='zero': k=np.flatnonzero((w[1:]>0)&(w[:-1]<=0))+1
    lo=pd.Series(L).rolling(look,min_periods=1).min().values;return k[k>80],lo
def trades(a):
    s,cfgs=a;d=M[s];o,h,l,c=(d[x].values for x in'ohlc');t=d.index.values.astype('datetime64[s]').astype('int64');yr=d.index.year.values;dc=RT[s];out=[]
    B={q:agg(d,q) for q in(1,4,12,24,168)}
    up={}
    for q in(4,24,168): w=B[q]['w'];x=np.searchsorted(B[q]['j'],np.arange(len(d)),side='right')-1;up[q]=np.where(x>=0,w[np.maximum(x,0)],0)   # останній ЗАКРИТИЙ бар
    c200=pd.Series(c).rolling(200*24,min_periods=2400).mean().values
    for cf in cfgs:
        q=cf['tf'];b=B[q]
        for sd in cf.get('side',(1,-1)):
            K,lo=sigs(b,sd,cf.get('Z',60),cf.get('kind','exit'),cf.get('look',20));x=sigs(b,-sd,cf.get('Zx',60),cf.get('xkind','exit'),20)[0];xh=b['j'][x];free=-1
            for k in K:
                j=b['j'][k]
                if j+2>=len(o) or j<=free: continue
                if cf.get('htf') and not sd*up[cf['htf']][j]>cf.get('hmin',0): continue
                if cf.get('htfz') and not sd*up[cf['htfz']][j]<cf.get('hmax',0): continue
                if cf.get('ma') and not sd*(c[j]-c200[j])>0: continue
                e=o[j+1];sl=lo[k]*sd;R=sd*(e-sl)
                if R/e<1e-4: continue
                m=min(j+1+cf.get('H',24*120),len(o)-1);xx=xh[np.searchsorted(xh,j+1):];xx=xx[0] if len(xx) else 10**9
                hh=(h if sd>0 else -l)[j+1:m+1];ll=(l if sd>0 else -h)[j+1:m+1];E=sd*e;S=np.full(len(hh),E-R)
                pk=np.maximum.accumulate(np.r_[E,hh[:-1]])
                if cf.get('be'): S=np.where(pk>=E+cf['be']*R,np.maximum(S,E),S)
                if cf.get('trail'): S=np.maximum(S,np.where(pk>=E+cf.get('ta',2)*R,E+(pk-E)*(1-cf['trail']),S))
                z=np.flatnonzero(ll<=S);z=z[0] if len(z) else 10**9;xr=xx-(j+1)
                if cf.get('T'):
                    y=np.flatnonzero(hh>=E+cf['T']*R);y=y[0] if len(y) else 10**9
                else: y=10**9
                f=min(z,xr,y,len(hh)-1);oo=sd*o[j+1+f]
                px=min(S[f],oo) if f==z else E+cf['T']*R if f==y else sd*c[j+1+f]
                nd=(t[j+1+f]-t[j+1])/86400;Y=int(yr[j]);r=(px-E)/R-dc*e/R-nd/365*(FL if sd>0 else FS)[s].iloc[min(np.searchsorted(FL.index.values,d.index.values[j]),len(FL)-1)]*e/R
                out.append((cf['n'],s,sd,t[j+1],t[j+1+f],Y,r,(pk[min(f+1,len(pk)-1)]-E)/R,R/e));free=j+1+f if cf.get('one',1) else -1
    return out
def run(cf):
    with Pool(2) as p: r=p.map(trades,[(s,cf) for s in ALL],chunksize=1)
    return pd.DataFrame([x for y in r for x in y],columns='n s sd t0 t1 y r pk sl'.split()).assign(g=lambda d:d.s.map(G))
def st(d):
    if len(d)<15: return f'n{len(d):4d}  —           '
    q=d.r.groupby([d.t0//(86400*7)]).sum();t=d.r.sum()/np.sqrt((q**2).sum());return f"n{len(d):4d} {d.r.mean():+.2f}R t{t:+.1f}"
def table(d,lock=True):
    for n,x in d.groupby('n',sort=False):
        print(f'{n:44s}',' | '.join(f"{g}: {st(x[(x.g==g)&(x.y<2018)])} / {st(x[(x.g==g)&x.y.between(2018,2021)])}"+('' if lock else ' / '+st(x[(x.g==g)&(x.y>=2022)])) for g in('idx','com','cry','fx')))
