# НОГИ DXY (правила до розрахунку): нога = рух без відкату на X% від крайньої точки; напрям відомий лише після підтвердження
import numpy as np,pandas as pd,ms
from dxy import build,SG,pf
def h1(s): z=np.load(f'/home/claude/fxh1/{s}_h1.npz');t=z['t'];return pd.Series(z['c'],index=pd.to_datetime(t,unit='s' if t[-1]>1e9 else 'm'))
P={k:h1(k) for k in('EURUSD','USDJPY','GBPUSD','USDCAD','USDSEK','USDCHF')};x=pd.concat(P,axis=1).dropna()
F=50.14348112*x.EURUSD**-.576*x.USDJPY**.136*x.GBPUSD**-.119*x.USDCAD**.091*x.USDSEK**.042*x.USDCHF**.036
y=pd.read_csv('/home/claude/fxdata/daily_yf.csv',index_col=0,parse_dates=True)['DX-Y.NYB'].dropna();f=F[F.index.hour==20].copy();f.index=f.index.normalize();j=pd.concat([f,y],axis=1,keys=['f','y']).dropna().loc['2024':]
print('формула проти справжнього DXY: днів',len(j),j.index[-1].date(),'кореляція денних змін',round(j.f.pct_change().corr(j.y.pct_change()),3),'сер. різниця %',round(((j.f/j.y-1).abs().mean()*100),3))
s3=np.exp(-.576*np.log(x.EURUSD)-.119*np.log(x.GBPUSD)+.091*np.log(x.USDCAD));z=x.index>='2026-09-01';print('мій з 3 пар проти повної формули, годинні зміни вер–лис:',round(np.log(F[z]).diff().corr(np.log(s3[z]).diff()),3))
def zig(c,X):
    n=len(c);d=np.zeros(n,'i1');amp=np.zeros(n);age=np.zeros(n,'i4');dr=0;hi=lo=c[0];hj=lj=0;st=c[0];sj=0
    for i in range(n):
        v=c[i]
        if v>hi: hi=v;hj=i
        if v<lo: lo=v;lj=i
        if dr>=0 and v<=hi*(1-X): dr=-1;st=hi;sj=hj;lo=v;lj=i
        elif dr<=0 and v>=lo*(1+X): dr=1;st=lo;sj=lj;hi=v;hj=i
        d[i]=dr;amp[i]=abs(v/st-1);age[i]=i-sj
        if dr>0: lo=min(lo,v) if False else lo
        if dr==1: lo=v if v<lo else lo
    return d,amp,age
T=pd.read_pickle('three.pkl');T=T[T.b.notna()&T.s.isin(SG)]
def st(q):
    y=q.b.values
    if len(y)<8: return f'n{len(y):4d}'.ljust(36)
    w=pd.Series(y).groupby((q.u//86400).values).sum();return f'n{len(y):4d} {y.mean():+.2f}R PF{pf(y):.2f} WR{(y>0).mean():.0%} t{y.sum()/np.sqrt((w**2).sum()):+.1f}'.ljust(36)
def zz(c,X):
    # простий причинний зигзаг
    n=len(c);d=np.zeros(n,int);a=np.zeros(n);g=np.zeros(n,int);dr=1;ext=c[0];ej=0;st=c[0];sj=0
    for i in range(n):
        v=c[i]
        if dr*(v-ext)>0: ext=v;ej=i
        elif dr*(ext-v)>=X*ext: dr=-dr;st=ext;sj=ej;ext=v;ej=i
        d[i]=dr;a[i]=abs(ext/st-1);g[i]=i-sj
    return d,a,g
for mode in('dec','aut'):
    D=build(mode);k=D.index.values//300;m=np.flatnonzero(np.r_[k[1:]!=k[:-1],True]);c=D.bc.values[m];e=(k[m]+1)*300;q=T[T['mode']==mode].copy();q['need']=q.sd*q.s.map(SG);i=np.searchsorted(e,q.u.values,side='right')-1
    print('\n',mode)
    for X,nm in((.0008,'мала 0.08%'),(.0015,'середня 0.15%'),(.003,'велика 0.3%'),(.006,'дуже велика 0.6%')):
        d,a,g=zz(c,X);q['w']=d[i]*q.need;q['a']=a[i]/X
        for lab,sel in(('валюти',q.s!='XAUUSD'),('євро',q.s=='EURUSD'),('золото',q.s=='XAUUSD')): print(f'{nm:18s}{lab:7s} за ногою',st(q[sel&(q.w>0)]),'| проти ноги',st(q[sel&(q.w<0)]))
        v=q.s!='XAUUSD';print(f'{"":18s}валюти: за, нога молода',st(q[v&(q.w>0)&(q.a<2)]),'| проти, нога довга',st(q[v&(q.w<0)&(q.a>=3)]))
