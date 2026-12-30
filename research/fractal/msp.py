# ПОРТФЕЛЬ: перші угоди + добори, нічні свопи, оцінка рахунку щогодини
import pickle,numpy as np,pandas as pd
from msr import pf
from msev import MK,policies,stops
IDX=['NAS100','US500','GER40'];SW={**{s:2.0e-4 for s in IDX},'XAUUSD':1.8e-4}
PX={'EURUSD':1.17,'GBPUSD':1.33,'XAUUSD':4000,'AUDUSD':.66,'NZDUSD':.58,'USDCAD':1.39}
import lad as LD
def tr(mode):
    out=[]
    for s in MK:
        rows,E=pickle.load(open(f'ms_{mode}_{s}.pkl','rb'));P=policies(mode);px=PX.get(s) or float(np.nanmedian(np.load(f'sec/{s}_s15.npz')['bc']))
        if s=='XAUUSD': px=float(np.nanmedian(np.load(f'sec/{s}_s15.npz')['bc']))
        com={'XAUUSD':.06}.get(s,0 if s in IDX else 5e-5)
        z=np.load(f'sec/{s}_s15.npz');sp=np.nanmedian(z['ac']-z['bc'])
        kb=E[P['База: S30 з 1R, M5 з 6R'](E)].groupby('tid').k.min()
        cnt={}
        for r in rows:
            R=(sp+com)/max(r['spr']+r['co'],1e-9)   # приблизний розмір 1R у ціні
            r['swR']=SW.get(s,1.0e-4)*px/R;r['kb']=kb.get(r['tid'],10**9)
            out.append(r)
    return sorted(out,key=lambda r:r['u'])
def hold(r,a=2,H=72,exitk=10**9,be=0.):
    n=len(r['c']);p=np.r_[0,r['p'][:-1]];S=np.where(p>=a,be,-1.);z=np.flatnonzero(r['l']<=S);k=z[0] if len(z) else 10**9;e=min(np.searchsorted(r['tt'],H*3600),n-1,exitk)
    kk=min(k,e);y=S[k] if k<=e else r['c'][e]
    t1=r['u']+r['tt'][kk];nt=t1//86400-r['u']//86400
    return y-r['co']-nt*r['swR'],kk
def book(T,sel):   # sel(r)->(вага, k виходу, результат R) або None
    L=[]
    for r in T:
        for w,(y,k) in sel(r): L.append((r['u'],r['u']+r['tt'][k],w,y,k,r))
    return L
def stats(L,lab):
    if not L: return
    y=np.array([a[3] for a in L]);w=np.array([a[2] for a in L]);t0=min(a[0] for a in L)//3600;t1=max(a[1] for a in L)//3600+2;eq=np.zeros(t1-t0+1)
    for u,x,wt,yy,k,r in L:
        h=np.arange(u//3600+1,x//3600+1)
        if len(h): j=np.searchsorted(r['tt'],h*3600-u,side='right')-1;eq[h-t0]+=wt*r['c'][np.maximum(j,0)]
        eq[max(x//3600+1,u//3600+1)-t0:]+=wt*yy
    pk=np.maximum.accumulate(np.maximum(eq,0));dd=(pk-eq).max();d=pd.Series(eq,index=(np.arange(t0,t1+1)//24));day0=d.groupby(level=0).first();dl=(day0-d.groupby(level=0).min()).max();m=pd.Series(w*y,index=pd.to_datetime([a[0] for a in L],unit='s').to_period('M')).groupby(level=0).sum()
    wk=pd.Series(w*y,index=[a[0]//604800 for a in L]).groupby(level=0).sum()
    print(f"{lab:58s} n{len(y):5d} сума {(w*y).sum():+6.1f}% PF{pf(w*y):.2f} WR{(y>0).mean():.0%} просадка {dd:5.1f}% день {dl:4.1f}% міс {' '.join(f'{v:+.0f}' for v in m)} тижнів+ {(wk>0).mean():.0%} без3 {np.sort(w*y)[:-3].sum():+.0f}")
    return L
if __name__=='__main__':
    for mode in('aut','dec'):
        T=tr(mode);print('\n=====',mode,len(T));K=lambda r:r['core']==1 and not r['knife'];A=lambda r:r['core']==0 and r['lp']>=0
        base=lambda r:hold(r,2,72,r['kb'])
        stats(book(T,lambda r:[(.5,base(r))] if K(r) else []),'1. Перші 0.5%: S30 з 1R, M5 з 6R, 0 після 2R')
        stats(book(T,lambda r:[(.25,base(r)),(.25,hold(r))] if K(r) else []),'2. Перші 0.5%: половина S30, половина тримаємо')
        for nm,f in(('усі добори',A),('жива у плюсі',lambda r:A(r) and r['lc']>0),('жива у плюсі, індекси+золото',lambda r:A(r) and r['lc']>0 and r['s'] in IDX+['XAUUSD']),('жива у плюсі, індекси',lambda r:A(r) and r['lc']>0 and r['s'] in IDX),('сироти',lambda r:r['core']==0 and r['lp']<0)):
            for a,H in((2,48),(2,72)): stats(book(T,lambda r:[(.25,hold(r,a,H))] if f(r) else []),f'3. Добори 0.25% [{nm}] тримати {H}г')
            stats(book(T,lambda r:[(.25,base(r))] if f(r) else []),f'   ті самі, вихід S30/M5')
        G=lambda r:A(r) and r['lc']>0 and r['s'] in IDX+['XAUUSD']
        stats(book(T,lambda r:[(.5,base(r))] if K(r) else [(.25,hold(r))] if G(r) else []),'4. РАЗОМ: перші 0.5% + добори 0.25%')
        stats(book(T,lambda r:[(.5,base(r))] if K(r) else [(.1,hold(r))] if G(r) else []),'5. РАЗОМ: перші 0.5% + добори 0.1%')
        stats(book(T,lambda r:[(.25,base(r)),(.25,hold(r))] if K(r) else [(.1,hold(r))] if G(r) else []),'6. РАЗОМ: половини + добори 0.1%')
