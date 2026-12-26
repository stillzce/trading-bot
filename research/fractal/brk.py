import sys;sys.path.insert(0,'/home/claude/wtf')
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
Q=pd.read_pickle('nctx.pkl');SS=list(Q.s.unique());I=10**9;m5=np.timedelta64(5,'m')
EXTRA=pd.read_pickle('dayup4.pkl') if 0 else None
def one(s):
    d,co=get(s);T=d.index.values.astype('datetime64[ns]')+m5;O,H,L,C=(d[k].values for k in'ohlc');D=d.resample('1D').agg({'h':'max','l':'min','c':'last'}).dropna();A=(D.h-D.l).rolling(14).mean().shift(1).reindex(d.index.normalize()).values
    sma=D.c.rolling(50).mean().shift(1).reindex(d.index.normalize()).values;fi=lambda m:(lambda z:int(z[0]) if len(z) else I)(np.flatnonzero(m))
    q=Q[Q.s==s][['s','f','now','sd','e','sl','peak','failed_n']]
    # старші сетапи H2-D тим самим рушієм
    B={m:X.res(d,m) for m in(60,120,240,480,720,1440)};r=X.signals(B,[120,240,480]);r=r[r.blk==0][['f','now','sd','e','sl']].assign(s=s,failed_n=np.nan);q=pd.concat([q,r]);R=[]
    for x in q.itertuples():
        j=int(np.searchsorted(T,np.datetime64(x.now),side='right'));sd=x.sd;e=sd*x.e;r=e-sd*x.sl;hz=min(x.f*60//5,len(C)-j-60)
        if r<=0 or hz<20: continue
        LO=(L if sd>0 else -H);st=fi(LO[j:j+hz]<=e-r)
        if st==I: continue
        k=j+st;pk=((H if sd>0 else -L)[j:k+1].max()-e)/r
        t=-sd;
        # підтвердження: закриття свічки ТФ сетапу за стопом (межа ТФ), а не лише тінь
        nb=max(x.f//5,1);end=np.datetime64(d.index[k].normalize())+np.timedelta64(int(((d.index[k]-d.index[k].normalize()).seconds//60)//x.f+1)*x.f,'m');kc=int(np.searchsorted(T,end,side='right'))-1
        out=[]
        for k1 in(k,kc):
            p=t*C[k1];ok=p>t*x.sl;rr=p-t*x.e  # стоп на місці старого входу
            if k1+30>len(C) or not ok or rr<=0: out+=[np.nan]*6;continue
            a=k1+1;b=min(a+max(x.f*60//5,1440),len(C));u=((H[a:b] if t>0 else -L[a:b])-p)/rr;v=((L[a:b] if t>0 else -H[a:b])-p)/rr;z=fi(v<=-1);op=(t*O[a:b]-p)/rr;ls=min(-1,op[z]) if z<I else (t*C[b-1]-p)/rr;cs=co*x.e/rr;sw=1.4e-4*1.4*x.e/rr/288
            for tg in(1,3,5,10): w=fi(u>=tg);g=(tg if w<z else ls);out.append(g)
            out.append(cs+sw*min(z,fi(u>=3),b-a));out.append(rr/A[k1])
        R.append((s,x.f,pd.Timestamp(T[k]),t,pk,st/nb,x.failed_n,t*(C[k]-sma[k])/A[k],t*(C[k]-C[max(k-1440,0)])/A[k],pd.Timestamp(T[k]).hour,*out))
    return pd.DataFrame(R,columns='s f now sd pk age failed tr50 mom hr a1 a3 a5 a10 ac ar c1 c3 c5 c10 cc cr'.split())
def tt(v,w): c=v.groupby(w).sum();return c.sum()/np.sqrt((c**2).sum())
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,SS,chunksize=1),ignore_index=True)
    q['w']=q.now.dt.strftime('%G%V');q.to_pickle('brk.pkl');P=[q.now<'2019',(q.now>='2019')&(q.now<'2023'),q.now>='2023']
    def row(t,k,m='c'):
        z=q[k&q[m+'3'].notna()];n=z[m+'3']-z[m+'c'];b=z[m+'3']
        if len(z)<200: print(t,len(z));return
        print(f'{t:36s} n={len(z):6d} 1R {(z[m+"1"]>.99).mean():.1%} брутто 3R {b.mean():+.3f} (t {tt(b,z.w):+.1f}) 10R {z[m+"10"].mean():+.3f} нетто 3R {n.mean():+.3f} (t {tt(n,z.w):+.1f}) 10R {(z[m+"10"]-z[m+"c"]).mean():+.3f} | брутто',[round(b[p.reindex(z.index)].mean(),3) for p in P],'нетто',[round(n[p.reindex(z.index)].mean(),3) for p in P])
    al=q.sd!=0;row('усі, вхід на закритті M5',al,'a');row('усі, закріп ТФ за стопом',al)
    for f in sorted(q.f.unique()): row(f'  вхід M{f}',q.f==f)
    G={'індекси':['SPX','NAS','USA30IDXUSD','USSC2000IDXUSD','DAX','EUSIDXEUR','FRAIDXEUR','GBRIDXGBP','JP225','HKGIDXHKD','AUSIDXAUD'],'форекс':['EURUSD','GBPUSD','AUDUSD','NZDUSD','USDJPY'],'крипта':['BTCUSD','ETHUSD'],'сировина':['XAU','XAGUSD','OIL','BRENTCMDUSD','COPPERCMDUSD']}
    for n,g in G.items(): row(n,q.s.isin(g));row(n+' H1+',q.s.isin(g)&(q.f>=60))
    row('за трендом 50д',q.tr50>0);row('за трендом H1+',(q.tr50>0)&(q.f>=60));row('проти тренду H1+',(q.tr50<0)&(q.f>=60));row('за рухом 5 днів',q.mom>1);row('рух 5 днів малий',q.mom.abs()<.5)
    row('одразу зламався (<3 св)',q.age<3);row('пройшов 1R і зламався',q.pk>=1);row('не пройшов 0.3R',q.pk<.3);row('другий злам підряд+',q.failed>=1);row('третій+',q.failed>=2)
    for a,b in((0,9),(9,15),(15,18),(18,24)): row(f'година {a}-{b}',q.hr.between(a,b-1))
    row('лонг H1+',(q.sd>0)&(q.f>=60));row('шорт H1+',(q.sd<0)&(q.f>=60))
    z=q[q.c3.notna()&(q.f>=60)];g=(z.c3-z.cc).groupby(z.s).agg(['size','mean']).round(3);print(g.T.to_string());print('плюс',(g['mean']>0).sum(),'з',len(g));print((z.c3-z.cc).groupby(z.now.dt.year).agg(['size','mean']).round(2).T.to_string())
