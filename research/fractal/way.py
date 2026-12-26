# research only: інший СПОСІБ торгувати ті самі сетапи
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
Q=pd.read_pickle('htf.pkl');SS=list(Q.s.unique());I=10**9;m5=np.timedelta64(5,'m')
def one(s):
    d,co=get(s);T=d.index.values.astype('datetime64[ns]')+m5;O,H,L,C=(d[k].values for k in'ohlc');D=d.resample('1D').agg({'h':'max','l':'min'}).dropna();at=(D.h-D.l).rolling(14).mean().shift(1).reindex(d.index.normalize()).values;q=Q[Q.s==s];R=[]
    fi=lambda m:(lambda z:int(z[0]) if len(z) else I)(np.flatnonzero(m))
    def sim(j,p,r,sd,tg,k0=0):   # p, r у знаку sd; з бару j
        j1=min(j+1500,len(C));
        if j1-j<5: return [np.nan]*len(tg)
        u=((H[j:j1] if sd>0 else -L[j:j1])-p)/r;v=((L[j:j1] if sd>0 else -H[j:j1])-p)/r
        if k0: u=u.copy();u[0]=-9      # бар входу: тейк не зараховуємо, стоп зараховуємо
        st=fi(v<=-1);op=(sd*O[j:j1]-p)/r;ls=(min(-1,op[st]) if not(k0 and st==0) else -1) if st<I else (sd*C[j1-1]-p)/r
        return [t if fi(u>=t)<st else ls for t in tg]
    for x in q.itertuples():
        j=int(np.searchsorted(T,np.datetime64(x.now),side='right'));sd=x.sd;e=sd*x.e;r=e-sd*x.sl
        if j>len(C)-50 or r<=0: continue
        o=[s,x.f,x.now,sd,co*x.e/r];o+=sim(j,e,r,sd,(1,3))
        j1=min(j+1500,len(C));u=((H[j:j1] if sd>0 else -L[j:j1])-e)/r;v=((L[j:j1] if sd>0 else -H[j:j1])-e)/r
        for dp in(.25,.5,.75):
            t=fi(v<-dp-1e-9);g=min(fi(u>=1.5),x.f*24//5)
            if t<=g and t<I and t<len(u): rr=r*(1-dp);o+=sim(j+t,e-dp*r,rr,sd,(1,3),1)
            else: o+=[np.nan]*2
        st=fi(v<=-1)
        if st<I: p=-(min(e-r,sd*O[j+st]));o+=sim(j+st+1,p,r,-sd,(1,3)) if j+st+1<len(C)-10 else [np.nan]*2
        else: o+=[np.nan]*2
        A=at[j]
        for h in(1,4,12,24,72): jj=j+h*12-1;o.append((sd*C[jj]-e)/A if jj<len(C) else np.nan)
        R.append(o)
    return pd.DataFrame(R,columns=['s','f','now','sd','cs','b1','b3','l25_1','l25_3','l50_1','l50_3','l75_1','l75_3','rv1','rv3','t1','t4','t12','t24','t72'])
def tt(v,w): c=v.groupby(w).sum();return c.sum()/np.sqrt((c**2).sum())
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,SS,chunksize=1),ignore_index=True)
    q=q.sort_values('now').reset_index(drop=True);q['d']=q.now.dt.strftime('%y%m%d')
    P=[q.now<'2019',(q.now>='2019')&(q.now<'2023'),q.now>='2023']
    def row(t,v,cs=None,base=None,pr=1):
        k=v.notna();n=v-(cs if cs is not None else 0);print(f'{t:34s} n={k.sum():6d} брутто {v[k].mean():+.3f} (t {tt(v[k],q.d[k]):+.1f}) нетто {n[k].mean():+.3f} | брутто по періодах',[round(v[k&p].mean(),3) for p in P],'нетто',[round(n[k&p].mean(),3) for p in P])
    row('як зараз 1R',q.b1,q.cs);row('як зараз 3R',q.b3,q.cs)
    for dp,n in((.25,'l25'),(.5,'l50'),(.75,'l75')):
        for t in(1,3): row(f'лімітка на відкаті {dp:.0%}, ціль {t}R',q[f'{n}_{t}'],q.cs/(1-dp))
    for t in(1,3): row(f'переворот після стопа {t}R',q[f'rv{t}'],q.cs)
    for h in(1,4,12,24,72): row(f'вихід за {h} год, у денних ходах',q[f't{h}'])
    # ширина: скільки ІНШИХ ринків групи дали сигнал в той самий бік (ризик-он) за 2 год
    IX=['SPX','NAS','USA30IDXUSD','USSC2000IDXUSD','DAX','EUSIDXEUR','FRAIDXEUR','GBRIDXGBP','JP225','HKGIDXHKD','AUSIDXAUD'];US=['EURUSD','GBPUSD','AUDUSD','NZDUSD','XAU','XAGUSD','USDJPY']
    q['nb']=0;q['no']=0
    for G in(IX,US,['BTCUSD','ETHUSD'],['OIL','BRENTCMDUSD']):
        z=q[q.s.isin(G)];tn=z.now.values;S=z.s.values;dr=z.sd.values*np.where(S=='USDJPY',-1,1);lo=np.searchsorted(tn,tn-np.timedelta64(2,'h'));nb=[];no=[]
        hi=np.searchsorted(tn,tn,side='right')
        for i in range(len(z)): a=slice(lo[i],hi[i]);m=S[a]!=S[i];nb.append(len(set(S[a][m&(dr[a]==dr[i])])));no.append(len(set(S[a][m&(dr[a]!=dr[i])])))
        q.loc[z.index,'nb']=nb;q.loc[z.index,'no']=no
    print()
    for t,k in(('сам один',(q.nb==0)&(q.no==0)),('ще 1 ринок',q.nb==1),('ще 2',q.nb==2),('ще 3',q.nb==3),('ще 4+',q.nb>=4),('ще 6+',q.nb>=6),('є протилежні',q.no>0),('3+ за і 0 проти',(q.nb>=3)&(q.no==0))):
        row(t+' 1R',q.b1.where(k),q.cs);row(t+' 3R',q.b3.where(k),q.cs)
    k=(q.nb>=3)&(q.no==0)
    for sd in(1,-1): row(f'3+ за, {sd}',q.b3.where(k&(q.sd==sd)),q.cs)
    q.to_pickle('way.pkl')
