import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
import volx;from volx import BD,CO,glob,X
from multiprocessing import Pool
Q=pd.read_pickle('volx.pkl');m5=np.timedelta64(5,'m');I=10**9
def one(s):
    d=pd.concat([pd.read_csv(f,usecols=['time','open','high','low','close','volume']) for y in range(2007,2021) for f in glob.glob(f'{BD}{s}/{y}/*.csv')]);d.index=pd.to_datetime(d.time);d=d.drop(columns='time');d.columns=['o','h','l','c','v']
    d.index=d.index.tz_localize('UTC').tz_convert('America/New_York').tz_localize(None)+pd.Timedelta(hours=7);d=d[~d.index.duplicated()].sort_index();d=d[d.index.dayofweek<5];t=d.index.values.astype('datetime64[ns]')+np.timedelta64(1,'m')
    O,H,L,C,V=(d[k].values for k in'ohlcv');s1=np.sign(C-O);dc=np.sign(np.r_[0,np.diff(C)]);cu=np.r_[0,np.cumsum(s1)];cd=np.r_[0,np.cumsum(dc*V)];cn=np.r_[0,np.cumsum(V)];cs1=np.r_[0,np.cumsum(s1*V)]
    q=Q[Q.s==s];R=[]
    def sim(j,e,sl,sd):
        r=sd*(e-sl);n=min(j+10000,len(C))
        if r<=0 or n-j<50:return [np.nan]*3
        u=((H[j:n] if sd>0 else -L[j:n])-sd*e)/r;v=((L[j:n] if sd>0 else -H[j:n])-sd*e)/r;st=np.flatnonzero(v<=-1);st=st[0] if len(st) else I;g=[]
        for k in(1,3): w=np.flatnonzero(u>=k);w=w[0] if len(w) else I;g.append(k if w<st else -1. if st<I else sd*(C[n-1]-e)/r)
        return g+[r]
    for x in q.itertuples():
        n0=np.datetime64(x.now);j=int(np.searchsorted(t,n0,side='right'));a=int(np.searchsorted(t,n0-np.timedelta64(x.f,'m'),side='right'));sd=x.sd
        if j-a<2: R.append([np.nan]*13);continue
        nb=j-a;body=sd*(C[j-1]-O[a]);rg=max(H[a:j].max()-L[a:j].min(),1e-12);tr=np.abs(np.diff(C[a:j])).sum()+abs(C[a]-O[a])
        gap=sd*(O[a+1:j]-C[a:j-1]).sum()/rg      # скільки ходу зробили "дірки" між хвилинками
        last=sd*(C[j-1]-C[max(j-2,a)])/rg
        o=[nb/x.f,sd*(cu[j]-cu[a])/nb,sd*(cd[j]-cd[a])/max(cn[j]-cn[a],1),gap,last,body/max(tr,1e-12)]
        o+=sim(j,x.e,x.sl,sd)[:2]                       # як було, на M1
        o+=sim(j+1,O[j] if j<len(O) else np.nan,x.sl,sd)[:2] if j+1<len(O) else [np.nan]*2 # відкриття наступної хвилини
        k=int(np.searchsorted(t,n0+np.timedelta64(5,'m'),side='right'));o+=sim(k,C[k-1],x.sl,sd)      # на 5 хв пізніше
        R.append(o)
    return pd.DataFrame(R,index=q.index,columns='повнота частка_хв дельта_тік дірки остання_хв ефект a1 a3 n1 n3 l1 l3 lr'.split())
def tt(v,w): c=v.groupby(w).sum();return c.sum()/np.sqrt((c**2).sum())
if __name__=='__main__':
    with Pool(2) as p: Z=pd.concat(p.map(one,list(CO),chunksize=1))
    q=Q.join(Z);q.to_pickle('dz.pkl');q['d']=q.now.dt.strftime('%y%m%d');A=q.now<'2014'
    def row(t,k,cols=('r1','a1','n1','l1')):
        print(f'{t:44s} n={int(k.sum()):6d}',' | '.join(f'{c}: до14 {(q[c][k&A]>=1).mean():.1%} / 14-20 {(q[c][k&~A]>=1).mean():.1%}' for c in cols))
    al=q.a1.notna()&q.n1.notna()&q.l1.notna();row('усі',al)
    for c in('дельта_закріп','частка_хв','дельта_тік','дірки','остання_хв','ефект','повнота'):
        e=q[c][A&al].quantile([.1,.9]).values;row(c+' низ10',al&(q[c]<=e[0]));row(c+' верх10',al&(q[c]>=e[1]))
    lo=al&(q['дельта_закріп']<=q['дельта_закріп'][A].quantile(.1));hi=al&(q['дельта_закріп']>=q['дельта_закріп'][A].quantile(.9))
    print()
    for a,b in((0,.1),(.1,.2),(.2,.4),(.4,9)): m=(q['стоп']>a)&(q['стоп']<=b);row(f'стоп {a}-{b}: низ',lo&m);row(f'стоп {a}-{b}: верх',hi&m)
    for f in(5,10,15,30,60): row(f'M{f} низ',lo&(q.f==f));row(f'M{f} верх',hi&(q.f==f))
    full=q['повнота']>=.9;row('ліквідно (≥90% хвилин) низ',lo&full);row('ліквідно верх',hi&full);row('ліквідно усі',al&full)
    for nm,k in(('низ',lo),('верх',hi)):
        for ch in(.05,.1): x=q[k&(q.cs<=ch)];print(nm,'спред<=',ch,len(x),'нетто1R',round((x.n1-x.cs).mean(),3),'нетто3R',round((x.n3-x.cs).mean(),3),'пізніше',round((x.l1-x.cs).mean(),3),round((x.l3-x.cs).mean(),3))
    print(q[lo].groupby('s').agg(n=('n1','size'),h=('n1',lambda v:(v>=1).mean()),hl=('l1',lambda v:(v>=1).mean()),g=('дірки','mean')).round(2).T.to_string());print('дірки: низ',q['дірки'][lo].mean().round(3),'верх',q['дірки'][hi].mean().round(3))
