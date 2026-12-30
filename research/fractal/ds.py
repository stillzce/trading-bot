import pandas as pd,numpy as np,itertools,warnings;warnings.filterwarnings('ignore')
q=pd.read_pickle('d720.pkl');q['near']=q.near.clip(upper=20);days=np.array(sorted(q.day.unique()));dy=q.day.values
C={'лонг':q.sd>0,'шорт':q.sd<0,'валюта':q.s.str.len().eq(6)&~q.s.isin(['NAS100','XAUUSD']),'індекси':q.s.isin(['NAS100','US500','GER40']),'09–15':q.hour.between(9,14),'15–18':q.hour.between(15,17),'18+':q.hour>=18,'ніч':q.hour<9,'вхід M1':q.f==1,'вхід M2–M5':q.f.between(2,5),'вхід M6+':q.f>5,'база = вхід':q.base==q.f,'база старша':q.base>q.f,'знято вчорашній екстремум':q.pd_sw==1,'0 FVG M15':q.n15==0,'0 FVG M5':q.n5==0,'є невдала спроба':q.fail>=1,'перша спроба':q.fail==0,'сусіди за нас':q.breadth>=1,'сусідів нема':q.breadth==0,'спред ≤0.1R':q.spr<=.1}
for f,n in dict(wt5='WT M5',wt15='WT M15',wt30='WT M30',wt60='WT H1',wt120='WT H2',wt240='WT H4',d3='дорога M3',d5='дорога M5',d15='дорога M15',d30='дорога M30',Rv='розмір стопа',er60='рівність руху 1г',mv60='хід за 1г',mv240='хід за 4г',er1440='рівність доби',mv1440='хід доби',conf='сила закріпу',pos='місце в добі',d_open='від відкриття дня',d_prev='вчорашній день',d_used='скільки дня пройдено',late='запізнення').items():
    v=q[f].astype(float).replace([np.inf],99);r=v.rank(pct=True);C[n+' ↓']=r<=.34;C[n+' ↑']=r>.66
N=list(C);X=np.array([C[n].fillna(False).values for n in N]);U=[(i,) for i in range(len(N))]+list(itertools.combinations(range(len(N)),2))+list(itertools.combinations(range(len(N)),3))
Z=[];K=[]
for u in U:
    z=X[list(u)].all(0)
    if z.sum()>=40: Z.append(z);K.append(u)
Z=np.array(Z);print('умов',len(N),'поєднань',len(K));di=np.searchsorted(days,dy);D=np.zeros((len(days),len(q)));D[di,np.arange(len(q))]=1
def score(y,mask):   # t за днями
    ym=y*mask;n=(Z*mask).sum(1);S=(Z*ym)@D.T;m=S.sum(1)/np.maximum(n,1);cn=(Z*mask)@D.T;se=np.sqrt(((S-m[:,None]*cn)**2).sum(1))/np.maximum(n,1);t=m/np.maximum(se,1e-9);t[n<20]=-9;return m,t,n
def cv(y,reps=20,top=10,seed=0):
    rng=np.random.default_rng(seed);o=[]
    for _ in range(reps):
        a=np.isin(dy,rng.permutation(days)[:len(days)//2]);m,t,n=score(y,a*1.);b=np.argsort(-t)[:top];w=Z[b].any(0);o.append((y[w&a].mean(),y[w&~a].mean(),(w&~a).sum(),y[~a].mean()))
    return np.array(o).mean(0)
if __name__=='__main__':
    for tgt in('n1R','n3R','n5R'):
        y=q[tgt].values-0;print(f"\nціль {tgt}: на одних днях {cv(y)[0]:+.2f}R → на інших днях {cv(y)[1]:+.3f}R (n~{cv(y)[2]:.0f}), усі {cv(y)[3]:+.3f}")
        rng=np.random.default_rng(1);P=[]
        for k in range(6): yp=rng.permutation(y);P.append(cv(yp,8)[:2])
        print('   пустушка:',np.round(np.mean(P,0),3),'розкид',np.round(np.std(P,0),3));m,t,n=score(y,np.ones(len(q)));b=np.argsort(-t)[:12]
        for i in b: z=Z[i];fh=z&(q.day<'2026-12-15');print(f"   {' + '.join(N[j] for j in K[i])}: n{n[i]:.0f} {m[i]:+.2f}R t{t[i]:.1f} до1R {(q.peak[z]>=1).mean():.0%} | 2–14.12 {y[fh].mean():+.2f} | 15–28.12 {y[z&~fh].mean():+.2f}")
