import re,itertools,numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
s=open('dec_base.py').read().replace("k=q.now>='2026-12-01'","k=q.now>='2008-01-01'");exec(s)
V={n:np.asarray(v) for n,v in V.items()};b2=lambda n,v:V.__setitem__(n,np.asarray(v.fillna(False).astype(bool)))
t=open('sd.py').read();a=t.index("b2('WT D сильно проти'");e=t.index("q['y']=");exec(t[a:e])
b2('вибитих не було',q.failed_n==0);b2('2+ вибитих',q.failed_n>=2)
q=q.reset_index(drop=True);q['c']=np.minimum(np.where(q.peak>=1,.95*q.peak,-1.),10)-q.cs;q['n1']=q.r1-q.cs;q['n3']=q.g3-q.cs;q['d']=q.now.dt.strftime('%y%m%d');dc=pd.factorize(q.d)[0];nd=dc.max()+1
P=[(q.now<'2019').values,((q.now>='2019')&(q.now<'2023')).values,(q.now>='2023').values];y=(q.peak>=1).values*1.;PF=lambda r:r[r>0].sum()/max(-r[r<0].sum(),1e-9)
def line(n,k):
    o=[]
    for m in P:
        i=k&m;v=y[i]-y[m].mean();c=np.bincount(dc[i],v,nd);w=q.c.values[i]-q.c.values[m].mean();cw=np.bincount(dc[i],w,nd);o.append(f'n={i.sum()} 1R {y[i].mean():.1%} t{c.sum()/np.sqrt((c**2).sum()):+.1f} пік {q.c.values[i].mean():+.2f} t{cw.sum()/np.sqrt((cw**2).sum()):+.1f} PF1 {PF(q.n1[i]):.2f} PF3 {PF(q.n3[i]):.2f}')
    print(f'{n:60s}',' | '.join(o))
line('усі',np.ones(len(q),bool));k2=(q.stop_atr.between(.1,.25)&q.pos_week.between(.3,.7)&(q.day_used>.8)).values
line('К2',k2);line('лише стоп .1-.25',q.stop_atr.between(.1,.25).values);line('лише середина тижня',q.pos_week.between(.3,.7).values);line('лише день >0.8',(q.day_used>.8).values);line('середина+день',(q.pos_week.between(.3,.7)&(q.day_used>.8)).values)
z=q[k2];print(z.groupby(z.now.dt.year).agg(n=('peak','size'),h=('peak',lambda v:round((v>=1).mean(),2)),c=('c',lambda v:round(v.mean(),2)),n3=('n3',lambda v:round(v.mean(),2))).T.to_string())
ban=('нафта за','BTC','сетапи останній');names=[n for n in V if not n.startswith(ban) and V[n].sum()>=1500];X=np.array([V[n] for n in names]);print('умов',len(names))
# пошук: 2008-2018, критерій t середнього обрізаного піка ТА частки 1R
C=[t for r in(1,2,3) for t in itertools.combinations(range(len(names)),r)];i0=np.flatnonzero(P[0]);X0=X[:,i0];yv=(y-y[P[0]].mean())[i0];cv=(q.c.values-q.c.values[P[0]].mean())[i0];dd=dc[i0];o=np.argsort(dd,kind='stable');X0=X0[:,o].astype(np.uint8);yv=yv[o].astype(np.float32);cv=cv[o].astype(np.float32);st=np.r_[0,np.flatnonzero(np.diff(dd[o]))+1]
R=[]
for a in range(len(names)):
    for b in range(a,len(names)):
        ab=X0[a]&X0[b]
        if ab.sum()<300: continue
        M=(X0[b:]&ab) if b>a else ab[None]&1
        idx=range(b,len(names)) if b>a else [a]
        n=M.sum(1);ok=np.flatnonzero(n>=300)
        if len(ok)==0: continue
        M=M[ok].astype(np.float32);sy=np.add.reduceat(M*yv,st,axis=1);sc=np.add.reduceat(M*cv,st,axis=1);ty=sy.sum(1)/np.sqrt((sy**2).sum(1));tc=sc.sum(1)/np.sqrt((sc**2).sum(1))
        for u,j in enumerate(ok): R.append((a,b,idx[j],n[j],ty[u],tc[u]))
    if a%20==0: print(a,len(R),flush=True)
R=pd.DataFrame(R,columns='a b c n ty tc'.split());R.to_pickle('big_R.pkl');print('правил',len(R))
