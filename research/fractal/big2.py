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
0 and line('К2',k2);line('лише стоп .1-.25',q.stop_atr.between(.1,.25).values);line('лише середина тижня',q.pos_week.between(.3,.7).values);line('лише день >0.8',(q.day_used>.8).values);line('середина+день',(q.pos_week.between(.3,.7)&(q.day_used>.8)).values)
z=q[k2];print(z.groupby(z.now.dt.year).agg(n=('peak','size'),h=('peak',lambda v:round((v>=1).mean(),2)),c=('c',lambda v:round(v.mean(),2)),n3=('n3',lambda v:round(v.mean(),2))).T.to_string())
ban=('нафта за','BTC','сетапи останній');names=[n for n in V if not n.startswith(ban) and V[n].sum()>=1500];X=np.array([V[n] for n in names]);print('умов',len(names))

R=pd.read_pickle('big_R.pkl')
def stats(rows,m):   # t і середні для рядків у періоді m
    i=np.flatnonzero(m);dd=dc[i];o=np.argsort(dd,kind='stable');i=i[o];st=np.r_[0,np.flatnonzero(np.diff(dd[o]))+1];Xm=X[:,i].astype(np.float32);yv=(y[i]-y[i].mean()).astype(np.float32);cv=(q.c.values[i]-q.c.values[i].mean()).astype(np.float32);n1=q.n1.values[i].astype(np.float32);n3=q.n3.values[i].astype(np.float32);A=rows[['a','b','c']].values.astype(int);out=[]
    for z in range(0,len(A),1500):
        B=A[z:z+1500];M=Xm[B[:,0]]*Xm[B[:,1]]*Xm[B[:,2]];n=np.maximum(M.sum(1),1);sy=np.add.reduceat(M*yv,st,axis=1);sc=np.add.reduceat(M*cv,st,axis=1);out.append(np.column_stack([n,sy.sum(1)/n,sy.sum(1)/np.sqrt((sy**2).sum(1)+1e-9),sc.sum(1)/n,sc.sum(1)/np.sqrt((sc**2).sum(1)+1e-9),M@n1/n,M@n3/n]))
    return np.concatenate(out)
rg=np.random.default_rng(0);S=R.sample(12000,random_state=1);a,b_,c_=(stats(S,p) for p in P);print('чи повторюються: кореляція t(1R) 08-18→19-22 %.2f, →23-26 %.2f | t(пік) %.2f, %.2f'%(np.corrcoef(a[:,2],b_[:,2])[0,1],np.corrcoef(a[:,2],c_[:,2])[0,1],np.corrcoef(a[:,4],b_[:,4])[0,1],np.corrcoef(a[:,4],c_[:,4])[0,1]))
for crit in('ty','tc'):
    T=R.sort_values(crit,ascending=False).head(3000).reset_index(drop=True);A0,B0,C0=(stats(T,p) for p in P);j=2 if crit=='ty' else 4
    print('\nкритерій',crit,'топ-3000 2008-18:',f'1R {A0[:,1].mean()*100:+.1f} п.п., пік {A0[:,3].mean():+.2f} → 19-22 {B0[:,1].mean()*100:+.1f}, {B0[:,3].mean():+.2f} → 23-26 {C0[:,1].mean()*100:+.1f}, {C0[:,3].mean():+.2f}; нетто 3R {A0[:,6].mean():+.3f} {B0[:,6].mean():+.3f} {C0[:,6].mean():+.3f}')
    k=np.flatnonzero((B0[:,j]>1.5)&(B0[:,0]>=200));print('пережили 19-22:',len(k),'→ у 23-26: 1R',f'{C0[k,1].mean()*100:+.1f} п.п., пік {C0[k,3].mean():+.2f}, нетто 1R {C0[k,5].mean():+.3f} 3R {C0[k,6].mean():+.3f}; додатних {np.mean(C0[k,j]>0):.0%}, t>1.5 {np.mean(C0[k,j]>1.5):.0%}')
    k=k[np.argsort(-(A0[k,j]+B0[k,j]))];used={};sh=0
    for i in k:
        t=T.loc[i,['a','b','c']].astype(int).tolist();nm=sorted({names[x] for x in t});key=tuple(nm[:]);
        if any(len(set(nm)&set(u))>=2 for u in used): continue
        used[key]=1;sh+=1;m=np.logical_and.reduce([X[x] for x in t]);line(' + '.join(nm),m)
        if sh>=14: break
