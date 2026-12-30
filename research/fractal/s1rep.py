import pickle,glob,numpy as np,pandas as pd
d=pd.DataFrame([r for f in glob.glob('s1f_*.pkl') for r in pickle.load(open(f,'rb'))]);pk=d.pk.values;day=pd.to_datetime(d.now).dt.normalize().values;fs=day<np.datetime64('2026-12-16');U=np.unique(day)
pf=lambda x:x[x>0].sum()/-x[x<0].sum()
def L(c,n=None): y=d[c].values;return f"{str(n or c):34s}{y.mean():+.3f} PF{pf(y):.2f} WR{(y>0).mean():.0%} {y[fs].mean():+.2f}/{y[~fs].mean():+.2f} без3 {np.sort(y)[:-3].mean():+.2f} | "+' '.join(f"{a}:{y[(pk>=l)&(pk<h)].mean():+.2f}" for a,l,h in(('<.5',-9,.5),('.5–1',.5,1),('1–2',1,2),('2–5',2,5),('5–10',5,10),('10+',10,9999)))
print(len(d),'днів',len(U),'<1R',(pk<1).sum())
for k,n in(('s','один ТФ з 1R'),('m','ТФ до 6R, далі M5')): print(n,' '.join(f"S{c[1]}:{d[c].mean():+.2f}" for c in d if isinstance(c,tuple) and c[0]==k))
sm=pd.Series({c[1]:d[c].mean() for c in d if isinstance(c,tuple) and c[0]=='m'})
for a,b in((1,7),(10,17),(20,24),(25,29),(30,34),(35,39),(40,44),(45,50),(51,60),(70,120),(150,600)): x=sm[(sm.index>=a)&(sm.index<=b)];print(f'зона S{a}–S{b}: середнє {x.mean():+.3f} (від {x.min():+.2f} до {x.max():+.2f})')
B=('m',30);print(L(B,'БАЗА'));G={k:[c for c in d if isinstance(c,tuple) and c[0] in k] for k in('sm','g','pz')};b=d[B].values;rg=np.random.default_rng(0)
for k,n in(('sm','один ТФ'),('g','згода'),('pz','до 1R')):
    C=G[k];o=d[C].mean().sort_values(ascending=False);print('\n--',n);[print(L(c)) for c in o.index[:7]]
    A=d[C].values.astype(float);A=np.c_[b,A];r=[]
    for _ in range(500):
        f=np.isin(day,rg.permutation(U)[:int(len(U)*.63)]);j=A[f].mean(0).argmax();r.append(A[~f,j].mean()-b[~f].mean())
    print('обране на одних днях, приріст до S30 на інших:',round(np.mean(r),3),'плюс у',round(np.mean(np.array(r)>0),2))
for c in[('p',m,a,o) for m in(5,15,30,60) for a,o in((-9,1),(.5,1))]: print(L(c))
print('згода S20–60');[print(L(('g',20,60,t))) for t in(.05,.1,.2,.3,.5,.7)]
g=pd.Series(d[('m',30)].values-d[('m',15)].values).groupby(day).sum();print('S30 проти S15 t',g.sum()/np.sqrt((g**2).sum()))
g=pd.Series(b).groupby(day).sum();print('S30 t',g.sum()/np.sqrt((g**2).sum()),g.round(1).tolist())
