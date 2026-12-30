import pandas as pd,numpy as np,itertools,warnings;warnings.filterwarnings('ignore')
q=pd.read_pickle('road.pkl');dy=q.day.values;days=np.array(sorted(set(dy)));di=np.searchsorted(days,dy)
T_=lambda x,d:x.sum()/np.sqrt((np.bincount(d,x,minlength=99)**2).sum())
S=lambda p,ms:sum(q[f'{p}{m}'].fillna(0) for m in ms)
R={'к-сть M1+M3+M5':S('c',(1,3,5)),'к-сть M1–H1':S('c',(1,3,5,15,30,60)),'к-сть M5–H1':S('c',(5,15,30,60)),'к-сть M15–H1':S('c',(15,30,60)),'товщина M1+M3+M5':S('th',(1,3,5)),'товщина M1–H1':S('th',(1,3,5,15,30,60)),'великі зони M1–M5':S('bg',(1,3,5)),'великі зони M1–H1':S('bg',(1,3,5,15,30,60)),'свіжі M1–M5':S('fr',(1,3,5)),'свіжі M1–H1':S('fr',(1,3,5,15,30,60)),'найближча M5':-q.ne5,'найближча M15':-q.ne15,'найближча M30':-q.ne30}
out=['T1','T3','T5','M5','ТФдна']
print('ознака дороги: третини/рівні → R на угоду; кореляція рангів з T5; t')
for n,x in R.items():
    r=x.rank(method='average');o=[]
    if x.nunique()>20: g=pd.qcut(r,4,labels=False,duplicates='drop')
    else: g=np.minimum(x,4)
    o=' | '.join(f"{int(v)}: n{(g==v).sum()} {q.T3[g==v].mean():+.2f}/{q.T5[g==v].mean():+.2f}" for v in sorted(set(g.dropna())))
    z=(r-r.mean())/r.std();y=q.T5-q.T5.mean();print(f"{n:20s} t{T_((-z*y).values,di):+.1f} | T3/T5 {o}")
c=S('c',(1,3,5));print('дорога × дешевий вхід, T5:',{(a,b):(int(m.sum()),round(q.T5[m].mean(),2),round(q.T3[m].mean(),2)) for a,k in(('0-1',c<=1),('2-5',(c>1)&(c<=5)),('6+',c>5)) for b,w in(('≤.1',q.spr<=.1),('>.1',q.spr>.1)) for m in[(k&w)]})
