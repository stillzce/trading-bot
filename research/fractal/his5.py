import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
import his
P=[(1,'NZDUSD','07:18',1),(2,'NAS100','07:40',2),(3,'GBPUSD','10:00',5),(4,'XAUUSD','11:03',1),(5,'US500','12:02',2)]
for n,s,t,f in P:
    q=his.feats(pd.read_pickle(f'now_{s}.pkl'),s);x=q[(q.now==pd.Timestamp(f'2026-12-30 {t}'))&(q.f==f)]
    if len(x): x=x.iloc[0];print(n,s,t,'n1,n3,n5,n15,n30',x.n1,x.n3,x.n5,x.n15,x.n30,'d',round(x.d1,2),round(x.d3,2),round(x.d5,2),round(x.d15,2),'| wt30',round(x.wt30),'wt60',round(x.wt60),'доба',round(x.mv1440,2),'пік',round(x.pk,2),'fail',x.fail)
    else: print(n,s,'нема у feats')
d=pd.read_pickle('d720.pkl');n9=pd.read_pickle('nine.pkl');n9=n9[n9.now<'2026-12-01'];o=pd.read_pickle('sd2.pkl');o=o[(o.now<'2026-12-01')&~o.s.isin(['EURUSD','GBPUSD','XAUUSD'])];old=pd.read_pickle('t5_old.pkl');old['c']=old.cs
for t,x in(('ГРУДЕНЬ',d.assign(c=0.)),('9 ринків вер–лис',n9),('інші 19 ринків 2025–лис26',o),('2008–2026 (M5 як M1)',old)):
    k=(x.n1>=3).astype(int)*0+x.n1+x.n3+x.n5;pk=x.peak if t=='ГРУДЕНЬ' else x.pk;print('\n##',t)
    for nm,m in(('0–1 FVG проти в межах 1R',k<=1),('2–4',(k>=2)&(k<=4)),('5–8',(k>=5)&(k<=8)),('9 і більше (купа)',k>=9)):
        p=pk[m];c=x.c[m];z=c<=.2;r=lambda T:(np.where(p>=T,T,-1)-c)[z].mean();print(f"{nm:28s} n{m.sum():6d} 0.5R {(p>=.5).mean():.1%} 1R {(p>=1).mean():.1%} 3R {(p>=3).mean():.1%} 5R {(p>=5).mean():.1%} | чисто, дешеві: 0.5R {r(.5):+.2f} 1R {r(1):+.2f} 3R {r(3):+.2f} 5R {r(5):+.2f}")
