import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
c=pd.read_csv('cot.csv');c['d']=pd.to_datetime(c.d);MAP={'EURUSD':('EUR',1),'GBPUSD':('GBP',1),'AUDUSD':('AUD',1),'NZDUSD':('NZD',1),'USDJPY':('JPY',-1),'XAU':('XAU',1),'XAGUSD':('XAG',1),'OIL':('CL',1),'NAS':('NAS',1),'SPX':('SPX',1)}
q=pd.read_pickle('nctx.pkl');q=q[q.s.isin(MAP)][['s','f','now','sd','e','sl','r1','r3','r5','cs','peak','mom5d','trend_d20']].sort_values(['s','now','f'],ascending=[True,True,False]).reset_index(drop=True)
keep=np.ones(len(q),bool);L={}
for i,(s,t,sd,e,sl) in enumerate(zip(q.s,q.now.values,q.sd,q.e,q.sl)):    # одне дно = одна угода
    a=L.setdefault((s,sd),[])
    if any(t-tt<np.timedelta64(48,'h') and abs(x-sl)<.25*abs(e-sl) for x,tt in a[-40:]): keep[i]=False
    else: a.append((sl,t))
q=q[keep].reset_index(drop=True);print('унікальних',len(q))
for w in(52,156):
    for k in('small','spec','dspec'): q[f'{k}{w}']=np.nan
for s,x in q.groupby('s'):
    k,sg=MAP[s];d=c[c.s==k].drop_duplicates('d').sort_values('d');av=(d.d+pd.Timedelta(days=5)).values;oi=d.oi.astype(float)
    N={'small':(d.rl-d.rs)/oi*sg,'spec':(d.nl-d.ns)/oi*sg};N['dspec']=N['spec'].diff(4);i=np.searchsorted(av,x.now.values,side='right')-1
    for w in(52,156):
        for n,v in N.items(): p=v.rolling(w,min_periods=40).rank(pct=True).values[i];q.loc[x.index,f'{n}{w}']=np.where(x.sd>0,p,1-p)      # 1 = разом з ними
q['wk']=q.now.dt.to_period('W').astype(str);q['tr']=q.now<'2020-01-01';q['n5']=q.r5-q.cs;q['n3']=q.r3-q.cs
def T(r,d): a=r.groupby(d).agg(['sum','count']);m=r.mean();return m,m/(np.sqrt(((a['sum']-m*a['count'])**2).sum())/len(r))
def diff(A,B,col='n5'):
    x=pd.concat([A[[col,'wk']].assign(g=1/len(A)),B[[col,'wk']].assign(g=-1/len(B))]);x['z']=(x[col]-np.where(x.g>0,A[col].mean(),B[col].mean()))*x.g;return A[col].mean()-B[col].mean(),(A[col].mean()-B[col].mean())/np.sqrt((x.groupby('wk').z.sum()**2).sum())
G={'усі':list(MAP),'форекс':['EURUSD','GBPUSD','AUDUSD','NZDUSD','USDJPY'],'золото/срібло':['XAU','XAGUSD'],'індекси':['NAS','SPX']}
for tr,n in((True,'2008–2019 ПОШУК'),(False,'2020–2026 ПЕРЕВІРКА')): x=q[q.tr==tr];print('\n'+n,len(x),'усі угоди 5R',f'{x.n5.mean():+.3f}','без спреду',f'{x.r5.mean():+.3f}')
print()
for k in('small52','small156','spec52','spec156','dspec52','dspec156'):
    for g,ss in G.items():
        s=f'{k:9s}{g:14s}'
        for tr in(True,False):
            x=q[(q.tr==tr)&q.s.isin(ss)&q[k].notna()];A,B=x[x[k]<=.3],x[x[k]>=.7];d,t=diff(A,B);s+=f" | {'пошук' if tr else 'ПЕРЕВ'} проти {A.n5.mean():+.3f} ({(A.peak>=5).mean():.1%}, n{len(A)}) разом {B.n5.mean():+.3f} ({(B.peak>=5).mean():.1%}) різниця {d:+.3f} t{t:.1f}"
        print(s)
q.to_pickle('cot1.pkl')
