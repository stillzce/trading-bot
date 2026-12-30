import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from t5 import mkt
from exl import get
f=pd.read_pickle('fam.pkl')
GR={'NAS100':'I','US500':'I','GER40':'I','QQQ':'I','SPY':'I','IWM':'I','EWJ':'I','NAS':'I','SPX':'I','DAX':'I','JP225':'I','USA30IDXUSD':'I','USSC2000IDXUSD':'I','GBRIDXGBP':'I','FRAIDXEUR':'I','EUSIDXEUR':'I','AUSIDXAUD':'I','HKGIDXHKD':'I',**{k:'I' for k in 'AAPL AMZN GOOGL META MSTR NVDA TSLA'.split()},**{k:'C' for k in 'BTC ETH SOL BTCUSD ETHUSD'.split()},**{k:'M' for k in 'XAUUSD XAG PAXG XAUT XAU XAGUSD'.split()},**{k:'F' for k in 'EURUSD GBPUSD AUDUSD NZDUSD USDCAD USDJPY'.split()}}
INV={'USDCAD','USDJPY'}
def run(x,px,lab,same,st):
    x=x[x.s.map(GR).notna()].sort_values('now').reset_index(drop=True);x['g']=x.s.map(GR);x['dir']=x.sd*np.where(x.s.isin(list(INV)),-1,1)
    if not same: x['g']='A'
    cur=np.full(len(x),np.nan);cnt=np.zeros(len(x))
    P={s:(d.index.values,d.c.values,d.h.values,d.l.values) for s,d in px.items()}
    for _,ii in x.groupby(['g','dir']).groups.items():
        ii=np.array(ii);t=x.now.values[ii];S=x.s.values[ii];sd=x.sd.values[ii];e=x.e.values[ii];sl=x.sl.values[ii]
        for a in range(len(ii)):
            lo=np.searchsorted(t,t[a]-np.timedelta64(180,'m'));v=[]
            for b in range(lo,a):
                if S[b]==S[a] or t[b]>t[a]-np.timedelta64(5,'m'): continue
                T,C,H,L=P[S[b]];i0=np.searchsorted(T,t[b]);i1=np.searchsorted(T,t[a]-np.timedelta64(st,'m'),side='right')   # лише закриті свічки
                if i1<=i0: continue
                R=abs(e[b]-sl[b]);stp=(L[i0:i1].min()<=sl[b]) if sd[b]>0 else (H[i0:i1].max()>=sl[b]);v.append(-1. if stp else min(sd[b]*(C[i1-1]-e[b])/R,3))
            if v: cur[ii[a]]=np.mean(v);cnt[ii[a]]=len(v)
    x['cur']=cur;x['cnt']=cnt;x['wk']=x.now.dt.to_period('W' if lab[0]!='Г' else 'D').astype(str);y=x.pk>=1
    st_=lambda a,c:(lambda v:f"{v.mean():+.3f}(t{v.sum()/np.sqrt((v.groupby(a.wk).sum()**2).sum()):+.1f})")(a[c]-a.cs)
    print(f"\n## {lab}, {'та сама група ринків' if same else 'усі ринки'}: усі n{len(x)} {y.mean():.1%}")
    for n,m in(('сусідів у той бік нема',x.cnt==0),('сусіди є',x.cnt>0),('  сусіди в мінусі (≤−0.3R)',x.cur<=-.3),('  близько нуля',x.cur.abs()<.3),('  сусіди в плюсі (≥0.3R)',x.cur>=.3),('  сусіди в плюсі ≥1R',x.cur>=1),('  2+ сусіди і в плюсі',(x.cnt>=2)&(x.cur>=.3)),('  3+ сусіди і в плюсі',(x.cnt>=3)&(x.cur>=.3)),('  2+ сусіди і в мінусі',(x.cnt>=2)&(x.cur<=-.3))):
        a=x[m]
        if len(a)<25: continue
        b=a[a.cs<=.1];print(f"{n:30s} n{len(a):6d} до1R {(a.pk>=1).mean():.1%} до3R {(a.pk>=3).mean():.1%} | спред≤0.1 n{len(b)} чисто 1R {st_(b,'g1') if len(b)>9 else ''} 3R {st_(b,'g3') if len(b)>9 else ''} 5R {st_(b,'g5') if len(b)>9 else ''}")
    return x
dec=f[f.k=='sec'];new=f[(f.k!='sec')&(f.k!='old')];old=f[f.k=='old']
pd_={s:mkt('sec',s)[0] for s in dec.s.unique()};pn={s:mkt(k,s)[0] for k,s in new[['k','s']].drop_duplicates().values}
for same in(True,False): run(dec,pd_,'ГРУДЕНЬ',same,1);run(new,pn,'січ–лис 2026',same,1)
po={s:(lambda d:d[~d.index.duplicated()].sort_index())(get(s)[0]) for s in old.s.unique()}
for a,b in((2008,2017),(2018,2026)): run(old[old.now.dt.year.between(a,b)],po,f'{a}–{b} M5+',True,5)
