from dec_base import *
from exl import get
import os
# портрет 272: шлях до 1R і після
def path(s):
    z=q[q.s==s];d,_=get(s);T=d.index.values.astype('datetime64[ns]')+np.timedelta64(5,'m');H,L,C,O=d.h.values,d.l.values,d.c.values,d.o.values;R=[];I=10**9
    for x in z.itertuples():
        j=int(np.searchsorted(T,np.datetime64(x.now),side='right'));sd=x.sd;e=sd*x.e;r=e-sd*x.sl;hi=(H if sd>0 else -L)[j:];lo=(L if sd>0 else -H)[j:];u=(hi-e)/r;v=(lo-e)/r;c=(sd*C[j:]-e)/r;op=(sd*O[j:]-e)/r
        if len(u)<2: R.append((x.Index,)+(np.nan,)*12);continue
        fi=lambda m:(lambda a:int(a[0]) if len(a) else I)(np.flatnonzero(m));st=fi(v<=-1);n=len(u);one=fi(u>=1);ls=min(-1,op[st]) if st<I else c[-1];o=[]
        for t in(1,2,3,5,10): o.append(t if fi(u>=t)<st else ls)
        be=fi((v<=0)&(np.arange(n)>one));g=lambda t:(-1. if one>=st and st<I else (.5+.5*t if fi(u>=t)<be else .5) if one<I else c[-1]) if False else None
        dd=(T[j:]-T[j])/np.timedelta64(1,'D')
        def hold(D): k=min(fi(dd>=D),n-1);return ls if st<=k else c[k]
        w=min(one,n-1);R.append((x.Index,*o,.5*o[0]+.5*o[2],.5*o[0]+.5*o[3],.5*o[0]+.5*hold(3),.5*o[0]+.5*hold(10),hold(10),v[:w+1].min() if one<I and one<st else np.nan,dd[w]*24 if one<I and one<st else np.nan))
    return R
rows=[]
for s in q.s.unique(): rows+=path(s)
E=pd.DataFrame(rows,columns='i r1x r2x r3x r5x r10x h3 h5 hh3 hh10 h10 dip t1'.split()).set_index('i');q=q.join(E)
g=q[q.y==1];print('ПОРТРЕТ 272: час до 1R год: медіана',g.t1.median().round(1),'чверть/3 чверті',g.t1.quantile([.25,.75]).round(1).tolist(),'| просадка до 1R медіана',g.dip.median().round(2),'не нижче -0.5R:',(g.dip>-.5).mean().round(2),'| пік медіана',g.peak.median().round(2),'>=3R',(g.peak>=3).mean().round(2))
h1=(q.now<'2026-12-11').values;cl=np.select([V['індекси'],V['форекс'],V['крипта']],[0,1,2],3)
use=[n for n in V if not any(t in n for t in('нафта за','BTC','S&P','золото за','пн','вт','ср','чт','пт','вхід M','індекси','форекс','крипта','метали','нафта','лонг','шорт'))]
R=[]
for r in(1,2,3):
    for t in itertools.combinations(use,r):
        m=np.logical_and.reduce([V[a] for a in t]);n=m.sum()
        if n<45: continue
        a,b=m&h1,m&~h1
        if a.sum()<15 or b.sum()<15: continue
        k=[y[m&(cl==c)].mean() for c in range(4) if (m&(cl==c)).sum()>=8];sL=[y[m&(q.sd.values==d)].mean() if (m&(q.sd.values==d)).sum()>=8 else np.nan for d in(1,-1)]
        u=q[m].groupby('mv').y.first();R.append((' + '.join(t),n,y[m].sum(),y[m].mean(),y[a].mean(),y[b].mean(),min(k) if len(k)>=3 else np.nan,len(k),np.nanmin(sL),len(u),u.mean()))
R=pd.DataFrame(R,columns='правило n добрих частка пол1 пол2 найгірший_клас класів гірший_бік рухів по_рухах'.split());R['мін']=R[['пол1','пол2','найгірший_клас','гірший_бік','по_рухах']].min(axis=1,skipna=False);print('\nправил',len(R));print(R.sort_values('мін',ascending=False).head(18).round(2).to_string(index=False))
X=['r1x','r2x','r3x','r5x','r10x','h3','h5','hh3','hh10','h10']
def money(nm,m):
    z=q[m].sort_values('now');z=z.drop_duplicates('mv');n=len(z);print(f'\n{nm}: сетапів {m.sum()} (добрих {y[m].sum()}), окремих рухів {n}, 1R {z.y.mean():.0%}, на день {n/15:.1f}, ринків {z.s.nunique()}')
    for c,t in zip(X,['1R','2R','3R','5R','10R','½1R+½3R','½1R+½5R','½1R+½ 3 дні','½1R+½ 10 днів','все 10 днів']):
        r=(z[c]-z.cs);e=r.cumsum();print(f'   вихід {t}: {r.sum():+.1f}R, {r.mean():+.2f} на угоду, просадка {(e.cummax()-e).max():.1f}R, без найкращої {r.sum()-r.max():+.1f}R')
    return z
money('УСІ',np.ones(len(q),bool))
A=V['9-18 год']&V['контекст дня за'];money('9-18 + контекст',A);money('9-18 + контекст + перша',A&V['перша спроба']);money('9-18 + вчора сильно за + WT H4 розвернувся',V['9-18 год']&V['вчора сильно у наш бік']&V['WT H4 вже розвернувся'])
for t in R.sort_values('мін',ascending=False).head(4)['правило']: money(t,np.logical_and.reduce([V[a] for a in t.split(' + ')]))
q.to_pickle('dec_str.pkl')
