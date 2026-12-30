import pandas as pd,numpy as np,sys,warnings;warnings.filterwarnings('ignore')
sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import fractal as X
from sklearn.metrics import roc_auc_score as AU
h=pd.read_pickle('his.pkl');q=h[(h.k=='sec')&(h.now>='2026-12-01')].sort_values(['now','f']).reset_index(drop=True)
keep=[];La={}
for r in q.itertuples():
    a=La.setdefault((r.s,r.sd),[]);ok=not any(r.now-t<pd.Timedelta(hours=48) and abs(sl-r.sl)<.25*max(R,r.R) for sl,R,t in a);keep.append(ok)
    if ok:a.append((r.sl,r.R,r.now))
q=q[keep].reset_index(drop=True);sp={};D={}
for s in q.s.unique():
    z=np.load(f'sec/{s}_s15.npz');d=pd.DataFrame({c:z[c] for c in z.files if c!='t'},index=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True)));d=d[~d.index.duplicated()].sort_index();D[s]=d[d.index.dayofweek<5];sp[s]=np.nanmedian(z['ac']-z['bc'])
def add(x,sp): x=x.copy();x['spread']=x.s.map(sp)/x.R if isinstance(sp,dict) else np.where(x.s.isin(['BTC','ETH','SOL']),6e-4,1e-4)*x.e/x.R;x['short']=(x.sd<0)*1.;x['US']=x.hour.between(15,18)*1.;x['late_h']=(x.hour>=18)*1.;x['dow']=x.now.dt.dayofweek;x['base_f']=x.base/x.f;return x
q=add(q,sp);o=h[(h.k!='sec')&(h.now<'2026-12-01')];o=add(o,None);y=(q.pk>=1).values;yo=(o.pk>=1).values;print(len(q),y.sum())
F=[c for c in q.columns if c not in('now','sd','e','sl','j','s','R','pk','open','k')];wk=q.now.dt.date.astype(str).values;res=[]
rng=np.random.default_rng(0);
def auc(x,y): m=np.isfinite(x);return AU(y[m],x[m]) if m.sum()>100 and len(set(y[m]))>1 and len(set(x[m]))>1 else .5
V={f:q[f].astype(float).replace([np.inf],99).values for f in F};Vo={f:o[f].astype(float).replace([np.inf],99).values for f in F}
for f in F: res.append((abs(auc(V[f],y)-.5),f,auc(V[f],y),auc(Vo[f],yo),np.nanmedian(V[f][y]),np.nanmedian(V[f][~y]),np.nanmean(V[f][y]),np.nanmean(V[f][~y])))
mx=[max(abs(auc(V[f],yy)-.5) for f in F) for yy in(rng.permutation(y) for _ in range(200))];print('ознак',len(F),'максимум на перемішаних: медіана',round(np.median(mx),3),'95%',round(np.quantile(mx,.95),3))
for r in sorted(res,reverse=True)[:16]: print(f"{r[1]:9s} грудень {r[2]:.3f} | січ–лис {r[3]:.3f} | медіана профітні {r[4]:.3g} / ні {r[5]:.3g} | середнє {r[6]:.3g} / {r[7]:.3g}")
g=lambda m:f"{y[m].mean():.0%} (n{m.sum()})"
print('шорт',g(q.sd<0),'лонг',g(q.sd>0),'| години',{k:g((q.hour>=a)&(q.hour<b)) for k,a,b in(('0-9',0,9),('9-15',9,15),('15-18',15,18),('18+',18,24))},'| спред ≤.05,.1,.2,>',*(g((q.spread>a)&(q.spread<=b)) for a,b in((0,.05),(.05,.1),(.1,.2),(.2,9))))
# після входу, реальна ціна bid
P=[]
for r in q.itertuples():
    d=D[r.s];j=d.index.searchsorted(r.now);j2=min(j+40000,len(d));u=((d.bh.values[j:j2] if r.sd>0 else -d.bl.values[j:j2])-r.sd*r.e)/r.R;v=((d.bl.values[j:j2] if r.sd>0 else -d.bh.values[j:j2])-r.sd*r.e)/r.R;c=(r.sd*d.bc.values[j:j2]-r.sd*r.e)/r.R
    a=np.flatnonzero(u>=1);b=np.flatnonzero(v<=-1);a=a[0] if len(a) else 10**9;b=b[0] if len(b) else 10**9;t=min(a,b);t=min(t,len(u)-1)
    dd=-v[:max(t,1)].min();P.append((a<b,t/4,dd if a<b else np.nan,max(u[:max(t,1)].max(),0) if b<a else np.nan,*(c[k] if k<t else np.nan for k in(4,20,60,120)),*( (u[:k].max() if t>=k else np.nan) for k in(20,60))))
p=pd.DataFrame(P,columns='w t dd mfe c1 c5 c15 c30 u5 u15'.split());w=p[p.w];l=p[~p.w];print('за S15: профітних',p.w.sum())
print('хв до 1R: медіана',w.t.median(),'чверті',w.t.quantile([.25,.75]).tolist(),'| хв до стопа',l.t.median(),l.t.quantile([.25,.75]).tolist())
print('профітні: просадка до 1R медіана',w.dd.median().round(2),'| <0.2R',(w.dd<.2).mean().round(2),'<0.5R',(w.dd<.5).mean().round(2),'>=0.5',(w.dd>=.5).mean().round(2),'>=.8',(w.dd>=.8).mean().round(2))
print('збиткові: макс плюс до стопа медіана',l.mfe.median().round(2),'| <0.2',(l.mfe<.2).mean().round(2),'<.5',(l.mfe<.5).mean().round(2),'>=.5',(l.mfe>=.5).mean().round(2),'>=.8',(l.mfe>=.8).mean().round(2))
for c,n in(('c1','1 хв'),('c5','5 хв'),('c15','15 хв'),('c30','30 хв')):
    k=p[p[c].notna()];print(n,'ще живі',len(k),*(f"{a}: {k.w[(k[c]>lo)&(k[c]<=hi)].mean():.0%} (n{((k[c]>lo)&(k[c]<=hi)).sum()}, чесно {((k[c][(k[c]>lo)&(k[c]<=hi)]+1)/2).mean():.0%})" for a,lo,hi in(('≤-0.5',-9,-.5),('-0.5..-0.2',-.5,-.2),('±0.2',-.2,.2),('0.2..0.5',.2,.5),('>0.5',.5,9))))
print('-----');T=lambda Q,Y,m:f"{Y[m].mean():.1%} (n{m.sum()})"
for n,fn in(('дорога чиста: до FVG M3 і M5 ≥0.5R',lambda Q:(Q.d3>=.5)&(Q.d5>=.5)),('FVG M3 або M5 впритул <0.1R',lambda Q:(Q.d3<.1)|(Q.d5<.1)),('0 FVG M5 попереду',lambda Q:Q.n5==0),('≥3 FVG M5 попереду',lambda Q:Q.n5>=3),('старші вже розвернулись (wt15,30,60>0)',lambda Q:(Q.wt15>0)&(Q.wt30>0)&(Q.wt60>0)),('старші ще внизу (<0)',lambda Q:(Q.wt15<0)&(Q.wt30<0)&(Q.wt60<0)),('день іде за нас',lambda Q:Q.mv1440>0),('чисто+старші+день',lambda Q:(Q.d3>=.3)&(Q.d5>=.3)&(Q.wt30>0)&(Q.wt60>0)&(Q.mv1440>0)),('навпаки все',lambda Q:(Q.d3<.3)&(Q.d5<.3)&(Q.wt30<0)&(Q.wt60<0)&(Q.mv1440<0))):
    print(f"{n:42s} грудень {T(q,y,fn(q).values)} | січ–лис {T(o,yo,fn(o).values)}")
print('усі',y.mean(),yo.mean(),len(yo))
