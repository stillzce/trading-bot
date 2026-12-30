import pandas as pd,numpy as np,itertools,warnings;warnings.filterwarnings('ignore')
q=pd.read_pickle('modes.pkl').replace([np.inf],99);q=q[q.S30.notna()].reset_index(drop=True);M=['S30','S45','M1','M3','M5','M15','ТФвходу','ТФдна','старший4','T0.5','T1','T2','T3','T5','½+S30','½+M5','½+ТФдна'];Y=q[M].values.copy();dy=q.day.values;days=np.array(sorted(set(dy)));di=np.searchsorted(days,dy)
pf=lambda x:x[x>0].sum()/max(-x[x<0].sum(),1e-9);t=lambda x,d:x.sum()/np.sqrt((np.bincount(d,x)**2).sum())
print('УСІ',len(q));[print(f"{m:10s} {q[m].mean():+.3f} PF {pf(q[m].values):.2f} WR {(q[m]>0).mean():.0%} | спред≤.2 {q[m][q.spr<=.2].mean():+.3f}") for m in M]
k=q.n1+q.n3+q.n5
AX={'дорога':np.where(k<=1,'чисто',np.where(k<=5,'є зони','купа')),'ринок':np.where((q.mv1440<-.2)&(q.wt60<-15)&(q.wt30<10),'ніж',np.where((q.wt60>15)&(q.wt30>0),'H1 за нас','між')),'вхід':np.where(q.spr<=.1,'дешевий',np.where(q.spr<=.2,'середній','дорогий')),'закріп':np.where(q.conf>2,'сильний','звичайний'),'час':np.where(q.hour<9,'ніч',np.where(q.hour<15,'день','вечір')),'доба':np.where(q.mv1440>.4,'за нас',np.where(q.mv1440<-.2,'проти','бокова'))}
def fit(c,a,sh=15):   # у клітинці: режим із найкращим середнім, стягнутим до нуля; ≤0 → не брати
    P={}
    for u in np.unique(c[a]):
        i=a&(c==u);n=i.sum();m=Y[i].sum(0)/(n+sh);j=m.argmax();P[u]=j if m[j]>.03 else -1
    return P
def app(P,c,b): z=np.full(len(c),np.nan);[z.__setitem__(b&(c==u),Y[b&(c==u),j]) for u,j in P.items() if j>=0];return z
def ev(c,reps=40):
    o=[]
    for s in range(reps):
        a=np.isin(dy,np.random.default_rng(s).permutation(days)[:12]);z=app(fit(c,a),c,~a);za=app(fit(c,a),c,a);o.append((np.nanmean(za) if np.isfinite(za).any() else 0,np.nansum(z),np.isfinite(z).sum(),(~a).sum()))
    o=np.array(o);return o[:,0].mean(),o[:,1].sum()/max(o[:,2].sum(),1),o[:,2].sum()/o[:,3].sum()
L=[]
for r in(1,2,3):
    for u in itertools.combinations(AX,r): c=np.array(['|'.join(x) for x in zip(*(AX[v] for v in u))]);s,h,sh=ev(c);L.append((h,s,sh,u,c))
print('\nМАТРИЦІ: на своїх днях → на інших днях грудня, частка взятих')
for h,s,sh,u,_ in sorted(L,key=lambda x:-x[0])[:12]: print(f"{' × '.join(u):28s} {s:+.2f}R → {h:+.3f}R, беремо {sh:.0%}")
rng=np.random.default_rng(0);pp=[]
for _ in range(12):
    Y0=Y.copy();Y[:]=Y[rng.permutation(len(Y))];pp.append(max(ev(c,15)[1] for _,_,_,u,c in L if len(u)<=2));Y[:]=Y0
print('пустушка: найкраща матриця з 1–2 осей на інших днях',np.round(np.quantile(pp,[.5,.9]),3))
for h,s,sh,u,c in sorted(L,key=lambda x:-x[0])[:2]:
    P=fit(c,np.ones(len(q),bool));z=app(P,c,np.ones(len(q),bool));i=np.isfinite(z);print('\n>>',' × '.join(u),f"весь грудень: беремо {i.sum()}, {z[i].mean():+.2f}R PF {pf(z[i]):.2f} WR {(z[i]>0).mean():.0%} t{t(z[i],di[i]):.1f}")
    for v,j in sorted(P.items()): n=(c==v).sum();print(f"   {v}: n{n} → {M[j] if j>=0 else 'НЕ БРАТИ'} {Y[c==v,j].mean() if j>=0 else Y[c==v].mean():+.2f}R")
print('\nвісь дороги детально')
for v in('чисто','є зони','купа'):
    b=AX['дорога']==v;print(v,b.sum(),{m:f"{Y[b,j].mean():+.2f}(t{t(Y[b,j],di[b]):+.1f})" for j,m in enumerate(M) if m in('S30','M5','ТФдна','T1','T3','T5','½+ТФдна')})
b=k<=1;x=q[b];z=x['ТФдна'].sort_values(ascending=False);print('чисті: найбільші',z.head(8).round(1).tolist(),'без 3 найкращих',z.iloc[3:].mean().round(2),'| T5 без 3',x.T5.sort_values(ascending=False).iloc[3:].mean().round(2),'половини',[round(x[c][(x.day<'2026-12-15')==f].mean(),2) for c in('T3','T5','ТФдна') for f in(True,False)],x.groupby('s').size().to_dict(),x.groupby('f').size().to_dict())
for c in(0,1,2,3,4): b=k==c;print('рівно',c,'зон',b.sum(),{m:round(Y[b,M.index(m)].mean(),2) for m in('T1','T3','T5','ТФдна')})
