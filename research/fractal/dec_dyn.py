from dec_base import *
q['pk']=pd.read_pickle('dec_pk.pkl').pk.reindex(q.index);pk=q.pk.values;cs=q.cs.values;R=np.where(pk>=1,.95*pk,-1.)-cs     # потолок -5%
h1=(q.now<'2026-12-11').values;Wm=np.unique(mv,return_inverse=True)[1];first=np.zeros(len(q),bool)
def ded(m):  # перший сетап кожного руху серед взятих, у часі
    i=np.flatnonzero(m);o=i[np.argsort(q.now.values[i],kind='stable')];_,a=np.unique(Wm[o],return_index=True);k=np.zeros(len(m),bool);k[o[a]]=True;return k
def rep(n,m,r=R,yy=y):
    d=ded(m);x=r[d];g=yy[d];print(f'{n}: сетапів {m.sum()}, угод {d.sum()}, ≥1R {g.sum()} ({g.mean():.0%}) [пол.1 {g[h1[d]].mean():.0%} пол.2 {g[~h1[d]].mean():.0%}] | потолок-5%: {x.sum():+.0f}R, у середн. {x.mean():+.2f}, макс {(.95*pk[d]).max():.1f}R, PF {x[x>0].sum()/-x[x<0].sum():.1f}');return d
big=set(q[q.pk>=10].mv);bg=lambda m:len(big&set(q.mv[m]))
yd=q.yday_dir.values;CX={'А: вчора сильно ЗА нас':yd>.4,'Б: вчора без сили':np.abs(yd)<=.4,'В: вчора сильно ПРОТИ нас':yd<-.4}
print('рухів ≥10R',len(big));rep('УСІ',np.ones(len(q),bool))
old=(yd>.4)&V['9-18 год']&V['WT H4 вже розвернувся'];rep('правило 1',old);print('  великих',bg(old))
for n,c in CX.items(): rep(n,c);print('   великих у ньому',bg(c))
skip=('нафта за','BTC','S&P','золото за','пн','вт','ср','чт','пт','вчора','індекси','форекс','крипта','метали','нафта','контекст','вхід M5','вхід M10','вхід M20','вхід M45','вхід M60','вхід M30');use=[n for n in V if not n.startswith(skip)];print(len(use),'умов')
C=[]
for r in(1,2,3):
    for t in itertools.combinations(use,r):
        m=np.logical_and.reduce([V[a] for a in t])
        if m.sum()>=15: C.append((t,m))
S=np.array([m for _,m in C]);print('комбінацій',len(C))
def best(c,yy,r,top=1,mnm=12):
    A=S&c;n=A.sum(1);ok=np.flatnonzero(n>=15);A=A[ok];n=n[ok];g=A@yy.astype(float);p=g/n;a1=(A&h1);a2=(A&~h1);p1=(a1@yy.astype(float))/np.maximum(a1.sum(1),1);p2=(a2@yy.astype(float))/np.maximum(a2.sum(1),1);k=np.flatnonzero((p>=.7)&(p1>=.62)&(p2>=.62)&(a1.sum(1)>=5)&(a2.sum(1)>=5))
    o=[]
    for i in k:
        if len(np.unique(Wm[A[i]]))<mnm: continue
        d=ded(A[i]);
        if yy[d].mean()<.68: continue
        o.append((np.minimum(r[d],10).sum(),ok[i]))   # угоду обрізаємо 10R, щоб одна не вирішувала
    o.sort(reverse=True);return [(s,i) for s,i in o[:top]]
U=np.zeros(len(q),bool)
for n,c in CX.items():
    print('\n',n)
    for j,(s,i) in enumerate(best(c,y,R,5)):
        m=S[i]&c;rep('  '+' + '.join(C[i][0]),m);print('      великих',bg(m))
        if j==0: U|=m
print();d=rep('РАЗОМ динамічна (найкраще в кожному контексті)',U);print('великих спіймано',bg(U),'з',len(big));z=q[d];print({k:int((z.pk>=k).sum()) for k in(1,2,3,5,10,20)},'на день',round(len(z)/15,1));print(z.sort_values('pk',ascending=False)[['s','f','now','sd','pk']].head(10).round(1).to_string(index=False))
mis=q[~q.mv.isin(set(q.mv[U]))&(q.pk>=1)];print('пропущено рухів ≥1R',mis.mv.nunique(),'макс',mis.pk.max())
q.loc[:,'take']=U;q.to_pickle('dec_dyn.pkl')
# пустушка: ті самі кроки на перемішаних результатах
rg=np.random.default_rng(1);G=q.reset_index(drop=True).groupby('mv').indices;sz={}
for k_ in G: sz.setdefault(len(G[k_]),[]).append(k_)
o=[]
for _ in range(20):
    ix=np.arange(len(q))
    for L_ in sz.values():
        for a,b in zip(L_,rg.permutation(len(L_))): ix[G[a]]=G[L_[b]]
    yy,rr=y[ix],R[ix];u=np.zeros(len(q),bool)
    for c in CX.values():
        b=best(c,yy,rr,1)
        if b: u|=S[b[0][1]]&c
    if u.sum(): dd=ded(u);x=rr[dd];o.append((dd.sum(),yy[dd].mean(),x.sum(),x[x>0].sum()/-x[x<0].sum()))
o=pd.DataFrame(o,columns='угод частка сума PF'.split());print('\nпустушка',len(o),o.describe().loc[['mean','min','max']].round(2).to_string())
