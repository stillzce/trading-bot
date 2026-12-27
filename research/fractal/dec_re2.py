import io,contextlib
src=open('dec_re.py').read()
with contextlib.redirect_stdout(io.StringIO()): exec(src[:src.index("R2=[]")])
A=(yd>.4)&V['9-18 год']&V['WT H4 вже розвернувся'];Bm=(np.abs(yd)<=.4)&V['тренд D20 за']&V['стоп 0.1-0.25']&V['перша спроба'];Rm=AL['старший ТФ ніж минулий']&V['WT D проти нас']
for n,m in(('Повтор',Rm),('Повтор, вчора за',Rm&(yd>.4)),('Повтор, вчора спокійно',Rm&(np.abs(yd)<=.4)),('Повтор, вчора проти',Rm&(yd<-.4)),('А+Б',A|Bm),('А+Б+Повтор',A|Bm|Rm),('А+Б+Повтор без "вчора проти"',A|Bm|(Rm&(yd>=-.4)))):
    d=rep(n,m);z=q[d];print('   великих',bg(m),{k:int((z.pk>=k).sum()) for k in(1,2,3,5,10,20)},'лонг/шорт',(z.sd>0).sum(),(z.sd<0).sum(),'доб',int(y[d&(q.sd>0).values].sum()),int(y[d&(q.sd<0).values].sum()),'пропущено ≥1R сетапів',int(((pk>=1)&~m).sum()),'макс',round(pk[~m].max(),1),'взято поганих',int(((pk<1)&m).sum()))
U=A|Bm|Rm;d=ded(U);z=q[d];print(z.sort_values('pk',ascending=False)[['s','f','now','sd','pk']].head(10).round(1).to_string(index=False));mi=q[~q.mv.isin(set(q.mv[U]))&(q.pk>=1)].sort_values('pk',ascending=False).drop_duplicates('mv');print('пропущені ходи',len(mi));print(mi[['s','f','now','sd','pk','dead','prev_f','yday_dir','dwt_1440','trend_d20','stop_atr']].head(8).round(2).to_string(index=False))
z=q[(q.s=='BTCUSD')&(q.now<'2026-12-02')&(q.sd<0)];print(z[['f','now','pk','dead','prev_f','dwt_1440']].to_string())
# пустушка для повторів: пари з тих самих умов, лише всередині повторів
names=[a for a in AL];M=[];nm=[]
for a,b in itertools.combinations(names,2):
    if a not in E2 and b not in E2: continue
    m=AL[a]&AL[b]
    if m.sum()>=40: M.append(m);nm.append((a,b))
M=np.array(M);W1=np.array([len(np.unique(Wm[m])) for m in M]);M=M[W1>=30];Mf=M.astype(float);nn=Mf.sum(1);print('пар',len(M),'справжній максимум частки',(Mf@y/nn).max().round(3))
rg=np.random.default_rng(2);G=q[D].reset_index().groupby('mv').indices;ixD=np.flatnonzero(D);G={a:ixD[b] for a,b in G.items()};sz={}
for k_ in G: sz.setdefault(len(G[k_]),[]).append(k_)
o=[]
for _ in range(200):
    yy=y.copy()
    for L_ in sz.values():
        for a,b in zip(L_,rg.permutation(len(L_))): yy[G[a]]=y[G[L_[b]]]
    o.append((Mf@yy/nn).max())
print('пустушка найкраща пара: середнє',np.mean(o).round(3),'95%',np.quantile(o,.95).round(3),'частка ≥ справжньої',np.mean(np.array(o)>=(Mf@y/nn).max()))
z=q[d];z[['s','f','now','sd','e','sl','pk']].sort_values('now').to_csv('dec_dyn.csv',index=False)
print('=====')
def pos(m):   # по одній угоді на ринок і бік; новий вхід лише коли попередню вже вибило або минуло 48 год
    k=np.zeros(len(q),bool)
    for (s,sd),z in q[m].sort_values('now').groupby(['s','sd']):
        d,_=get(s);T=d.index.values.astype('datetime64[ns]')+np.timedelta64(5,'m');lo=(d.l if sd>0 else -d.h).values;free=np.datetime64('2026-01-01')
        for x in z.itertuples():
            t=np.datetime64(x.now)
            if t<free: continue
            j=int(np.searchsorted(T,t,side='right'));h=np.flatnonzero(lo[j:]<=sd*x.sl);free=T[j+h[0]] if len(h) else t+np.timedelta64(48,'h');free=min(free,t+np.timedelta64(48,'h'));k[q.index.get_loc(x.Index)]=True
    return k
for n,m in(('Усі',np.ones(len(q),bool)),('А+Б',A|Bm),('Повтор',Rm),('А+Б+Повтор',A|Bm|Rm)):
    k=pos(m);x=R[k];z=q[k];print(n,'угод',k.sum(),'≥1R',y[k].sum(),round(y[k].mean(),2),'потолок',round(x.sum()),'PF',round(x[x>0].sum()/-x[x<0].sum(),1),'макс-5%',round(.95*z.pk.max(),1),{a:int((z.pk>=a).sum()) for a in(1,3,5,10,20)},'пропущено ≥1R сетапів',int(((pk>=1)&~m).sum()),'макс проп',round(.95*pk[~m].max(initial=0),1))
z=q[pos(A|Bm|Rm)];z[['s','f','now','sd','e','sl','pk']].sort_values('now').to_csv('dec_dyn.csv',index=False)
