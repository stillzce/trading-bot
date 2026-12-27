from sd_base import *
o=pd.read_pickle('son.pkl')[['s','f','now','sd','pk','up','dead','out','t1','t3','t5','t10']].drop_duplicates(['s','f','now','sd']);n0=len(q);q=q.merge(o,on=['s','f','now','sd'],how='left').reset_index(drop=True);assert len(q)==n0
# K індексований старим індексом: порядок рядків збережено
V={n:np.asarray(v) for n,v in V.items()};b2=lambda n,v:V.__setitem__(n,np.asarray(v.fillna(False).astype(bool)))
b2('повтор після вибитого',q.dead>0);b2('вибитих не було',q.dead==0);b2('повтор на старшому ТФ',q.up==True);b2('2+ вибитих',q.dead>=2)
b2('WT D сильно проти',q.dwt_1440<-8);b2('WT D сильно за',q.dwt_1440>8);b2('ціна біля краю тижня',q.pos_week<.2);b2('ціна в середині тижня',q.pos_week.between(.3,.7));b2('біля краю місяця',q.pos_M<.2);b2('глибоко в діапазоні H4',q.pos_H4<.1)
b2('стоп <0.05',q.stop_atr<.05);b2('стоп >0.4',q.stop_atr>.4);b2('пролив >1.5',q.leg_day>1.5);b2('день уже пройшов >0.8 ходу',q.day_used>.8);b2('день тільки почався <0.3',q.day_used<.3);b2('вчора вузький день',q.yday_rng<.7);b2('вчора великий день',q.yday_rng>1.4);b2('inside вчора',q.inside_yday)
b2('сетапи останній місяць працюють',q.work_side_30>.53);b2('сетапи останній місяць не працюють',q.work_side_30<.48);b2('спред <=0.05R',q.cs<=.05);b2('EMA100 H1 за',q.e100_60>0);b2('EMA100 H1 проти',q.e100_60<0);b2('EMA100 D за',q.e100_1440>0);b2('EMA100 D проти',q.e100_1440<0);b2('RSI H4 крайній за нас',q.rsi_240<-.15);b2('тренд H4 чистий проти',q.eff_240<-.3);b2('тренд D чистий за',q.eff_1440>.2)
q['y']=(q.pk>=1)*1;y=q.y.values;Mo=q.now.dt.month.values;q['mv']=((q.s!=q.s.shift())|(q.sd!=q.sd.shift())|((q.now-q.now.shift())>pd.Timedelta('6h'))).cumsum();Wm=q.mv.values;MS=(9,10,11,12)
print('сетапів',len(q),{m:(int((Mo==m).sum()),round(y[Mo==m].mean(),3)) for m in MS})
ban=('пн','вт','ср','чт','пт','нафта за');names=[n for n in V if not n.startswith(ban) and V[n].sum()>=80];X=np.array([V[n] for n in names]);print('умов',len(names))
C=[(i,) for i in range(len(names))]+list(itertools.combinations(range(len(names)),2))+list(itertools.combinations(range(len(names)),3))
Mk=np.array([Mo==m for m in MS]);keep=[];NM=[]
Xm=[X[:,k].astype(np.float32) for k in Mk]
keep=[];N4=[]
for c in range(0,len(C),4000):
    B=[np.array([i for i in t]) for t in C[c:c+4000]];S=np.array([np.logical_and.reduce(X[t]) for t in B]);n=np.stack([S[:,k].sum(1) for k in Mk],1);ok=np.flatnonzero(n.min(1)>=15);keep+= [C[c+i] for i in ok];N4.append(np.packbits(S[ok],axis=1))
P=np.concatenate(N4);print('комбінацій із ≥15 у кожному місяці',len(keep))
def hits(yy):
    r=[]
    for c in range(0,len(P),4000):
        S=np.unpackbits(P[c:c+4000],axis=1)[:,:len(q)].astype(np.float32);r.append(np.stack([S[:,k]@yy[k].astype(np.float32)/S[:,k].sum(1) for k in Mk]+[S@yy.astype(np.float32)/S.sum(1),S.sum(1)],1))
    return np.concatenate(r)
h=hits(y);mn=h[:,:4].min(1);o=np.argsort(-mn)
def full(i):
    m=np.unpackbits(P[i])[:len(q)].astype(bool);z=q[m];u=z.sort_values('now').drop_duplicates('mv');f=lambda t:(u[t]-u.cs);R=np.where(u.pk>=1,.95*u.pk,-1)-u.cs;pf=lambda r:r[r>0].sum()/-r[r<0].sum();return dict(правило=' + '.join(names[j] for j in keep[i]),n=len(z),рухів=len(u),**{f'м{a}':round(h[i,b],2) for b,a in enumerate(MS)},усього=round(h[i,4],2),рухи1R=round(u.y.mean(),2),стеляPF=round(pf(R),1),ціль1R=round(f('t1').sum(),1),ціль3R=round(f('t3').sum(),1),PF3=round(pf(f('t3')),2),ціль10R=round(f('t10').sum(),1))
pd.set_option('display.width',300);pd.set_option('display.max_colwidth',110)
print('\nНАЙКРАЩИЙ НАЙГІРШИЙ МІСЯЦЬ');print(pd.DataFrame([full(i) for i in o[:20]]).to_string(index=False))
big=np.flatnonzero(h[:,5]>=250);ob=big[np.argsort(-mn[big])][:12];print('\nВЕЛИКІ (≥250 сетапів)');print(pd.DataFrame([full(i) for i in ob]).to_string(index=False))
print('\nумови поодинці');s1=[i for i,t in enumerate(keep) if len(t)==1];s1=sorted(s1,key=lambda i:-mn[i]);print(pd.DataFrame([full(i) for i in s1[:12]]).to_string(index=False));print(pd.DataFrame([full(i) for i in sorted(s1,key=lambda i:h[i,:4].max())[:8]]).to_string(index=False))
# пустушка: тасуємо результати рухів у межах місяця
rg=np.random.default_rng(3);G=q.groupby('mv').indices;sz={}
for k_ in G: sz.setdefault((Mo[G[k_][0]],len(G[k_])),[]).append(k_)
T=[]
for _ in range(25):
    yy=y.copy()
    for L_ in sz.values():
        for a,b in zip(L_,rg.permutation(len(L_))): yy[G[a]]=y[G[L_[b]]]
    g=hits(yy);T.append((np.sort(g[:,:4].min(1))[-1],np.sort(g[:,:4].min(1))[-20],g[big][:,:4].min(1).max(),(g[:,:4].min(1)>=.55).sum()))
T=np.array(T);print('\nсправжнє: найкраще',mn.max().round(3),'20-те',np.sort(mn)[-20].round(3),'велике',mn[big].max().round(3),'скільки ≥55% щомісяця',(mn>=.55).sum());print('пустушка середнє',T.mean(0).round(3),'макс',T.max(0).round(3),'частка пустушок ≥ справжнього',[(T[:,0]>=mn.max()).mean(),(T[:,1]>=np.sort(mn)[-20]).mean(),(T[:,2]>=mn[big].max()).mean(),(T[:,3]>=(mn>=.55).sum()).mean()])
q.to_pickle('sd_q.pkl');pd.to_pickle((names,keep,h),'sd_h.pkl')
