from mods import *
print('Шарп після витрат (0 = нічого, 1 = дуже добре). Групи: до 2017 / 2018–21')
lr=np.log(CF)
print('\n— ТРЕНД');T={}
for n in(5,10,20,40,60,120,250):
    S=np.sign(CF-CF.shift(n));T[n]=S;show(f'знак руху за {n} днів',pnl(S,.0)[0])
for a,b in((8,32),(16,64),(32,128),(64,256)):
    e=(CF.ewm(span=a).mean()-CF.ewm(span=b).mean())/(CF*V/16*np.sqrt(b));show(f'EMA {a}/{b} плавно',pnl((e*3).clip(-1,1),.1)[0])
tr=sum(T[n] for n in(20,40,60,120,250))/5;show('ТРЕНД середній 20–250',pnl(tr,.15)[0]);show('  лише лонг',pnl(tr.clip(lower=0),.15)[0]);show('  лише шорт',pnl(tr.clip(upper=0),.15)[0])
print('\n— ВІДКАТ');z5=(R.rolling(5).sum()/(V/16*np.sqrt(5)));z1=R/(V/16);z3=(R.rolling(3).sum()/(V/16*np.sqrt(3)));ibs=((C-L)/(H-L)).clip(0,1)
up=(CF>CF.rolling(200).mean()).astype(float)
for n,S in {'проти руху 1 дня':-z1.clip(-2,2)/2,'проти руху 3 днів':-z3.clip(-2,2)/2,'проти руху 5 днів':-z5.clip(-2,2)/2,'закриття біля низу дня (лонг)':(ibs<.2).astype(float),'закриття біля верху дня (шорт)':-(ibs>.8).astype(float),'біля низу і вище 200-денної':(ibs<.2)*up,'падіння 3 дні >1σ і вище 200-денної':((z3<-1)*up),'падіння 3 дні >1σ':(z3<-1).astype(float),'зріст 3 дні >1σ і нижче 200-денної (шорт)':-((z3>1)*(1-up))}.items(): show(n,pnl(S)[0])
print('\n— ПОСТІЙНИЙ ЛОНГ / КАЛЕНДАР');one=pd.DataFrame(1.,C.index,ALL);show('завжди лонг',pnl(one,.1)[0]);show('лонг вище 200-денної',pnl(up,.1)[0])
bd=pd.Series(C.index,C.index);dm=bd.groupby(C.index.to_period('M')).cumcount();rem=bd.groupby(C.index.to_period('M')).cumcount(ascending=False)
tom=((rem<=3)|(dm<=1)).astype(float);show('кінець/початок місяця лонг',pnl(one.mul(tom,axis=0))[0]);show('решта місяця лонг',pnl(one.mul(1-tom,axis=0))[0])
for i,nm in enumerate('пн вт ср чт пт'.split()): show(f'лонг лише на {nm}',pnl(one.mul((C.index.dayofweek==(i-1)%5).astype(float),axis=0))[0])
print('\n— ВОЛАТИЛЬНІСТЬ/ПРОБІЙ')
hh=H.shift(1).rolling(20).max();ll=L.shift(1).rolling(20).min();q=(CF>hh).astype(int)-(CF<ll).astype(int);q=q.replace(0,np.nan).ffill(limit=10).fillna(0);show('пробій 20 днів, тримати 10',pnl(q)[0])
rg=(H-L)/CF/(V/16);sq=(rg.rolling(5).mean()<rg.rolling(60).mean()*.75);q2=((CF>H.shift(1).rolling(5).max()).astype(int)-(CF<L.shift(1).rolling(5).min()).astype(int))*sq.shift(1).fillna(False);q2=q2.replace(0,np.nan).ffill(limit=5).fillna(0);show('пробій після стиснення, 5 днів',pnl(q2)[0])
lv=(V<V.rolling(250).median()).astype(float);show('тренд при низькій волатильності',pnl(tr*lv,.15)[0]);show('тренд при високій',pnl(tr*(1-lv),.15)[0])
