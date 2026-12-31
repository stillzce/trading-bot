import pandas as pd,numpy as np
d=pd.read_pickle('sdz.pkl');MO=['dec','aut','ind','long'];pf=lambda y:y[y>0].sum()/max(-y[y<0].sum(),1e-9)
IX=['US500','NAS100','GER40','US30','JP225','UK100','SPY','QQQ','IWM','EWJ'];d['ix']=d.s.isin(IX)
def st(q,c):
    y=q[c].values
    if len(y)<12: return f'n{len(y):5d}'.ljust(25)
    w=pd.Series(y).groupby((q.u//86400).values).sum();return f'n{len(y):5d} {y.mean():+.2f} {pf(y):.2f} t{y.sum()/np.sqrt((w**2).sum()):+.1f}'.ljust(25)
def L(n,m): 
    for c,k in(('y','зв.'),('h','довго')): print(f'{n if c=="y" else "":34s}{k:6s}',' | '.join(st(d[m&(d["mode"]==o)],c) for o in MO))
T=pd.Series(True,d.index);H=['z15','z30','z60','z240','z1440'];anyh=(d[H]>0).any(axis=1);frh=(d[H]==2).any(axis=1);W=(d[['w4','w12','w24']]>0).any(axis=1);V=(d[['v4','v12','v24']]>0).any(axis=1);ah=d[['a15','a60','a240']].min(axis=1)
print(' '*40,' | '.join(m.ljust(23) for m in('ГРУДЕНЬ','ВЕР–ЛИС','25–СЕР26','2022–26 M5+')))
L('усі',T);print('-- SUPPLY/DEMAND');L('дно в зоні того ж ТФ',d.z_same>0);L('  свіжа',d.z_same==2);L('  вже торкались',d.z_same==1);L('дно в зоні старшого ТФ',anyh);L('  свіжа старша',frh)
for h,n in zip(H,('M15','M30','H1','H4','D1')): L(f'  зона {n}',d[h]>0)
L('той самий І старший',(d.z_same>0)&anyh);L('поза зонами',(d.z_same==0)&~anyh)
L('зона проти ближче 2R',ah<2);L('зона проти 2–5R',ah.between(2,5));L('чисто до 5R+',ah>5);L('у старшій зоні + чисто 5R',anyh&(ah>5));L('у старшій зоні + проти <2R',anyh&(ah<2))
print('-- ВІКНО');L('вікно за нас (H4/H12/D1)',W);L('  H4',d.w4>0);L('  H12',d.w12>0);L('  D1',d.w24>0);L('вікно проти нас',V&~W);L('вікна немає',~V&~W)
print('-- РАЗОМ');L('вікно + старша зона',W&anyh);L('вікно + свіжа старша',W&frh);L('вікно + будь-яка зона + чисто 5R',W&(anyh|(d.z_same>0))&(ah>5))
print('-- ІНДЕКСИ ЛОНГ');I=d.ix&(d.sd>0);L('усі',I);L('вікно',I&W);L('старша зона',I&anyh);L('вікно + старша зона',I&W&anyh);L('поза вікном',I&~W);L('індекси шорт, вікно',d.ix&(d.sd<0)&W)
