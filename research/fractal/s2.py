import numpy as np,pandas as pd,panic
from multiprocessing import Pool
q=pd.read_pickle('nctx.pkl');q=q[q.bars_from_low.notna()].sort_values('now').reset_index(drop=True)
U=q[(q.disp>1.5)&(q.cs<=.05)&(q.vs_dayopen<-.2)].copy();panic.U=U;tt=panic.tt
def pos(z,h=48):
    k=[]
    for _,g in z.sort_values('now').groupby(['s','sd']):
        f=pd.Timestamp('2000-01-01')
        for x in g.itertuples():
            if x.now<f: continue
            f=x.now+pd.Timedelta(hours=min(max(x.h1d*24,.1),h));k.append(x.Index)
    return z.loc[k].sort_values('now')
if __name__=='__main__':
    with Pool(2) as p: z=pd.concat(p.map(panic.one,panic.SS,chunksize=1))
    z=z[z.p1.notna()].copy();z['h1d']=z['hold'];z['yr']=z.now.dt.year;z['w']=z.now.dt.strftime('%G%V');z.to_pickle('s2.pkl')
    # один рух: без нового входу в той самий бік 12 год
    z=z.sort_values('now');k=[]
    for _,g in z.groupby(['s','sd']):
        f=pd.Timestamp('2000-01-01')
        for x in g.itertuples():
            if x.now>=f: k.append(x.Index);f=x.now+pd.Timedelta('12h')
    u=z.loc[k].sort_values('now');PF=lambda r:r[r>0].sum()/-r[r<0].sum()
    for nm,x in(('усі',z),('без повторів',u)):
        for cm in(1,2):
            for pn,m in(('2008-18',x.yr<2019),('19-22',x.yr.between(2019,2022)),('23-26',x.yr>=2023),('2026',x.yr==2026),('вер-груд 26',x.now>='2026-09-01')):
                v=x[m];r=v.p1-cm*v.cs;r3=v.p3-cm*v.cs;d=v.h1-v.kh;print(f'{nm} спред x{cm} {pn}: n={len(v)} 1R {v.h1.mean():.1%} (випадковий поруч {v.kh.mean():.1%}, різн t{tt(d,v.w):+.1f}) ціль1R {r.mean():+.3f} t{tt(r,v.w):+.1f} PF {PF(r):.2f} | 2R PF {PF(v.p2-cm*v.cs):.2f} | 3R PF {PF(r3):.2f} {r3.mean():+.3f}')
    r=u.p1-u.cs;e=r.cumsum();print('по роках',r.groupby(u.yr).agg(['size','sum']).round(1).T.to_string());print('PF',PF(r),'просадка R',(e.cummax()-e).max(),'серія',int((r<=0).astype(int).groupby((r>0).cumsum()).sum().max()),'тримали дн (3R)',u.hold.median(),'стоп дн.ходу',u.stop_atr.median())
    for a,b in(('2023-01-01','2027'),('2026-01-01','2027'),('2026-09-01','2027')):
        v=u[(u.now>=a)];x=1000*(1+.01*(v.p1-v.cs)).cumprod();dd=(1-x/np.maximum(x.cummax(),1000)).max();c=np.where(v.pk>=1,.95*v.pk,-1)-v.cs;print(a,'угод',len(v),f'$1000→{x.iloc[-1]:,.0f} просадка {dd:.0%} | стеля -5%: вр {(v.pk>=1).mean():.0%} PF {PF(pd.Series(c)):.1f} сер {c.mean():.2f} ${1000*np.prod(1+.01*c):,.0f}')
    print('чутливість (2008-22 | 23-26), нетто 1R на nctx')
    q['n1']=q.r1-q.cs
    for ds in(1.2,1.5,1.8):
        for vo in(-.1,-.2,-.3,-.5):
            for cc in(.05,.07):
                m=(q.disp>ds)&(q.cs<=cc)&(q.vs_dayopen<vo);a,b=q[m&(q.now<'2023')],q[m&(q.now>='2023')];print(f'свічка>{ds} ціна<{vo} спред<={cc}: {a.n1.mean():+.3f} ({len(a)}) | {b.n1.mean():+.3f} ({len(b)})',end='   ')
        print()
    print(u.sort_values('now').tail(12)[['s','f','now','sd','e','sl','pk','p1']].round(3).to_string(index=False))
