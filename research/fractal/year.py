# заморожений чернетковий варіант з грудня → вересень, жовтень, листопад 2026
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
q=pd.read_pickle('nctx.pkl');q=q[q.bars_from_low.notna()].sort_values('now').reset_index(drop=True);N=pd.read_pickle('one1X.pkl');q['dwt_240']=N['dwt_240'].values;q['dwt_1440']=N['dwt_1440'].values;q=q[q.now>='2026-01-01'].copy()
al=pd.read_pickle('htf.pkl');al=al[al.now>='2025-12-27'][['s','f','now','sd','e','sl']].sort_values('now');CAP=np.timedelta64(21,'D')
def one(s):
    d,_=get(s);d=d[d.index>='2025-12-20'];T=d.index.values.astype('datetime64[ns]')+np.timedelta64(5,'m');H,L,C,O=(d[k].values for k in'hlco');I=10**9;pr=[]
    for x in al[al.s==s].itertuples():
        j=int(np.searchsorted(T,np.datetime64(x.now),side='right'));lo=(L if x.sd>0 else -H)[j:];k=np.flatnonzero(lo<=x.sd*x.sl);pr.append((x.now,x.sd,x.f,j+k[0] if len(k) else I))
    R=[]
    for x in q[q.s==s].itertuples():
        t=np.datetime64(x.now);j=int(np.searchsorted(T,t,side='right'));e_=int(np.searchsorted(T,t+CAP,side='right'));sd=x.sd;r=abs(x.e-x.sl)
        dead=[a for a in pr if a[1]==sd and x.now-pd.Timedelta('48h')<=a[0]<x.now and a[3]<j];up=bool(dead) and x.f>max(dead,key=lambda a:a[3])[2]
        def ev(e_):
            u=((H[j:e_]-x.e) if sd>0 else(x.e-L[j:e_]))/r;v=((L[j:e_]-x.e) if sd>0 else(x.e-H[j:e_]))/r;st=np.flatnonzero(v<=-1);st=st[0] if len(st) else I;return u,v,st
        u,v,st=ev(e_);n=min(st,len(u));o=[];ls=min(-1,sd*(O[j+st]-x.e)/r) if st<I else (sd*(C[min(e_,len(C))-1]-x.e)/r)
        for g in(1,3,5,10): w=np.flatnonzero(u>=g);o.append(g if len(w) and w[0]<st else ls)
        R.append((x.Index,up,len(dead),u[:n].max() if n else 0,T[j+st] if st<I else np.datetime64('2030-01-01'),*o))
    return pd.DataFrame(R,columns='i up dead pk out t1 t3 t5 t10'.split()).set_index('i')
if __name__=='__main__':
    with Pool(2) as p: q=q.join(pd.concat(p.map(one,list(q.s.unique()),chunksize=1)))
    yd=q.yday_dir;q['A']=(yd>.4)&q.hour.between(9,17)&(q.dwt_240>0);q['B']=(yd.abs()<=.4)&(q.trend_d20>0)&q.stop_atr.between(.1,.25)&(q.try_n==0);q['RE']=q.up.astype(bool)&(q.dwt_1440<0);q['U']=q.A|q.B|q.RE;q['al']=True;q['M']=q.now.dt.strftime('%m');q['good']=q.pk>=1;q['R']=np.where(q.good,.95*q.pk,-1.)-q.cs
    def pos(m):
        k=pd.Series(False,q.index)
        for _,z in q[m].groupby(['s','sd']):
            free=pd.Timestamp('2025-01-01')
            for x in z.sort_values('now').itertuples():
                if x.now<free: continue
                free=min(pd.Timestamp(x.out),x.now+pd.Timedelta('48h'));k[x.Index]=True
        return k
    PF=lambda r:r[r>0].sum()/max(-r[r<0].sum(),1e-9)
    K={c:pos(q[c]) for c in('al','U','A','B','RE')};big=lambda z:int((z.pk>=10).sum())
    for mo in():
        mm=q.M.isin(['09','10','11']) if mo=='СОН' else q.M==mo;print('\n====',mo)
        a=q[mm];t=a[a.U];ms=a[~a.U&a.good];print(f'сетапів {len(a)}, ≥1R {a.good.sum()} ({a.good.mean():.0%}), макс {.95*a.pk.max():.1f} | правило взяло сетапів {len(t)}, ≥1R {t.good.sum()} ({t.good.mean():.0%}), макс {.95*t.pk.max():.1f} | ПРОПУЩЕНО ≥1R {len(ms)}, макс {.95*ms.pk.max():.1f}, сума {.95*ms.pk.sum():.0f}R; відсіяно поганих {(~a.U&~a.good).sum()}')
        for n,c in(('усі','al'),('ДИНАМІКА','U'),('  А вчора за','A'),('  Б спокійно','B'),('  повтор','RE')):
            z=q[mm&K[c]];r=z.R;f=' '.join(f'{g}:{(z[g]-z.cs).sum():+.0f}R/PF{PF(z[g]-z.cs):.2f}' for g in('t1','t3','t5','t10'));print(f'{n:14s} угод {len(z):4d} ≥1R {z.good.sum():4d} ({z.good.mean():.0%}) стеля {r.sum():+.0f}R на угоду {r.mean():+.2f} PF {PF(r):.1f} макс {.95*z.pk.max():.1f} ≥10R {big(z)} | реальні цілі {f}')
        z=ms.sort_values('pk',ascending=False).drop_duplicates('s').head(4);print(z[['s','f','now','sd','pk']].round(1).to_string(index=False,header=False))
    q.to_pickle('year.pkl')
    # чи краще за випадковий відбір тієї ж кількості сетапів
    m=q.M.isin(['09','10','11']).values;g=q.good.values[m];w=q.now[m].dt.strftime('%m%d').values+q.s[m].values;u=q.U.values[m];x=pd.Series(g[u]*1.-g.mean()).groupby(w[u]).sum();print('\nрізниця з усіма, t',round(x.sum()/np.sqrt((x**2).sum()),2))
    T=[]
    for mo in['%02d'%i for i in range(1,13)]+['січ-лис','2026']:
        mm=(q.M<'12') if mo=='січ-лис' else (q.M<='12') if mo=='2026' else q.M==mo;a=q[mm];z=q[mm&K['U']];b=q[mm&K['al']];ms=a[~a.U&a.good]
        T.append(dict(міс=mo,угод=len(z),дали1R=int(z.good.sum()),проц=round(z.good.mean()*100),стеля=round(z.R.sum()),макс=round(.95*z.pk.max(),1),PFст=round(PF(z.R),1),ціль1R=round((z.t1-z.cs).sum(),1),PF1=round(PF(z.t1-z.cs),2),ціль3R=round((z.t3-z.cs).sum(),1),PF3=round(PF(z.t3-z.cs),2),ціль10=round((z.t10-z.cs).sum(),1),PF10=round(PF(z.t10-z.cs),2),проп1R=len(ms),пропМакс=round(.95*ms.pk.max(),1),усіПроц=round(b.good.mean()*100),усіPFст=round(PF(b.R),1),б_проц=round(q[mm&K['B']].good.mean()*100),б_PF3=round(PF((q[mm&K['B']].t3-q[mm&K['B']].cs)),2),б_PF10=round(PF((q[mm&K['B']].t10-q[mm&K['B']].cs)),2),а_проц=round(q[mm&K['A']].good.mean()*100),re_проц=round(q[mm&K['RE']].good.mean()*100)))
    print(pd.DataFrame(T).to_string(index=False))
