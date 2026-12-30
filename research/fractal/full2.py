import pickle,numpy as np,pandas as pd,lad as LD
from lad import run,Q
F=pd.read_pickle('full_s15.pkl');F['sweep']=F.sweep.astype(bool)
L=pickle.load(open('lad_s15.pkl','rb'));TR=[x[1] if isinstance(x[0],str) else x for x in L];q=Q.loc[[x[0] for x in TR]]
kn=((q.mv1440<-.2)&(q.wt60<-15)&(q.wt30<10)).values;com=np.where(q.s=='XAUUSD',.06,np.where(q.s.isin(['NAS100','US500','GER40']),0,5e-5))/q.R.values
M=~kn&(q.spr+com<=.2).values;TR=[x for x,a in zip(TR,M) if a];q=q[M];com=com[M];fs=pd.to_datetime(q.now).values<np.datetime64('2026-12-16')
tn=(pd.DatetimeIndex(q.now)-pd.Timedelta(hours=7)).tz_localize('America/New_York').tz_convert('UTC').tz_localize(None).values.astype('datetime64[s]').astype('int64')
pk=np.array([x[4][min(x[5],len(x[4])-1)] for x in TR]);pf=lambda x:x[x>0].sum()/-x[x<0].sum()
V={k:g for k,g in F[(F.blk==0)&~F.sweep].groupby(['s','sd'])};A={k:g for k,g in F.groupby(['s','sd'])}
def ex(plan,G):
    y=[];n=0
    for x,r,t0 in zip(TR,q.itertuples(),tn):
        g=G[r.s,-r.sd];g=g[(g.u>t0)&(g.u<=t0+x[7][-1])];k=np.searchsorted(x[7],g.u.values-t0);ok=k<len(x[7]);k=k[ok];f=g.f.values[ok];p=x[4][k];b=len(x[3])-1
        for a,o,mf in plan:
            z=k[(p>=a)&(p<o)&(f>=mf)]
            if len(z): b=min(b,z.min())
        hit=b<len(x[3])-1 and x[5]>b;n+=hit;y.append(-1. if x[5]<=b else x[3][b])
    return np.array(y)-com,n
def rep(n,y,k=''): print(f"{n:52s}{y.mean():+.3f} PF{pf(y):.2f} WR{(y>0).mean():.0%} {y[fs].mean():+.2f}/{y[~fs].mean():+.2f} безтоп3 {np.sort(y)[:-3].mean():+.2f} | "+' '.join(f"{a}:{y[(pk>=l)&(pk<h)].mean():+.2f}" for a,l,h in(('<1',-9,1),('1–2',1,2),('2–5',2,5),('5–10',5,10),('10+',10,9999))),k)
if __name__=='__main__':
    rep('СПРОЩЕНИЙ розворот: S30 з 1R, M5 з 6R',np.array([run(x,[(1,30),(6,300)],'F') for x in TR])-com)
    I=1e9
    for nm,G in(('повний сетап',V),('повний, без блоку старших',A)):
        for t,P in(('S15+ з 1R',[(1,I,15)]),('S30+ з 1R',[(1,I,30)]),('S45+ з 1R',[(1,I,45)]),('M1+ з 1R',[(1,I,60)]),('M2+ з 1R',[(1,I,120)]),('M5+ з 1R',[(1,I,300)]),('S30+ з 1R, M5+ з 6R',[(1,6,30),(6,I,300)]),('S30+ з 1R, M1+ з 3R, M5+ з 6R',[(1,3,30),(3,6,60),(6,I,300)]),('S30+ з самого входу',[(-9,I,30)]),('M1+ з самого входу',[(-9,I,60)])):
            y,n=ex(P,G);rep(f'{nm}: {t}',y,f'спрацював {n}')
    print('=== S&P 18.12: усі повні сетапи після входу');z=LD.load('US500','s15')[0]
    e0,R0=7157.514,4.785;t0=1766026000
    x=Q[(Q.s=='US500')&(pd.to_datetime(Q.now)=='2026-12-18 04:46')].iloc[0];t0=int((pd.Timestamp('2026-12-18 04:46')-pd.Timedelta(hours=7)).tz_localize('America/New_York').timestamp())
    for sd in(1,-1):
        g=V['US500',sd];g=g[(g.u>t0)&(g.u<t0+16*3600)].drop_duplicates('u',keep='last');print('ЛОНГ (добір)' if sd>0 else 'ШОРТ (вихід)',len(g))
        for r in g.itertuples():
            w=z.loc[r.u:];w=w[w.index>=r.u]
            en=w.ao.iloc[0] if sd>0 else w.bo.iloc[0];R=sd*(en-r.sl);l=(w.bl if sd>0 else w.ah).values;h=(w.bh if sd>0 else w.al).values
            st=np.flatnonzero(sd*(l-r.sl)<=0);n=st[0] if len(st) else len(w);p=(sd*(h[:n+1]-en)).max()/R;sp=(w.ao.iloc[0]-w.bo.iloc[0])/R
            print(f"  {pd.to_datetime(r.u+7200,unit='s'):%H:%M:%S} {'S%d'%r.f if r.f<60 else 'M%d'%(r.f//60):4s} база {r.base*15}с на {(en-e0)/R0:+.1f}R першої; ризик {R:.1f}п, витрати {sp:.2f}R, далі пік {p:+.1f}R, {'стоп' if len(st) else 'живий'}")
    g=Q  
    h=pd.read_pickle('his.pkl');h=h[(h.s=='US500')&(pd.to_datetime(h.now)=='2026-12-18 09:55')].iloc[0];t1=int((pd.Timestamp(h.now)-pd.Timedelta(hours=7)).tz_localize('America/New_York').timestamp());w=z.loc[t1:];en=w.ao.iloc[0];R=en-h.sl;st=np.flatnonzero(w.bl.values<=h.sl);n=st[0] if len(st) else len(w);print('M1 09:55 вхід',en,'стоп',h.sl,'R',R,'спред',(w.ao.iloc[0]-w.bo.iloc[0])/R,'пік',(w.bh.values[:n+1].max()-en)/R,'стоп через хв',(w.index[n]-t1)/60 if len(st) else None)
