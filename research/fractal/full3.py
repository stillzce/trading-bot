# добір: повний сетап S30+ у бік живої угоди; власний стоп, ведення так само (спрощений S30 з 1R, M5 з 6R)
from full2 import *
import lad as LD
LD.SEC=[30,300];CM={'XAUUSD':.06,'NAS100':0,'US500':0,'GER40':0}
rows=[]
for s in Q.s.unique():
    D,_=LD.load(s,'s15');t=D.index.values;S=LD.opp(D,15);P=[(r,x,t0) for r,x,t0 in zip(q.itertuples(),TR,tn) if r.s==s]
    for sd in(1,-1):
        for r in V[s,sd].drop_duplicates('u',keep='last').itertuples():
            if r.f<30: continue
            j=np.searchsorted(t,r.u);j2=np.searchsorted(t,r.u+3*86400)
            if j2-j<50: continue
            e=D.ao.values[j] if sd>0 else D.bo.values[j];R=sd*(e-r.sl)
            if R<=0: continue
            co=CM.get(s,5e-5)/R;sp=(D.ao.values[j]-D.bo.values[j])/R
            if sp+co>.2: continue
            h,l,c=((sd*(D[k].values[j:j2]-e))/R for k in(('bh','bl','bc') if sd>0 else('al','ah','ac')));z=np.flatnonzero(l<=-1);st=z[0] if len(z) else 10**9;p=np.maximum.accumulate(h)
            sg={('F',m):(lambda k:k[k<j2-j])(np.searchsorted(t[j:j2],(v:=S[m,sd][0])[(v>r.u)&(v<=t[j2-1])])) for m in(30,300)}
            y=run((0,h,l,c,p,st,sg,None),[(1,30),(6,300)],'F')-co
            par=[(x[4][k],x[3][k]) for g,x,t0 in P if g.sd==sd and 60<r.u-t0<86400 for k in[np.searchsorted(x[7],r.u-t0)] if k<len(x[3]) and x[5]>k]
            rows.append((s,sd,r.u,r.f,r.base*15,y,p[min(st,len(p)-1)],max([a for a,_ in par],default=-1),max([b for _,b in par],default=-9)))
d=pd.DataFrame(rows,columns='s sd u f base y pk ppk pc'.split());d.to_pickle('adds.pkl');d['day']=d.u//86400;H=d.u<pd.Timestamp('2026-12-16').timestamp()
def r(n,a):
    y=d.y[a].values
    if len(y)<8: print(n,len(y));return
    g=pd.Series(y).groupby(d.day[a].values).agg(['sum','size']);tt=y.sum()/np.sqrt(((g['sum']-g['size']*y.mean())**2).sum())
    print(f"{n:46s}{len(y):5d} {y.mean():+.3f} PF{pf(y):.2f} WR{(y>0).mean():.0%} t{tt:.1f} {d.y[a&H].mean():+.2f}/{d.y[a&~H].mean():+.2f} безтоп3 {np.sort(y)[:-3].mean():+.2f} пік10+ {(d.pk[a]>=10).sum()}")
o=pd.Series(True,index=d.index)
for fn,ff in(('S30–S45',d.f<60),('M1+',d.f>=60),('усі S30+',o)):
    r(fn+': немає живої угоди',ff&(d.ppk<0));r(fn+': є жива угода',ff&(d.ppk>=0));r(fn+': жива, вже була 1R+',ff&(d.ppk>=1));r(fn+': була 2R+',ff&(d.ppk>=2));r(fn+': була 5R+',ff&(d.ppk>=5));r(fn+': була 1R+, зараз у плюсі',ff&(d.ppk>=1)&(d.pc>0));r(fn+': ще не була 1R',ff&(d.ppk>=0)&(d.ppk<1))
