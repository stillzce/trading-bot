# на якому кроці входити: той самий низ, вхід одразу / коли закріпився ще й на M3, M5, M15 (стоп той самий, за дном)
import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
d=pd.read_pickle('d720.pkl');sp={};out=[]
for s in d.s.unique():
    z=np.load(f'sec/{s}_s15.npz');D=pd.DataFrame({c:z[c] for c in z.files if c!='t'},index=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True)));D=D[~D.index.duplicated()].sort_index();D=D[D.index.dayofweek<5]
    b=X.res(D[['bo','bh','bl','bc']].set_axis(list('ohlc'),axis=1),1);B={m:X.res(b,m) if m>1 else b for m in(1,2,3,4,5,6,10,15,20,30,60)};B={m:x for m,x in B.items() if len(x)>=70};a=X.signals(B,list(B));T=D.index.values
    def run(t,sd,sl):
        j=np.searchsorted(T,np.datetime64(t));j2=min(j+57600,len(D))
        if j2-j<200: return None
        e=D.ao.values[j] if sd>0 else D.bo.values[j];R=sd*(e-sl)
        if R<=0: return None
        H,L,O,C=(D[c].values[j:j2] for c in(('bh','bl','bo','bc') if sd>0 else('al','ah','ao','ac')));u,v,o,c=(sd*(x-e)/R for x in(H,L,O,C));z=np.flatnonzero(v<=-1);z=z[0] if len(z) else 10**9;g=[]
        for k in(1,3,5): y=np.flatnonzero(u>=k);y=y[0] if len(y) else 10**9;g.append(k if y<z else(min(-1,o[z]) if z<10**9 else c[-1]))
        return [float((D.ao.values[j]-D.bo.values[j])/R),*g]
    for x in d[d.s==s].itertuples():
        w=run(x.now,x.sd,x.sl);
        if w: out.append((x.Index,0,x.now,0,*w))
        k=a[(a.sd==x.sd)&(a.now>x.now)&(a.now<=x.now+pd.Timedelta(hours=12))&((a.sl-x.sl).abs()<.25*x.R)]
        for m in(3,5,15,30):
            q=k[k.f>=m]
            if x.f>=m or not len(q): continue
            t=q.now.iloc[0];i,j=np.searchsorted(T,[np.datetime64(x.now),np.datetime64(t)]);lo=D.bl.values[i:j].min() if x.sd>0 else -D.bh.values[i:j].max()
            if x.sd*x.sl>=lo: continue
            w=run(t,x.sd,x.sl)
            if w: out.append((x.Index,m,t,(q.e.iloc[0]-x.e)*x.sd/x.R,*w))
o=pd.DataFrame(out,columns='i m now late cs g1 g3 g5'.split());o['day']=o.now.dt.date
st=lambda y,w:f"{y.mean():+.2f}(t{y.sum()/np.sqrt((y.groupby(w).sum()**2).sum()):+.1f})"
for m in(0,3,5,15,30):
    a=o[o.m==m];print('одразу' if m==0 else f'чекаємо закріп M{m}+',len(a),f"до1R {(a.g1>0).mean():.0%} витрати {a.cs.median():.2f}R запізнення {a.late.median():.1f}R",'чисто 1/3/5R',st(a.g1,a.day),st(a.g3,a.day),st(a.g5,a.day))
    if m: b=o[(o.m==0)&o.i.isin(a.i)];print('    ці ж самі, але вхід одразу',st(b.g1,b.day),st(b.g3,b.day),st(b.g5,b.day))
b=o[(o.m==0)&~o.i.isin(o.i[o.m>0])];print('старшого підтвердження не було',len(b),st(b.g1,b.day),st(b.g3,b.day))
