import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import pandas as pd,numpy as np,fractal as X
q=pd.read_pickle('d720.pkl');c=pd.read_csv('dec_set.csv',parse_dates=['now']);assert len(q)==len(c) and (q.s.values==c.s.values).all() and (q.now.values==c.now.values).all() and np.allclose(q.peak,c.peak);q['взяти']=c['взяти'].astype(bool).values;q=q.sort_values('now',kind='stable').reset_index(drop=True);w=q['взяти'].values;print(len(q),w.sum())
for n,m in(('взяті',w),('пропущені',~w)):
    a=q[m];p=a.peak;print(n,len(a),'≥1R',(p>=1).sum(),'сума піків усіх',p.sum().round(0),'сума піків ≥1R',p[p>=1].sum().round(0),'середній пік переможця',p[p>=1].mean().round(2),'медіана',p[p>=1].median().round(2),'≥3',(p>=3).sum(),'≥5',(p>=5).sum(),'≥10',(p>=10).sum(),'≥20',(p>=20).sum());print(a.nlargest(5,'peak')[['now','s','f','sd','e','sl','peak']].to_string(index=False))
# вихід і час для цілей; OKX: ціна входу/виходу з графіка bid без спреду + комісія
D={}
for s in q.s.unique():
    z=np.load(f'sec/{s}_s15.npz');d=pd.DataFrame({k:z[k] for k in('bo','bh','bl','bc')},index=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True)));d=d[~d.index.duplicated()].sort_index();D[s]=d[d.index.dayofweek<5]
rec=[]
for r in q.itertuples():
    d=D[r.s];j=d.index.searchsorted(r.now);j2=min(j+57600,len(d));sd=r.sd;e=d.bo.values[j];R=sd*(e-r.sl)
    if R<=0: rec.append(None);continue
    H,L=(d.bh.values[j:j2],d.bl.values[j:j2]) if sd>0 else (d.bl.values[j:j2],d.bh.values[j:j2]);u=sd*(H-e)/R;v=sd*(L-e)/R;o=sd*(d.bo.values[j:j2]-e)/R;cl=sd*(d.bc.values[j:j2]-e)/R;z=np.flatnonzero(v<=-1);z=z[0] if len(z) else 10**9;g={}
    pk=max(u[:min(z,len(u)-1)+1].max(),0) if z else 0;ip=int(np.argmax(u[:min(z,len(u)-1)+1]));T_=d.index.values[j:j2];g['c']=(pk*.95 if pk>=1 else (-1 if z<10**9 else cl[-1]),T_[ip] if pk>=1 else T_[min(z,len(u)-1)])
    for T in(1,2,3,5,10):
        y=np.flatnonzero(u>=T);y=y[0] if len(y) else 10**9;g[T]=(T,T_[y]) if y<z else ((min(-1,o[z]),T_[z]) if z<10**9 else (cl[-1],T_[-1]))
    rec.append((R/e,g))
ok=np.array([x is not None for x in rec]);rel=np.array([x[0] if x else np.nan for x in rec]);q['rel']=rel;print('стоп % ціни: медіана',np.nanmedian(rel)*100,'квартилі',np.nanquantile(rel,[.25,.75])*100)
def run(m,T,fee,risk=.01,real=False,lev=None):
    ii=np.flatnonzero(m&ok);ev=[];out=[]
    for i in ii:
        x,t=rec[i][1][T];f=fee/rel[i];
        if real=='prop': x={1:q.n1R,2:q.n2,3:q.n3R,5:q.n5R,10:q.n10}[T][i];f=(.06 if q.s[i]=='XAUUSD' else 0 if q.s[i] in('NAS100','US500','GER40') else 5e-5)/q.R[i]
        elif real: x={1:q.n1R,2:q.n2,3:q.n3R,5:q.n5R,10:q.n10}[T][i];f=0
        out.append((q.now[i].to_datetime64(),t,x-f,i))
    eq=1000.;op={};E=[(a,1,k) for k,(a,b,x,i) in enumerate(out)]+[(max(b,a+np.timedelta64(1,'s')),0,k) for k,(a,b,x,i) in enumerate(out)];E.sort(key=lambda t:(t[0],t[1]));pk=1000;dd=0;feeusd=0
    for t,o_,k in E:
        if o_: op[k]=eq*risk
        else:
            eq+=op.pop(k)*out[k][2];eq=max(eq,0);pk=max(pk,eq);dd=max(dd,1-eq/pk)
    y=np.array([x[2] for x in out]);pf=y[y>0].sum()/-y[y<0].sum();return f"n{len(y)} WR {(y>0).mean():.0%} PF {pf:.2f} сер {y.mean():+.2f}R сума {y.sum():+.0f}R → ${eq:,.0f} просадка {dd:.0%}"
for nm,m in(('ВЗЯТІ 251',w),('УСІ 719',np.ones(len(q),bool)),('ПРОПУЩЕНІ',~w)):
    print('\n==',nm)
    for lab,fee,real in(('без витрат',0,False),('реальний спред (Dukascopy)',0,True),('ПРОП спред+комісія',0,'prop'),('OKX тейкер+тейкер 0.10%',.001,False),('OKX мейкер+мейкер 0.04%',.0004,False)):
        for T in(1,3,5)+(() if real else ('c',)): print(f"{lab:28s} ціль {T}: {run(m,T,fee,.01,real)}")
print('комісія OKX 0.1% у R: медіана взяті',np.nanmedian(.001/rel[w]),'частка угод з комісією ≤0.1R',(0.001/rel[w]<=.1).mean(),'≤.2',(0.001/rel[w]<=.2).mean());print(q[w].groupby('s').rel.median().mul(100).round(3).to_dict())
for cap in(.1,.2,.33): m=w&(0.001/rel<=cap);print('взяті, комісія ≤',cap,run(m,1,.001),'|3R',run(m,3,.001),'|5R',run(m,5,.001))
