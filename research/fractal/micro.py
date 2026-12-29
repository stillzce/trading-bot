import sys,os;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
def one(s):
    z=np.load(f'sec/{s}_s15.npz');ix=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True));q=pd.DataFrame({k:z[k] for k in z.files if k!='t'},index=ix);q=q[~q.index.duplicated()].sort_index();q=q[q.index.dayofweek<5];d=q[['bo','bh','bl','bc']].set_axis(list('ohlc'),axis=1)
    B={m:X.res(d,m) for m in X.CHECK};B={m:b for m,b in B.items() if len(b)>=70};r=X.signals(B,[m for m in X.ENTRY if m in B]);r=r[(r.blk==0)&~r.sweep.astype(bool)&(r.now>=pd.Timestamp('2026-12-02'))].sort_values(['now','f'],ascending=[True,False])
    T=(d.index+pd.Timedelta(seconds=15)).values;h,l,c,o=(d[k].values for k in'hlco');sp=(q.ac-q.bc).values;rv=pd.Series(np.abs(np.diff(c,prepend=c[0]))).rolling(1200,min_periods=300).mean().shift(1).values;La={1:[],-1:[]};out=[]
    for x in r.itertuples():
        t=np.datetime64(x.now);j=int(np.searchsorted(T,t,side='right'));R=abs(x.e-x.sl);sd=x.sd
        if j<1500 or j>=len(T)-240 or not rv[j-1]>0: continue
        a=La[sd]
        if any(abs(y-x.sl)<.25*R and t-u<np.timedelta64(24,'h') for y,u in a[-30:]): continue
        a.append((x.sl,t));H=20000
        if sd>0: e=q.ac.values[j-1];hi,lo,cl=q.bh.values[j:j+H]-e,q.bl.values[j:j+H]-e,q.bc.values[j:j+H]-e;sl=x.sl-e
        else: e=q.bc.values[j-1];hi,lo,cl=e-q.al.values[j:j+H],e-q.ah.values[j:j+H],e-q.ac.values[j:j+H];sl=e-x.sl
        hi,lo,cl=hi/R,lo/R,cl/R;st=np.flatnonzero(lo<=sl/R);op=not len(st);st=st[0] if len(st) else len(hi);pk=max(hi[:st].max(),0) if st else 0
        W=min(max(int(x.base)*4*30,160),6000,j-10);seg=l[j-W:j] if sd>0 else -h[j-W:j];k=j-W+int(np.argmin(seg));p=sd*c;P=lambda i:p[max(i,0)];v=rv[j-1]
        path=lambda a_,b_:np.abs(np.diff(c[max(a_,0):b_])).sum()+1e-12;n=j-k;F=max(int(x.f)*4,4)
        f=dict(s=s,now=x.now,f=x.f,base=x.base,sd=sd,cs=sp[j-1]/R,pk=pk,open=op,st=st,Rv=R/v,dur=n*1./W,
          fall20=(P(k-20)-P(k))/v/20**.5,fall80=(P(k-80)-P(k))/v/80**.5,falleff=(P(k-40)-P(k))/path(k-40,k+1),accel=((P(k-8)-P(k))/8-(P(k-40)-P(k-8))/32)/v,
          bounce4=(P(min(k+4,j-1))-P(k))/R,bounce20=(P(min(k+20,j-1))-P(k))/R,upeff=(P(j-1)-P(k))/path(k,j),
          retest=float(((l[k+4:j] if sd>0 else -h[k+4:j])<=(seg.min()+.15*R)).mean()) if n>8 else 0,lastimp=(P(j-1)-P(j-1-4))/R,confeff=(P(j-1)-P(j-1-F))/path(j-1-F,j),confspeed=(P(j-1)-P(j-1-F))/v/F**.5,pull=(max(p[k:j])-P(j-1))/R,
          act=np.abs(np.diff(c[j-20:j])).mean()/v,spr=sp[j-1]/np.median(sp[j-1200:j]),sprbot=sp[max(k-1,0):k+2].max()/np.median(sp[j-1200:j]),hour=x.now.hour)
        for w in(4,8,20,40): f[f'p{w}']=cl[min(w,len(cl))-1];f[f'lo{w}']=lo[:w].min();f[f'hi{w}']=hi[:w].max()
        out.append(f)
    return pd.DataFrame(out)
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,[f[:-8] for f in os.listdir('sec')],chunksize=1),ignore_index=True)
    q=q.sort_values('now').reset_index(drop=True);q.to_pickle('micro.pkl');q['y']=(q.pk>=1)*1.;q['day']=q.now.dt.date;print('сетапів',len(q),'≥1R',round(q.y.mean(),3))
    F=[c for c in q if c not in('s','now','f','base','sd','pk','open','st','y','day') and not c[:2] in('p4','p8','p2','lo','hi')];cut=q.now.quantile(.55);tr=q.now<cut;print('межа',cut,len(F),F)
    rk=q.groupby('s')[F].rank(pct=True);R=[]
    for c in F:
        row=[c]
        for m in(tr,~tr): a,b=q.y[m&(rk[c]>=.7)],q.y[m&(rk[c]<=.3)];row+=[a.mean(),b.mean(),(a.mean()-b.mean())/np.sqrt(.25/len(a)+.25/len(b))]
        R.append(row)
    R=pd.DataFrame(R,columns='ознака верх низ t верх_п низ_п t_п'.split());print(R.reindex(R.t.abs().sort_values(ascending=False).index).round(3).to_string(index=False))
    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.ensemble import HistGradientBoostingClassifier as HG
    from sklearn.metrics import roc_auc_score as A
    for nm,mk in(('логіт',LR(C=.03,max_iter=500)),('дерева',HG(max_iter=60,learning_rate=.05,max_leaf_nodes=6,min_samples_leaf=40))):
        p=mk.fit(rk[F][tr].fillna(.5),q.y[tr]).predict_proba(rk[F][~tr].fillna(.5))[:,1];y=q.y[~tr];top=p>=np.quantile(p,.7);print(nm,'AUC на перевірці',round(A(y,p),3),'верхні 30%:',f'{y[top].mean():.1%}','решта',f'{y[~top].mean():.1%}',top.sum())
    print('\nПІСЛЯ входу: де ціна через w і скільки з ще живих дійде до 1R; монетка=(x+1)/2')
    for w in(4,8,20,40):
        al=(q.st>=w)&(q[f'hi{w}']<1)
        for a,b in((-1,-.4),(-.4,-.1),(-.1,.1),(.1,.4),(.4,1)):
            m=al&(q[f'p{w}']>a)&(q[f'p{w}']<=b)
            if m.sum()>25: print(f'{w*15//60} хв {a}..{b}R n{m.sum()} дійшло {q.y[m].mean():.0%} монетка {((q[f"p{w}"][m]+1)/2).mean():.0%}')
