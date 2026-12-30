import sys,os;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,ctypes as C,fractal as X,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
Lb=C.CDLL('/home/claude/w/cnt.so');i6=lambda a:np.ascontiguousarray(a,np.int64);f8=lambda a:np.ascontiguousarray(a,np.float64);P=lambda a:a.ctypes.data_as(C.c_void_p);l_=C.c_long
def feats(d,s,start=None):
    n=len(d);h,l,c=(f8(d[k].values) for k in'hlc');te=(d.index+pd.Timedelta(minutes=1)).values
    B={m:X.res(d,m) if m>1 else d for m in X.CHECK};B={m:b for m,b in B.items() if len(b)>=70};al=X.signals(B,[m for m in X.ENTRY if m in B]);al=al[~al.sweep.astype(bool)].sort_values(['now','f'],ascending=[True,False]).reset_index(drop=True)
    al['j']=np.searchsorted(te,al.now.values,side='right');r=al[al.blk==0]
    v=pd.Series(np.abs(np.diff(c,prepend=c[0]))).rolling(1440,min_periods=300).mean().shift(1).values
    La={1:[],-1:[]};keep=[]
    for x in r.itertuples():
        R=abs(x.e-x.sl);a=La[x.sd];t=np.datetime64(x.now)
        if x.j<3000 or x.j>n-60 or not v[x.j-1]>0 or R/x.e<1.5e-4: continue
        if any(abs(y-x.sl)<.25*R and t-u<np.timedelta64(48,'h') for y,u in a[-30:]): continue
        a.append((x.sl,t));keep.append(x.Index)
    q=al.loc[keep,['f','now','sd','e','sl','base','near','j','seen']].copy();q['s']=s;q['R']=(q.e-q.sl).abs()
    # результат
    pk=[];op=[]
    for e,R,sd,j in zip(q.e,q.R,q.sd,q.j):
        hh,ll=h[j:j+20000],l[j:j+20000];up,dn=((hh-e)/R,(ll-e)/R) if sd>0 else ((e-ll)/R,(e-hh)/R);k=np.flatnonzero(dn<=-1);op.append(not len(k));k=k[0] if len(k) else len(up);pk.append(max(up[:k].max(),0) if k else 0.)
    q['pk'],q['open']=pk,op
    # WaveTrend старших ТФ на закритій свічці
    W={}
    for m in(1,3,5,15,30,60,120,240):
        if m in B: en=(B[m].index+pd.Timedelta(minutes=m)).values;i=np.searchsorted(en,q.now.values,side='right')-1;w=np.asarray(X.wt(B[m]))[np.maximum(i,0)]*q.sd.values;W[m]=np.where(m>q.f.values,w,np.nan);q[f'wt{m}']=w
    A=np.stack([W[m] for m in W if m>=5],1);q['early']=np.nansum(A<=-60,1);q['hot']=np.nansum(A>=60,1);q['htf']=np.nanmean(A,1)
    # вже підтверджене старше/раніше те саме дно; зустрічний сетап; невдалі спроби
    aj,as_,asl,af,ab=(al[k].values for k in('j','sd','sl','f','blk'));ae=al.e.values;late=[];opp=[];fail=[];oppn=[]
    for x in q.itertuples():
        i=np.searchsorted(aj,x.j,side='left');k=slice(max(i-1500,0),i);J=aj[k];same=(as_[k]==x.sd)&(np.abs(asl[k]-x.sl)<=.25*x.R)&(J>x.j-20000);late.append(float((x.j-J[same].min()) if same.any() else 0)/max(x.f,1))
        o=(as_[k]==-x.sd)&(af[k]<=max(x.f,3))&(J>x.j-max(6*x.f,30));o&=x.sd*(asl[k]-x.e)>0;opp.append(float(o.any()));oppn.append(float((o&(ab[k]==0)).any()))
        z=(as_[k]==x.sd)&(ab[k]==0)&(J>x.j-max(24*x.f,240))&~same;z&=x.sd*(asl[k]-x.sl)>.1*x.R;fail.append(len(np.unique(np.round(asl[k][z]/x.R*4))) if z.any() else 0)
    q['late'],q['opp'],q['oppv'],q['fail']=late,opp,oppn,fail
    q['low']=[float(any(m in(y if isinstance(y,(list,tuple,set)) else [y]) for m in(1,2,3))) for y in q.seen]
    # живі FVG проти
    for m in(1,3,5,15,30):
        if m not in B: continue
        b=B[m];en=np.searchsorted(te,(b.index+pd.Timedelta(minutes=m)).values,side='left')+1
        for sd in(1,-1):
            hh,ll,cc=(f8(b.h.values),f8(b.l.values),f8(b.c.values)) if sd>0 else (f8(-b.l.values),f8(-b.h.values),f8(-b.c.values));k=i6(np.flatnonzero(hh[2:]<ll[:-2])+2);lo,hi=f8(hh[k]),f8(ll[k-2]);kd=np.zeros(len(k),np.int64);Lb.death(l_(len(k)),l_(len(b)),P(k),P(hi),P(cc),l_(600),P(kd));Bn=i6(en[k]);E=i6(np.where(kd<len(b),en[np.minimum(kd,len(b)-1)],n+9));ix=q.index[q.sd==sd];num,nr=np.zeros(len(ix)),np.zeros(len(ix))
            T_,p_,w_=i6(q.j[ix].values),f8(sd*q.e[ix].values),f8(q.R[ix].values);Lb.cnt(l_(len(ix)),l_(len(k)),P(T_),P(p_),P(w_),P(Bn),P(E),P(lo),P(hi),l_(300*m),P(num),P(nr));q.loc[ix,f'n{m}']=num;q.loc[ix,f'd{m}']=nr
    j=q.j.values;q['Rv']=q.R/v[j-1]
    for w in(60,240,1440): a=np.maximum(j-1-w,0);path=np.r_[0,np.cumsum(np.abs(np.diff(c)))];net=c[j-1]-c[a];q[f'er{w}']=np.abs(net)/(path[j-1]-path[a]+1e-12);q[f'mv{w}']=q.sd*net/v[j-1]/w**.5
    F=np.maximum(q.f.values,1);q['conf']=q.sd*(c[j-1]-c[j-1-F])/v[j-1]/F**.5
    mx=pd.Series(h).rolling(1440).max().values[j-1];mn=pd.Series(l).rolling(1440).min().values[j-1];q['pos']=np.where(q.sd>0,(q.e-mn)/(mx-mn),(mx-q.e)/(mx-mn));q['hour']=q.now.dt.hour
    if start is not None: q=q[q.now>=start]
    return q.drop(columns=['seen'])
def load(k):
    kind,s=k
    if kind=='flow': z=np.load(f'flow/{s}.npz');d=pd.DataFrame({c:z[c].astype(float) for c in'ohlc'},index=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True)))
    elif kind=='sec': z=np.load(f'sec/{s}_s15.npz');d=pd.DataFrame({c:z['b'+c].astype(float) for c in'ohlc'},index=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True)));d=d[~d.index.duplicated()].sort_index();d=X.res(d,1)
    else:
        from month import lm
        d=lm(s)
    d=d[~d.index.duplicated()].sort_index();d=d[(d.index.dayofweek<5)&(d.o>0)][list('ohlc')];q=feats(d,s);q['k']=kind;print(kind,s,len(q),round((q.pk>=1).mean(),3),flush=True);return q
if __name__=='__main__':
    K=[('m1',s) for s in('EURUSD','GBPUSD','XAUUSD')]+[('flow',f[:-4]) for f in sorted(os.listdir('flow')) if f[:-4] not in('XAU',)]+[('sec',f[:-8]) for f in sorted(os.listdir('sec'))]
    with Pool(2) as p: q=pd.concat(p.map(load,K,chunksize=1),ignore_index=True)
    q.to_pickle('his.pkl');print(q.shape)
