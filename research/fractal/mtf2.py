# МУЛЬТИТФ-цикл: кампанія = сетап зі старшим дном B (стоп за ним). Поки жива: зустрічна вершина на дрібнішому ТФ → вихід; нове дно на дрібнішому → повернення.
import sys,os;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,ctypes as C,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
from exl import get
from ms2 import load
import ladder as LD
Lz=C.CDLL('/home/claude/w/z.so');I=lambda a:np.ascontiguousarray(a,dtype=np.int64).ctypes.data_as(C.c_void_p);D=lambda a:np.ascontiguousarray(a,dtype=np.float64).ctypes.data_as(C.c_void_p)
H=pd.read_pickle('his.pkl');T0=LD.T0
def prep(k,s):
    if k=='sec':
        z=np.load(f'sec/{s}_s15.npz');ix=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True));q=pd.DataFrame({c:z[c] for c in z.files if c!='t'},index=ix);q=q[~q.index.duplicated()].sort_index();q=q[q.index.dayofweek<5];d=q[['bo','bh','bl','bc']].set_axis(list('ohlc'),axis=1);sp=(q.ac-q.bc).values;st=.25
        B={}
        for u in LD.U:
            b=LD.bars(d,u*15)
            if len(b)>=100: b=b[~b.index.duplicated()];b.index=T0+(b.index-T0)*4;B[u]=b
        X.STD={2,3,4,12,20,60,120,240,480,960};r=X.signals(B,list(B));r['rt']=LD.real(r.now);r['f']/=4;r['base']/=4;Z={m/4:LD.bars(d,m*15) for m in B}
    else:
        if k=='old': d,co=get(s);d=d[~d.index.duplicated()].sort_index();st=5;M=(5,10,15,20,30,45,60,120,240,480,1440)
        else: d=load(k,s);co=1e-3 if s in('BTC','ETH','SOL') else 1e-4;st=1;M=(1,2,3,5,10,15,20,30,45,60,120,240,480)
        sp=d.c.values*co;B={m:X.res(d,m) if m>st else d for m in M};B={m:b for m,b in B.items() if len(b)>=100};r=X.signals(B,[m for m in B if m<=240]);r['rt']=pd.DatetimeIndex(r.now);Z=B
    return d,sp,st,r[(r.blk==0)&~r.sweep.astype(bool)].sort_values(['now','f']).reset_index(drop=True),Z
def one(a):
    k,s=a;d,sp,st,r,Z=prep(k,s);te=(d.index+pd.Timedelta(minutes=st)).values;h,l,c=d.h.values,d.l.values,d.c.values;n=len(d);J=np.searchsorted(te,r.rt.values,side='right');sd,sl,bs,f=r.sd.values,r.sl.values,r.base.values.astype(float),r.f.values.astype(float);ct=(r.lvl.values*0)
    # зони проти сторони sd: старт, кінець (закриття тілом), край, перший дотик
    ZN={1:[],-1:[]}
    for m,b in Z.items():
        if m<2*st: continue
        en=(b.index+pd.Timedelta(minutes=m)).values
        for g in(1,-1):
            hh,ll,cc=(b.h.values,b.l.values,b.c.values) if g>0 else (-b.l.values,-b.h.values,-b.c.values);A=h if g>0 else -l;j=np.flatnonzero(hh[2:]<ll[:-2])+2;lo,hi=hh[j],ll[j-2];cl=np.full(len(j),len(b)-1)
            for x,y in enumerate(j): w=np.flatnonzero(cc[y+1:y+300]>hi[x]);cl[x]=y+1+w[0] if len(w) else min(y+300,len(b)-1)
            S=np.searchsorted(te,en[j],side='left')+1;E=np.searchsorted(te,en[cl],side='left')+1;t1,t2,t3=(np.zeros(len(j),np.int64) for _ in range(3));Lz.ev(C.c_long(len(j)),C.c_long(n),I(S),I(E),D(lo),D(hi),D(A),*(v.ctypes.data_as(C.c_void_p) for v in(t1,t2,t3)))
            ok=t1<=n;ZN[g].append(np.c_[S[ok],E[ok],lo[ok],hi[ok],t1[ok],np.full(ok.sum(),m)])
    for g in ZN: x=np.concatenate(ZN[g]);ZN[g]=x[np.argsort(x[:,4])]                     # за часом дотику
    last={1:[],-1:[]};ev=[];rt=[];camp=[];ret={};cap=int(10*1440/st)
    for i in range(len(r)):
        j,g,s0,b0=J[i],sd[i],sl[i],bs[i];e=c[j-1] if j>0 else 0;R=g*(e-s0)
        if j<3000 or j>n-300 or R<=0 or b0<3*st or R/e<1.5e-4: continue
        if any(j-y<2880/st and abs(x-s0)<.25*R for x,y in last[g][-30:]): continue
        last[g].append((s0,j));w=int(min(max(40*b0/st,50),4000,j));x=l[j-w:j] if g>0 else -h[j-w:j];hh=np.flatnonzero(x<=g*s0+.05*R);jb=j-w+(hh[-1] if len(hh) else int(np.argmin(x)))
        lim=min(j+cap,n);v=np.flatnonzero((l[j:lim]<=s0) if g>0 else (h[j:lim]>=s0));je=j+v[0] if len(v) else lim-1;stop=len(v)>0
        i1=np.searchsorted(J,je,side='right');q=np.arange(i+1,i1);op=q[sd[q]==-g];big=op[bs[op]>=b0]
        if len(big) and J[big[0]]<=je: je=J[big[0]]-1 if J[big[0]]>j else j;stop=False;op=op[J[op]<=je]
        camp.append((j,je,g,b0,i));pe=s0 if stop else c[je];t_=0;cp=[(i,j)]
        for o in op:                                                                       # зустрічні вершини на дрібніших ТФ
            jo=J[o]
            if jo<=t_ or jo<=j+1 or jo>=je: continue
            po=c[jo-1];top=g*sl[o];zz=ZN[g];a=np.searchsorted(zz[:,4],[jb,jo+1]);y=zz[a[0]:a[1]];y=y[(y[:,1]>jo-1)&(y[:,2]<=top)&(y[:,3]>=top-.1*R)] if len(y) else y;zt=y[:,5].max() if len(y) else 0.
            ba=q[(sd[q]==g)&(J[q]>jo)&(J[q]<je)&(bs[q]<=max(bs[o],f[o])*1.01)];ba=ba[g*(sl[ba]-s0)>=-1e-12] if len(ba) else ba
            if len(ba): bi=ba[0];pb=c[J[bi]-1];jr=J[bi]
            else: bi=-1;pb=pe;jr=je
            ev.append((s,k,r.rt[o],b0,f[i],g,bs[o],f[o],g*(po-e)/R,zt,g*(po-pb)/R,g*(po-pe)/R,sp[jo-1]/R,bi>=0,(jr-jo)*st,R/e));t_=jr
            if bi>=0:                                                                      # повернення як окрема угода зі своїм стопом
                r2=g*(pb-sl[bi])
                if r2/e<1e-4: continue
                if bi not in ret or ret[bi][0]<b0: ret[bi]=(b0,zt,g*(po-pb)/R)
                continue
                m2=min(jr+cap//2,n);u=(g*(h if g>0 else l)[jr:m2]-g*pb)/r2;vv=(g*(l if g>0 else h)[jr:m2]-g*pb)/r2;z=np.flatnonzero(vv<=-1);z=z[0] if len(z) else 10**9;G=[]
                for T in(1,3,5): y1=np.flatnonzero(u>=T);y1=y1[0] if len(y1) else 10**9;G.append(T if y1<z else -1. if z<10**9 else g*(c[m2-1]-pb)/r2)
                rt.append((s,k,r.rt[bi],b0,g,bs[bi],zt,(g*(po-pb))/R,sp[jr-1]/r2,*G))
    # усі сетапи однаково: вхід на відкритті, гепи, своп
    o=d.o.values;rng=np.random.default_rng(1);hr=np.asarray(d.index.hour);U=[];LL={1:[],-1:[]};cm=np.array(camp,float).reshape(-1,5)
    def sim(jx,g,sx,R,cs):
        E=g*o[jx];m2=min(jx+int(10*1440/st),n);u=(g*(h if g>0 else l)[jx:m2]-E)/R;v=(g*(l if g>0 else h)[jx:m2]-E)/R;z=np.flatnonzero(v<=-1);z=z[0] if len(z) else 10**9;G=[]
        for T in(1,3,5,10):
            y=np.flatnonzero(u>=T);y=y[0] if len(y) else 10**9;x=T if y<z else(min(-1,(g*o[jx+z]-E)/R) if z<10**9 else (g*c[m2-1]-E)/R);G.append(x-min(y,z,m2-jx)*st/1440*.7e-4*o[jx]/R)
        return G
    vol=pd.Series(h-l).rolling(int(1440/st),min_periods=50).mean().values;RT=dict(ret)
    for i in range(len(r)):
        j,g,s0=J[i],sd[i],sl[i]
        if j<3000 or j>n-300: continue
        R=g*(o[j]-s0)
        if R/o[j]<1e-4: continue
        isr=i in RT
        if not isr:
            if any(j-y<2880/st and abs(x-s0)<.25*R for x,y in LL[g][-30:]): continue
        LL[g].append((s0,j));al=cm[(cm[:,0]<j)&(cm[:,1]>j)&(cm[:,2]==g)&(cm[:,3]>=2*bs[i])] if len(cm) else cm;cls=2 if isr else 1 if len(al) else 0;B0=RT[i][0] if isr else (al[:,3].max() if len(al) else 0)
        U.append((s,k,r.rt[i],g,f[i],bs[i],cls,B0,RT[i][1] if isr else np.nan,RT[i][2] if isr else np.nan,sp[j-1]/R,R/o[j],*sim(j,g,s0,R,0)))
        if isr:                                                                            # монетка: той самий час доби, та сама кампанія-сторона, стоп у волатильності
            for _ in range(4):
                jj=int(rng.integers(3000,n-300));q=np.flatnonzero(hr[jj:jj+3000]==hr[j]);jj+=int(q[0]) if len(q) else 0
                if jj>n-300: continue
                R2=R*vol[jj]/vol[j-1];U.append((s,k,d.index[jj],g,f[i],bs[i],9,B0,np.nan,np.nan,sp[jj-1]/R2,R2/o[jj],*sim(jj,g,0,R2,0)))
    print(k,s,len(U),flush=True);return U
if __name__=='__main__':
    from exl import COST,N
    w=sys.argv[1];K=[('old',x) for x in list(COST)+list(N)] if w=='old' else [tuple(x) for x in H[H.k!='sec'][['k','s']].drop_duplicates().values]
    with Pool(2,maxtasksperchild=1) as p: o=p.map(one,K,chunksize=1)
    pd.DataFrame([y for x in o for y in x],columns='s k now sd f b cls B zt dep cs rel g1 g3 g5 g10'.split()).to_pickle(f'mtf2_{w}.pkl')
