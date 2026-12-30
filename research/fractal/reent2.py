# перезахід: після сигналу чекаємо відкат, далі новий сигнал у той самий бік на дрібнішому ТФ; стоп за новим дном або за старим
import sys,os;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
from exl import get
from ms2 import load
import ladder as LD
OLD=LD.OLD;T0=LD.T0;H=pd.read_pickle('his.pkl')
def fresh(d,B30,m,J,jb,sd,e,r,te,Z,CL):
    f0,lo,hi=Z[m][sd];E=sd*e;A=d.h.values if sd>0 else -d.l.values;ce,cc=CL[m];b=np.searchsorted(f0,J,side='right')
    for z in range(b-1,max(b-60,-1),-1):
        if hi[z]<=E+.3*r or lo[z]>E+.3*r: continue
        k0,k1=np.searchsorted(ce,[f0[z],J],side='right')
        if k1>k0 and (sd*cc[k0:k1]).max()>hi[z]: continue
        t=f0[z]
        if not(jb>t and A[t:jb].max()>=lo[z]): return 1
    return 0
def forming(B30,m,J,sd,e,r,te,d,st):
    t=pd.Timestamp(te[J-1]);b,en=B30;x=t.normalize()+pd.Timedelta(minutes=((t-t.normalize())//pd.Timedelta(minutes=m))*m);el=(t-x)/pd.Timedelta(minutes=m)
    if el<.4: return 0
    k=np.searchsorted(en,np.datetime64(x),side='right')-1          # остання закрита
    if k<1 or (np.datetime64(x)-en[k])>np.timedelta64(0,'m'): return 0
    g=(sd*(b.l.values if sd>0 else b.h.values)[k-1]);a=max(J-int(round(el*m/st)),0);h_=(d.h.values[a:J] if sd>0 else -d.l.values[a:J]).max();E=sd*e
    return int(g>h_+.2*r and g>=E+.3*r)
def one(a):
    k,s=a;sec=k=='sec';st=.25 if sec else 5 if k=='old' else 1
    if sec:
        z=np.load(f'sec/{s}_s15.npz');ix=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True));q=pd.DataFrame({c:z[c] for c in z.files if c!='t'},index=ix);q=q[~q.index.duplicated()].sort_index();q=q[q.index.dayofweek<5];d=q[['bo','bh','bl','bc']].set_axis(list('ohlc'),axis=1);sp=(q.ac-q.bc).values;b_=pd.Timedelta(seconds=15)
        try: old,_=get(OLD.get(s,s));old=old[(old.index<d.index[0])&(old.index>d.index[0]-pd.Timedelta(days=160))]
        except Exception: old=None
        B={}
        for u in LD.U:
            b=LD.bars(d,u*15)
            if old is not None and u>=20: b=pd.concat([LD.bars(old,u*15),b])
            if len(b)>=100: b=b[~b.index.duplicated()];b.index=T0+(b.index-T0)*4;B[u]=b
        X.STD={2,3,4,12,20,60,120,240,480,960};r=X.signals(B,[u for u in B if u<=240],since=np.datetime64(T0+(d.index[0]-T0)*4));r['rt']=LD.real(r.now);MF=4;scale=4;zz=(15,30)
    elif k=='old':
        d,co=get(s);d=d[~d.index.duplicated()].sort_index();b_=pd.Timedelta(minutes=5);sp=d.c.values*co;B={m:X.res(d,m) if m>5 else d for m in(5,10,15,30,60,120,240)};r=X.signals(B,[5,10,15,30,60]);r['rt']=pd.DatetimeIndex(r.now);MF=15;scale=1;zz=(30,60)
    else:
        d=load(k,s);b_=pd.Timedelta(minutes=1);co=1e-3 if s in('BTC','ETH','SOL') else 1e-4;sp=d.c.values*co;B={m:X.res(d,m) if m>1 else d for m in(1,2,3,5,10,15,30,60,120,240)};B={m:b for m,b in B.items() if len(b)>=100};r=X.signals(B,[m for m in B if m<=60]);r['rt']=pd.DatetimeIndex(r.now);MF=5;scale=1;zz=(15,30)
    r=r[~r.sweep.astype(bool)];te=(d.index+b_).values;h,l,c,o=(d[x].values for x in'hlco');n=len(d);good=r[r.blk==0].sort_values(['now','f'])
    Z={};CL={};BF={}
    for m in zz:
        b=LD.bars(d,m*60) if sec else B[m];en=(b.index+pd.Timedelta(minutes=m)).values;Z[m]={};BF[m]=(b,en)
        for sd in(1,-1):
            hh,ll=(b.h.values,b.l.values) if sd>0 else (-b.l.values,-b.h.values);kk=np.flatnonzero(hh[2:]<ll[:-2])+2;Z[m][sd]=(np.searchsorted(te,en[kk],side='left')+1,hh[kk],ll[kk-2])
        CL[m]=(np.searchsorted(te,en,side='left')+1,b.c.values)
    rj=np.searchsorted(te,good.rt.values,side='right');rf,rs,rl,re=good.f.values,good.sd.values,good.sl.values,good.e.values;LA={1:[],-1:[]};out=[]
    def res(J,sd,e,sl,Tm):   # e = реальна ціна входу з половиною спреду не рахуємо: спред окремо
        R=abs(e-sl);M=min(J+Tm,n);A,Bb,O=(h[J:M],l[J:M],o[J:M]) if sd>0 else (-l[J:M],-h[J:M],-o[J:M]);u=(A-sd*e)/R;v=(Bb-sd*e)/R;x=np.flatnonzero(v<=-1);st=x[0] if len(x) else 10**9;g=[]
        for T in(1,3,5):
            y=np.flatnonzero(u>=T);y=y[0] if len(y) else 10**9;g.append(T if y<st else(min(-1,(O[st]-sd*e)/R) if st<10**9 else (sd*c[M-1]-sd*e)/R))
        return g,st
    Tm=int(5*1440/st)
    for i in range(len(good)):
        J,f,sd,sl,e=rj[i],rf[i],rs[i],rl[i],re[i];R=abs(e-sl)
        if f<MF or J<3000 or J>n-200 or R<=0: continue
        if any(J-y<2880/st and abs(x-sl)<.25*R for x,y in LA[sd][-30:]): continue
        LA[sd].append((sl,J));w=min(30*int(max(f/st*(.25 if sec else 1),1)),4000);x=l[J-w:J] if sd>0 else -h[J-w:J];hit=np.flatnonzero(x<=sd*sl+.05*R);jb=J-w+(hit[-1] if len(hit) else int(np.argmin(x)))
        fr=max(fresh(d,None,m,J,jb,sd,e,R,te,Z,CL) for m in zz);fo=max(forming(BF[m],m,J,sd,e,R,te,d,st) for m in zz);g,stp=res(J,sd,e,sl,Tm);cs=sp[J-1]/R;row=[s,k,f/scale,good.rt.values[i],sd,fr,fo,cs,*g]
        # відкат ≥0.4R при цілому стопі, поки не дали +1R, протягом 60 свічок ТФ входу
        A,Bb=(h[J:J+60*int(f/(5 if k=='old' else 1))],l[J:J+60*int(f/(5 if k=='old' else 1))]) if sd>0 else (-l[J:J+60*int(f/(5 if k=='old' else 1))],-h[J:J+60*int(f/(5 if k=='old' else 1))]);dn=(Bb-sd*e)/R;up=(A-sd*e)/R;p=np.flatnonzero(dn<=-.4);y=np.flatnonzero(up>=1);p=p[0] if len(p) else 10**9;y=y[0] if len(y) else 10**9;row+=[float(p<y)]
        best=None
        if p<y:
            q0=np.searchsorted(rj,J+p+1,side='left');
            for z in range(q0,len(rj)):
                if rj[z]>J+60*int(f/(5 if k=='old' else 1)) or rj[z]>J+y: break
                if rs[z]!=sd or rf[z]>=f: continue
                if sd*(rl[z]-sl)<-.0*R-1e-12 or sd*(re[z]-e)>.25*R: continue     # старе дно ціле, ціна не гірша за перший вхід
                if J+stp<rj[z]: break
                best=z;break
        if best is None: row+=[np.nan]*10
        else:
            z=best;J2=rj[z]
            if J2>n-200: row+=[np.nan]*10
            else:
                e2=re[z];g1,_=res(J2,sd,e2,rl[z],Tm);g2,_=res(J2,sd,e2,sl,Tm);row+=[rf[z]/scale,sp[J2-1]/abs(e2-rl[z]),*g1,sp[J2-1]/abs(e2-sl),*g2,abs(e2-rl[z])/R]
        out.append(row)
    q=pd.DataFrame(out,columns='s k f now sd fr fo cs a1 a3 a5 pull rf rc b1 b3 b5 oc c1 c3 c5 rr'.split());print(k,s,len(q),flush=True);return q
if __name__=='__main__':
    from exl import COST,N
    K=[('old',x) for x in list(COST)+list(N)] if sys.argv[1]=='old' else [('sec',f[:-8]) for f in sorted(os.listdir('sec'))]+[tuple(x) for x in H[H.k!='sec'][['k','s']].drop_duplicates().values]
    with Pool(2,maxtasksperchild=1) as p: q=pd.concat(p.map(one,K,chunksize=1),ignore_index=True)
    q.to_pickle(f'reent_{sys.argv[1]}.pkl')
