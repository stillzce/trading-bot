# Supply & demand + вікно старшого ТФ. Правила записано до розрахунку (31.12)
import sys,numpy as np,pandas as pd,pickle,importlib,warnings,time;warnings.filterwarnings('ignore')
from multiprocessing import Pool
ema=lambda x,n:pd.Series(x).ewm(span=n,adjust=False).mean().values
PER=('2014-01-01','2022-01-01')
LONG=['US500','NAS100','GER40','US30','JP225','UK100','XAUUSD','OIL','EURUSD','GBPUSD']
def zones(t,o,h,l,c,m):
    """demand-зони (для supply подати дзеркальні ціни). t — початок бару, m — сек. -> lo,hi,створена,перший дотик,злам,atr"""
    n=len(c);pc=np.r_[c[0],c[:-1]];a=ema(np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc))),14);sm=(h-l<=a)&(abs(c-o)<=.5*a);Z=[];last=-1
    for i in range(20,n-1):
        if not sm[i] or sm[i+1]: continue
        k=i
        while k-1>last and i-k<3 and sm[k-1]: k-=1
        top=max(np.maximum(o[k:i+1],c[k:i+1]).max(),0*0+np.maximum(o[k:i+1],c[k:i+1]).max());A=a[i]
        for q in range(i+1,min(i+4,n)):
            if c[q]-top>=2*A:
                lo=min(l[k:i+1].min(),l[i+1]);s=q+1;tb=l[s:]<=top;bk=c[s:]<lo;x=np.flatnonzero(tb)[:1];y=np.flatnonzero(bk)[:1]
                Z.append((lo,top,t[q]+m,t[s+x[0]] if len(x) else 1<<60,t[s+y[0]]+m if len(y) else 1<<60,A));last=i;break
            if c[q]<l[k:i+1].min(): break
    return np.array(Z,float).reshape(-1,6)
def barsH(d,m):   # d: o,h,l,c з індексом у сек.
    n=d.index.values;k=n//m;i=np.flatnonzero(np.r_[True,k[1:]!=k[:-1]]);j=np.r_[i[1:]-1,len(d)-1];return pd.DataFrame({'o':d.o.values[i],'h':np.maximum.reduceat(d.h.values,i),'l':np.minimum.reduceat(d.l.values,i),'c':d.c.values[j]},index=k[i]*m)
def one(a):
    mode,s=a;t0=time.time();ms=importlib.import_module('ms_ind' if mode=='ind' else 'ms');import lad as LD;sec=ms.secs
    if mode=='long':
        sys.path.insert(0,'/home/claude/z');from b15l import npz  # noqa
    if mode=='long':
        f={'US500':'newdata/USA500IDXUSD','NAS100':'newdata/USATECHIDXUSD','GER40':'newdata/DEUIDXEUR','JP225':'newdata/JPNIDXJPY','XAUUSD':'newdata/XAUUSD','OIL':'newdata/LIGHTCMDUSD','US30':'unseen/USA30IDXUSD_2014_2026','UK100':'unseen/GBRIDXGBP_2014_2026','EURUSD':'fxdata/EURUSD','GBPUSD':'fxdata/GBPUSD','US2000':'unseen/USSC2000IDXUSD_2014_2026','FRA40':'unseen/FRAIDXEUR_2014_2026','EU50':'unseen/EUSIDXEUR_2014_2026','AUS200':'unseen/AUSIDXAUD_2014_2026','HK50':'unseen/HKGIDXHKD_2014_2026'}[s]
        d=npz('/home/claude/'+f+'_m5.npz');d=d[(d.index>=PER[0])&(d.index<PER[1])&((d.h!=d.l)|(d.c!=d.o))];ny=d.index.tz_localize('UTC').tz_convert('America/New_York').tz_localize(None)+pd.Timedelta(hours=7);d.index=ny;d=d[~d.index.duplicated()];d=d[d.index.dayofweek<5]
        sp=dict(US500=.8,NAS100=.9,GER40=.8,US30=.8,JP225=2,UK100=1.5,XAUUSD=1.5,OIL=5,EURUSD=1.,GBPUSD=1.3,US2000=2.5,FRA40=1.5,EU50=3,AUS200=2.5,HK50=4)[s]*1e-4*d.c.values;D=pd.DataFrame({'b'+c:d[c].values for c in'ohlc'},index=sec(d.index));base=300
        for c in'ohlc': D['a'+c]=D['b'+c]+sp
        cm=0.
    else: D,base=ms.load(s,mode);cm=0. if mode=='ind' else ms.CM.get(s,5e-5)
    n=D.index.values;m0={15:30,60:60,300:300}[base];LD.SEC=sorted({m0,300});R0=LD.opp(D[['bo','bh','bl','bc']],base)
    if mode=='long': F=ms.full(D,base);F=F[F.blk==0];q=F.sort_values('f').drop_duplicates(['u','sd'],keep='last').sort_values('u');q=pd.DataFrame(dict(u=q.u,sd=q.sd,sl=q.sl,base=q.base//60));q=q[q.u>=n[0]+100*86400]
    else:
        f=dict(dec='d720.pkl',aut='nine.pkl',ind='sd2.pkl')[mode];q=pd.read_pickle(f);q=q[q.s==(ms.AL.get(s,s) if mode=='aut' else s)];q=q[q.now<('2026-08-31' if mode=='ind' else '2026-11-28' if mode=='aut' else '2027')]
        q=q[~((q.mv1440<-.2)&(q.wt60<-15)&(q.wt30<10))];q=pd.DataFrame(dict(u=sec(pd.DatetimeIndex(q.now)),sd=q.sd.values,sl=q.sl.values,base=q.base.values)).sort_values('u')
    # історія для старших ТФ
    d1=D[['bo','bh','bl','bc']].copy();d1.columns=list('ohlc')
    if mode in('dec','aut'):
        H=pd.read_pickle('/home/claude/z/base.pkl')[0][s];h=H[['o','h','l','c']].copy();h.index=sec(pd.DatetimeIndex(H.ny));h=h[~h.index.duplicated()].sort_index();x=barsH(d1,3600);z=x.index.intersection(h.index);r=float((x.c[z]/h.c[z]).median()) if len(z) else 1.;h=h[h.index<x.index[5]]*r;hist=pd.concat([h[h.index>h.index[-1]-400*86400],x[x.index>=x.index[5]]])
    else: hist=barsH(d1,3600)
    bo,bh,bl,bc,ao,ah,al,ac=(D[c].values for c in('bo','bh','bl','bc','ao','ah','al','ac'));ZZ={};WN={}
    for g in(1,-1):
        for m in(60,180,300,900,1800,3600,14400,86400):
            if m<base: continue
            b=barsH(hist if m>=3600 else d1,m);O,HH,LL,C=((b.o,b.h,b.l,b.c) if g>0 else(-b.o,-b.l,-b.h,-b.c));ZZ[g,m]=zones(b.index.values,O.values,HH.values,LL.values,C.values,m)
        for m in(14400,43200,86400):
            b=barsH(hist,m);O,HH,LL,C=(x.values for x in((b.o,b.h,b.l,b.c) if g>0 else(-b.o,-b.l,-b.h,-b.c)));w=g*ms.X.wt(b);nn=len(C)
            gp=np.r_[False,False,LL[:-2]>HH[2:]];lv=pd.Series(np.where(gp,np.r_[np.nan,np.nan,LL[:-2]],np.nan)).ffill(limit=30).values;zn=pd.Series(w).rolling(12,min_periods=1).min().values<=-60
            k=np.flatnonzero(zn[1:]&(C[1:]>lv[1:])&(C[:-1]<=lv[:-1]))+1;WN[g,m]=(b.index.values[k]+m,pd.Series(LL).rolling(20,min_periods=1).min().values[k])
    def man(j,e,sl,g,hold,xt):
        R=g*(e-sl);days=15 if hold else 3;j2=min(np.searchsorted(n,n[j]+days*86400),len(n));h,l,c,o=((bh,bl,bc,bo) if g>0 else(-al,-ah,-ac,-ao));h,l,c,o=((x[j:j2]-g*e)/R for x in(h,l,c,o))
        p=np.maximum.accumulate(h);S=np.where(np.r_[0,p[:-1]]>=2,0,-1.);z=np.flatnonzero(l<=S);k=z[0] if len(z) else 10**9;x=len(c)-1
        if hold: x=min(x,max(np.searchsorted(n[j:j2],xt),0)) if xt<=n[j2-1] else x
        else:
            for m,a0,b0 in((m0,1,6),(300,6,1e9)):
                v=R0[m,g][0];v=v[(v>n[j])&(v<=n[j2-1])];w=np.searchsorted(n[j:j2],v);w=w[(p[w]>=a0)&(p[w]<b0)]
                if len(w): x=min(x,w[0])
        y=min(S[k],max(o[k],l[k])) if k<=x else c[x];kk=min(k,x);nt=n[j+kk]//86400-n[j]//86400;return y-cm/R-nt*2e-4*abs(e)/R,p[kk]
    out=[]
    for r in q.itertuples():
        g=int(r.sd);j=np.searchsorted(n,r.u)
        if j+30>=len(n): continue
        e=ao[j] if g>0 else bo[j];R=g*(e-r.sl)
        if R<=0 or (ao[j]-bo[j]+cm)/R>.2: continue
        P=g*r.sl;j0=np.searchsorted(n,r.u-2*86400);lw=(bl if g>0 else -ah)[j0:j];jl=j0+int(np.argmin(lw)) if len(lw) else j;tl=n[jl];P=min(P,lw.min()) if len(lw) and abs(lw.min()-P)<.3*R else P
        d=dict(mode=mode,s=s,u=r.u,sd=g,base=int(r.base),cost=(ao[j]-bo[j]+cm)/R)
        same=min((60,180,300,900,1800,3600),key=lambda m:abs(m-max(r.base*60,base)))
        def inz(m):
            Z=ZZ[g,m]
            if not len(Z): return 0
            ok=(Z[:,2]<=tl)&(Z[:,4]>r.u)&(P<=Z[:,1]+.1*Z[:,5])&(P>=Z[:,0]-.25*Z[:,5])
            if not ok.any(): return 0
            return 2 if (ok&(Z[:,3]>=tl-6*m)).any() else 1
        d['z_same']=inz(same) if (g,same) in ZZ else 0
        for m in(900,1800,3600,14400,86400): d[f'z{m//60}']=inz(m) if m>same else -1
        # зона проти попереду
        for m in(900,3600,14400):
            Z=ZZ[-g,m];o_=9e9
            if len(Z): ok=(Z[:,2]<=r.u)&(Z[:,4]>r.u)&(-Z[:,1]>=g*e);o_=((-Z[ok,1]-g*e)/R).min() if ok.any() else 9e9
            d[f'a{m//60}']=o_
        # вікно
        xt=1<<60;wn=0
        for m in(14400,43200,86400):
            t_,lo=WN[g,m];tx=WN[-g,m][0];i=np.searchsorted(t_,r.u,side='right')-1;on=0
            if i>=0 and r.u-t_[i]<=30*m:
                nx=tx[tx>t_[i]];nx=nx[0] if len(nx) else 1<<60;a0=np.searchsorted(n,t_[i]);mn=(bl if g>0 else -ah)[a0:j].min() if a0<j else 9e9
                if nx>r.u and mn>=lo[i]: on=1;xt=nx if m==14400 or xt==1<<60 else max(xt,nx);wn+=1
            d[f'w{m//3600}']=on
            t2,lo2=WN[-g,m];i=np.searchsorted(t2,r.u,side='right')-1;d[f'v{m//3600}']=int(i>=0 and r.u-t2[i]<=30*m and not ((WN[g,m][0]>t2[i])&(WN[g,m][0]<=r.u)).any())
        if not wn: tx=WN[-g,14400][0];tx=tx[tx>r.u];xt=tx[0] if len(tx) else 1<<60
        d['y'],d['pk']=man(j,e,r.sl,g,0,0);d['h'],d['hp']=man(j,e,r.sl,g,1,xt);out.append(d)
    return mode,s,out,round(time.time()-t0)
if __name__=='__main__':
    import ms,ms_ind;J=[('dec',s) for s in ms.MK]+[('aut',s) for s in ms.MK]+[('ind',s) for s in ms_ind.MK]+[('long',s) for s in LONG];L=[]
    with Pool(2,maxtasksperchild=1) as p:
        for m,s,o,t in p.imap_unordered(one,J): L+=o;print(m,s,len(o),t,end=' · ',flush=True);pd.to_pickle(L,'sdz_part.pkl')
    pd.DataFrame(L).to_pickle('sdz.pkl')
