import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,lzma,pickle,glob,fractal as X,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
H=pd.read_pickle('his.pkl');NB=1<<20
def raw(s):
    o=pickle.loads(lzma.decompress(b''.join(open(f,'rb').read() for f in sorted(glob.glob(f'/home/claude/rf2/foot/{s}USDT.*')))));o['m']=np.cumsum(o['dm'].astype('int64'));return o
def one(s):
    if not glob.glob(f'/home/claude/rf2/foot/{s}USDT.*'): return None
    o=raw(s);m,b,by,se=o['m'],o['b'].astype('int64'),o['buy'].astype(float),o['sel'].astype(float);bm=o['bt']//60000;bp=(np.log(o['bp'])+12)/2e-4;bu=o['bu'].astype(float)
    z=np.load(f'flow/{s}.npz');t=z['t']//60;ix=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True)).values;PC=z['c'].astype(float);hi,lo=z['h'].astype(float),z['l'].astype(float)
    k='XAUUSD' if s=='XAU' else s;q=H[(H.s==k)&(H.k!='sec')].reset_index(drop=True);out=[]
    J=np.searchsorted(ix,(q.now-pd.Timedelta(minutes=1)).values,side='right')-1          # остання закрита хвилина
    for i,(j,sd,e,sl,R,f,ba) in enumerate(zip(J,q.sd,q.e,q.sl,q.R,q.f,q.base)):
        if j<1500 or t[j]<m[0]+1440 or t[j]>m[-1] or abs((q.now[i]-pd.Timestamp(ix[j])).total_seconds())>180: continue
        off=PC[j]-e if s=='XAU' else 0.;E=(np.log(e+off)+12)/2e-4;S=(np.log(sl+off)+12)/2e-4;r=abs(E-S)
        if r<2: continue
        W=int(np.clip(30*max(ba,f),60,1440));a=j-W+1;x=(lo[a:j+1] if sd>0 else -hi[a:j+1]);lv=sd*(sl+off)+.05*R;hit=np.flatnonzero(x<=lv);jb=a+(hit[-1] if len(hit) else len(x)-1-np.argmin(x[::-1]))     # хвилина дна: остання, що торкалась рівня стопа
        while jb>a and x[jb-a-1]<x[jb-a]: jb-=1
        T1=t[j]+1
        def sl_(t0,t1): u,v=np.searchsorted(m,[t0,t1]);p=sd*(b[u:v]+.5-E)/r;return p,(by[u:v] if sd>0 else se[u:v]),(se[u:v] if sd>0 else by[u:v]),b[u:v]
        p,B,A,bb=sl_(t[a],T1);tot=(B+A).sum()                                               # B = за нас, A = проти
        if tot<=0: continue
        F={};zone=(p<=-.75)&(p>=-1.2);zv=(B+A)[zone].sum();F['обсяг на дні / вся зона']=zv/tot;F['продавці на дні, частка']=A[zone].sum()/max(zv,1)
        F['поглинання: продали на дні / усі продажі']=A[zone].sum()/max(A.sum(),1)
        # свічка дна (±1 хв)
        pb,Bb,Ab,b0=sl_(t[max(jb-1,0)],t[jb]+2);
        if len(pb)==0: continue
        w=pb.min();v1=Ab[pb<=w+1.01/r].sum();v2=Ab[(pb>w+1.01/r)&(pb<=w+4.01/r)].sum()/3;F['виснаження: продажі на краю / вище']=np.log((v1+1)/(v2+1));F['дельта хвилини дна']=(Bb.sum()-Ab.sum())/max((Bb+Ab).sum(),1)
        ref=(B+A).sum()/W;F['сплеск обсягу на дні']=np.log(((Bb+Ab).sum()/3+1)/(ref+1))
        # рух від дна до входу
        pc,Bc,Ac,bc=sl_(t[jb]+1,T1);tc=(Bc+Ac).sum();F['дельта від дна до входу']=(Bc.sum()-Ac.sum())/max(tc,1);F['хвилин від дна / ТФ']=(j-jb)/max(f,1);F['зусилля: обсяг відскоку на хвилину']=np.log((tc/max(j-jb,1)+1)/(ref+1))
        pe,Be,Ae,_=sl_(T1-f,T1);F['дельта свічки закріпу']=(Be.sum()-Ae.sum())/max((Be+Ae).sum(),1)
        def stack(bq,Bq,Aq,sg):                                                              # діагональні дисбаланси 3:1, найдовший ряд
            if len(bq)<4: return 0,np.nan
            l0,h0=bq.min(),bq.max();n=h0-l0+1
            if n>4000: return 0,np.nan
            y=np.bincount(bq-l0,Bq,n);k_=np.bincount(bq-l0,Aq,n);
            if sd<0: y,k_=y[::-1],k_[::-1]
            g=(y[1:]>3*k_[:-1])&(y[1:]>0) if sg>0 else (k_[:-1]>3*y[1:])&(k_[:-1]>0);mx=c=0
            for h in g: c=c+1 if h else 0;mx=max(mx,c)
            return mx,g.mean()
        mx,av=stack(bc,Bc,Ac,1);F['ряд дисбалансів покупців']=mx;F['частка дисбалансів покупців']=av;up=p>0;mx,av=stack(bb[up],B[up],A[up],-1);F['ряд дисбалансів продавців над входом']=mx
        # дивергенція дельти: попереднє дно в межах 1R вище → нове дно, а продажів сумарно
        u,v=np.searchsorted(m,[t[a],t[jb]+1]);dl=sd*(by[u:v]-se[u:v]);F['дельта падіння']=dl.sum()/max((by[u:v]+se[u:v]).sum(),1)
        h=max((jb-a)//2,1);jp=a+np.argmin(x[:h]) if h>5 else a;u=np.searchsorted(m,t[jp]);F['дивергенція дельти до минулого дна']=sd*(by[u:v]-se[u:v]).sum()/max((by[u:v]+se[u:v]).sum(),1)+.0
        # великі угоди (верхній 1% дня)
        u,v=np.searchsorted(bm,[t[a],T1]);P_=sd*(bp[u:v]-E)/r;U=sd*bu[u:v];g=np.abs(U).sum();zz=P_<=-.6;F['великі на дні: купівля−продаж']=U[zz].sum()/max(np.abs(U[zz]).sum(),1);F['великі, частка на дні']=np.abs(U[zz]).sum()/max(g,1);F['великі, загалом']=U.sum()/max(g,1);ac=bm[u:v]>t[jb];F['великі у відскоку']=U[ac].sum()/max(np.abs(U[ac]).sum(),1)
        # профіль обсягу 24 год
        p,B,A,bb=sl_(T1-1440,T1);V=B+A;q_=V.sum();n0=bb.min();hs=np.bincount(bb-n0,V);pk=sd*(np.argmax(np.convolve(hs,np.ones(5),'same'))+n0+.5-E)/r;F['POC доби, R від входу']=np.clip(pk,-20,20);F['об’єм над входом до +1R']=V[(p>0)&(p<=1)].sum()/q_;ab,be=V[(p>0)&(p<=1)].sum(),V[(p<=0)&(p>=-1)].sum();F['пустота над входом проти під ним']=np.log((ab+1)/(be+1));F['доля об’єму вище входу']=V[p>0].sum()/q_
        F['застряглі продавці: продажі 0…−1R за добу']=A[(p<=0)&(p>=-1)].sum()/max(A.sum(),1);F['дельта доби']=(B.sum()-A.sum())/q_
        out.append((i,*F.values()));N=list(F)
    r=pd.DataFrame(out,columns=['i']+N).join(q[['s','f','now','sd','e','sl','R','pk','open','base','hour']],on='i');print(s,len(q),len(r),flush=True);return r
if __name__=='__main__':
    S=['XAU','XAG','QQQ','SPY','CL','NVDA','TSLA','AAPL','GOOGL','META','AMZN','MSTR','IWM','EWJ','PAXG','SOL','ETH','BTC'] if len(sys.argv)<2 else sys.argv[1:]
    with Pool(2) as p: r=[x for x in p.map(one,S,chunksize=1) if x is not None]
    pd.concat(r,ignore_index=True).to_pickle('fp.pkl' if len(sys.argv)<2 else 'fp_t.pkl')
