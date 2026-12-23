"""Драбина ТФ: для кожного кандидата — де є це дно (bot) і де FVG у нозі ще відкрита (op), на КОЖНІЙ хвилині M1..H1 і вище."""
import sys;sys.path.insert(0,'/home/claude/wtf')
import numpy as np,pandas as pd,fractal as X
def zak(o,h,l,c,sd,i,k,t,R,atr):
    '''якість закріпу; усе в напрямку угоди'''
    H,Lo,K,O=(h,l,c,o) if sd>0 else(-l,-h,-c,-o);sw=0;sp=0
    pv=[j for j in range(max(k+1,i-15),i-1) if H[j]>H[j-1] and H[j]>=H[j+1]]
    for j in pv:
        if H[i]>H[j] and K[i]<=H[j]: sw=1
        if j<i-2 and H[i-1]>H[j] and K[i-1]<=H[j]: sp=1
    rg=max(H[i]-Lo[i],1e-12);return ((K[i]-t)/atr,(K[i]-t)/R,i-k,sw,sp,(K[i]-O[i])/rg,(H[i]-K[i])/rg,len(pv),R/atr)
ALL=list(range(1,61))+[75,90,120,150,180,240,360]
def cand(B,entry):
    E,F,W=X.setup(B);MS=sorted(B);WB,OWN,LB,AGE,MERGE,BACK,Z=X.WB,X.OWN,X.LB,X.AGE,X.MERGE,X.BACK,X.Z
    low=lambda g,sd:B[g].l.values if sd>0 else -B[g].h.values
    zone={};zo={};ml={}
    for g in MS:
        for sd in(1,-1):
            s=pd.Series(sd*W[g]);zone[g,sd]=s.rolling(WB).min().values<=-Z;zo[g,sd]=s.rolling(OWN).min().values<=-Z;ml[g,sd]=pd.Series(low(g,sd)).rolling(WB).min().values
    out=[]
    for f in entry:
        b=B[f];c=b.c.values;AT=pd.Series(b.h.values-b.l.values).rolling(14).mean().values;OO,HH,LL=b.o.values,b.h.values,b.l.values;lt=b.index.values.astype('datetime64[ns]');hi=[g for g in MS if g>f];KX={g:np.searchsorted(E[g],E[f],side='right')-1 for g in hi}
        for sd in(1,-1):
            L,K=low(f,sd),sd*c;lm=pd.Series(L).rolling(LB).min().values;az=zo[f,sd].copy()
            for g in hi: k=KX[g];az|=np.where(k>=0,zone[g,sd][np.maximum(k,0)],False)
            js,tp=F[f][sd][:2];used=-1
            for i in np.flatnonzero(az[60:]&(K[60:]>K[59:-1]))+60:
                s=max(i-AGE,0);k=s+int(np.argmin(L[s:i+1]))
                if k==used or L[k]>lm[k]+1e-12: continue
                g=np.searchsorted(js,min(k+2,i))-1
                if g<0 or js[g]<k-3: continue
                t=tp[g];n=1
                while g>0 and js[g]-js[g-1]<=MERGE and js[g-1]>=k-BACK: g-=1;t=max(t,tp[g]);n+=1
                if not(K[i]>t and K[i-1]<=t): continue
                used=k;now,SL,e=E[f][i],L[k],K[i];R=e-SL;bot=0;op=0;near=np.inf
                if zo[f,sd][i]: bot|=1
                for a,q in enumerate(hi,1):
                    x=KX[q][i]
                    if x>WB and zone[q,sd][x] and (ml[q,sd][x]<=SL+.15*R or lt[k]>=E[q][x]): bot|=1<<a
                    J,T,Bt,t0,t1=F[q][sd];x1=np.searchsorted(t0,now,side='right');x0=max(x1-60,0);w=(t1[x0:x1]>now)&(T[x0:x1]>e)
                    if w.any():
                        near=min(near,max((Bt[x0:x1][w].min()-e)/R,0))
                        if (J[x0:x1][w]>=x-BACK).any(): op|=1<<a
                if bot: out.append((f,now,sd,sd*e,sd*SL,bot,op,near,n)+zak(OO,HH,LL,c,sd,i,k,t,R,AT[i]))
    return pd.DataFrame(out,columns='f now sd e sl bot op near nf mA mR age sw sp body wick npv RA'.split()).sort_values(['now','f']).reset_index(drop=True)
def judge(r,tfs,use,gap=None,top=360):
    """use — які ТФ враховуємо; gap — скільки поспіль ТФ без дна дозволено в драбині (None = будь-які)."""
    base=np.zeros(len(r),int);blk=np.zeros(len(r),int)
    for z,(f,bo,op) in enumerate(zip(r.f.values,r.bot.values,r.op.values)):
        L=[f]+[g for g in tfs if g>f];b=0;miss=0;B_=0;bo=int(bo);op=int(op)
        for a,q in enumerate(L):
            if q>top: break
            if a and q not in use: continue
            if bo>>a&1: b=q;miss=0
            elif b or gap is not None:
                miss+=1
                if gap is not None and miss>gap and b: break
        if not b: base[z]=0;blk[z]=-1;continue
        for a,q in enumerate(L):
            if a and q in use and q<=b and op>>a&1: B_=q
        base[z]=b;blk[z]=B_
    return base,blk
