import pickle,numpy as np,pandas as pd,itertools,sys
MK=['EURUSD','GBPUSD','XAUUSD','AUDUSD','NZDUSD','USDCAD','NAS100','US500','GER40']
def policies(mode):
    b=30 if mode=='dec' else 60;m5=300
    X={}
    s=lambda E,m:(E.typ==0)&(E.m==m)
    X['База: S30 з 1R, M5 з 6R']=lambda E:(s(E,b)&(E.pk>=1)&(E.pk<6))|(s(E,m5)&(E.pk>=6))
    X['S30 з 1R завжди']=lambda E:s(E,b)&(E.pk>=1)
    X['M5 з 1R']=lambda E:s(E,m5)&(E.pk>=1)
    X['не виходити']=lambda E:E.pk<-99
    for nm,h in {'M5 на піку':['hot300'],'M15 на піку':['hot900'],'H1 на піку':['hot3600'],'M5 або M15 на піку':['hot300','hot900'],'M15 або H1 на піку':['hot900','hot3600'],'M5, M15 або H1 на піку':['hot300','hot900','hot3600']}.items():
        for m in(b,60,m5) if b==30 else(60,m5): X[f'розворот {"S30" if m==30 else "M%d"%(m//60)} лише коли {nm}']=(lambda m,h:lambda E:s(E,m)&(E.pk>=1)&(E[h]>=60).any(axis=1))(m,h)
    X['S30: нижче середньої M5']=lambda E:s(E,b)&(E.pk>=1)&(E.ab300<0)
    X['S30: нижче середньої M15']=lambda E:s(E,b)&(E.pk>=1)&(E.ab900<0)
    X['S30: далеко (2R+) над середньою M15']=lambda E:s(E,b)&(E.pk>=1)&(E.ab900>2)
    X['повний зворотний M1+']=lambda E:(E.typ==1)&(E.m>=60)&(E.pk>=1)
    X['повний зворотний S30+']=lambda E:(E.typ==1)&(E.m>=30)&(E.pk>=1)
    X['повний зворотний, дно M5+']=lambda E:(E.typ==1)&(E.base>=300)&(E.pk>=1)
    X['повний зворотний, дно M15+']=lambda E:(E.typ==1)&(E.base>=900)&(E.pk>=1)
    X['S30 з 1R, далі повний з 3R']=lambda E:(s(E,b)&(E.pk>=1)&(E.pk<3))|((E.typ==1)&(E.m>=60)&(E.pk>=3))
    X['S30 з 1R, далі M5+M15 на піку з 3R']=lambda E:(s(E,b)&(E.pk>=1)&(E.pk<3))|(s(E,b)&(E.pk>=3)&(E.hot300>=60)&(E.hot900>=60))
    return X
def stops(r):   # назва -> шлях стопу
    n=len(r['c']);p=np.r_[0,r['p'][:-1]];o=np.full(n,-1.,'f4');y={'за дном':o}
    y['у 0 після 1R']=np.where(p>=1,0,o);y['у 0 після 2R']=np.where(p>=2,0,o)
    for a in('own30','own60'): y['за дном добору '+('S30+' if a[-2:]=='30' else 'M1+')]=np.maximum.accumulate(r[a])
    for a,l in(('sw300','дно M5 (30 хв)'),('sw900','дно M15 (1.5 год)')):
        for q in(1,2,4): y[f'{l} після {q}R']=np.maximum.accumulate(np.where(p>=q,np.maximum(r[a],-1),o))
    return y
def ev(mode,keep=None):
    P=policies(mode);out=[];meta=[]
    for s in MK:
        rows,E=pickle.load(open(f'ms_{mode}_{s}.pkl','rb'));F={}
        for n,f in P.items(): F[n]=E[f(E)].groupby('tid').k.min()
        for r in rows:
            n=len(r['c']);c,h,l=r['c'],r['h'],r['l'];a={}
            for sn,S in stops(r).items():
                S=np.minimum(S,1e9);z=np.flatnonzero(l<=S);k=z[0] if len(z) else 10**9
                sv=min(S[k],h[k]) if k<n else None
                for pn in P:
                    x=F[pn].get(r['tid'],10**9)
                    if x<k: y=c[x];t=x
                    elif k<n: y=sv;t=k
                    else: y=c[-1];t=n-1
                    a[pn+' | '+sn]=y-r['co'];a[('t',pn+' | '+sn)]=r['tt'][min(t,n-1)]
            out.append(a);meta.append({k:v for k,v in r.items() if not isinstance(v,np.ndarray)})
    return pd.DataFrame(meta),pd.DataFrame(out)
if __name__=='__main__':
    for m in('dec','aut'):
        M,Y=ev(m);pickle.dump((M,Y),open(f'msev_{m}.pkl','wb'),protocol=4);print(m,Y.shape)
