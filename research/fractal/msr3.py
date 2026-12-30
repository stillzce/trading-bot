# межа ризику, де угода зі стопом у нулі вже не займає ризик; просадка рахунку по закритих і нижче старту
from msf import *
def go(T,wc,wa,cap,ds,N=99,a2=2):
    L=[];op=[]
    for r in T:
        k=K(r);g=G(r) and wa>0
        if not(k or g): continue
        w=wc if k else wa;u=r['u'];day=u//86400
        if sum(x[1] for x in op if x[0]>u and x[6]>u)+w>cap: continue
        if g and sum(1 for x in op if x[0]>u and x[3:6]==(r['s'],r['sd'],1))>=N: continue
        if sum(x[2] for x in op if day*86400<=x[0]<=u)<=-ds: continue
        y,kk=hold(r,2,72,r['kb']) if k else hold2(r,ex=r['x900k']);e=u+r['tt'][kk];q=np.searchsorted(r['p'],2);fr=u+r['tt'][q] if q<len(r['tt']) else 10**12
        op=[x for x in op if x[0]>u-90000]+[(e,w,w*y,r['s'],r['sd'],int(g),fr)];L.append((u,e,w,y,kk,r))
    return L
def extra(L):
    q=pd.Series([a[2]*a[3] for a in L],index=[a[1] for a in L]).sort_index().cumsum();d=(np.maximum(q.cummax(),0)-q).max();print(f"      по закритих: просадка {d:.1f}%, найнижче від старту {min(q.min(),0):.1f}%")
if __name__=='__main__':
    TT={m:withex(m,tr(m)) for m in('dec','aut')};pickle.dump(TT,open('ms_TT.pkl','wb'),protocol=4)
    for wc,wa in((.25,0),(.25,.05),(.25,.1),(.25,.15)):
        for cap,ds in((99,99),(1.5,99),(1.,99),(1.5,1.5)):
            for m,T in TT.items(): L=go(T,wc,wa,cap,ds);stats(L,f'{m} {wc}+{wa} ризик≤{cap} день −{ds}');extra(L)
