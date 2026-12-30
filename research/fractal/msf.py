from msp import *
def hold2(r,a=2,H=72,lock=(),ex=10**9):
    n=len(r['c']);p=np.r_[0,r['p'][:-1]];S=np.where(p>=a,0.,-1.)
    for q,v in lock: S=np.where(p>=q,np.maximum(S,v if v>=1 else p*v),S)
    S=np.maximum.accumulate(S);z=np.flatnonzero(r['l']<=S);k=z[0] if len(z) else 10**9;e=min(np.searchsorted(r['tt'],H*3600),n-1,ex);kk=min(k,e);y=min(S[k],r['h'][k]) if k<=e else r['c'][e];t1=r['u']+r['tt'][kk]
    return y-r['co']-(t1//86400-r['u']//86400)*r['swR'],kk
def capped(T,f,sel,N,byday=None):   # не більше N відкритих доборів на ринок і бік
    L=[];op={}
    for r in T:
        if not f(r): continue
        o=[x for x in op.get((r['s'],r['sd']),[]) if x>r['u']]
        if len(o)>=N: op[r['s'],r['sd']]=o;continue
        w,(y,k)=sel(r);x=r['u']+r['tt'][k];o.append(x);op[r['s'],r['sd']]=o;L.append((r['u'],x,w,y,k,r))
    return L
G=lambda r:r['core']==0 and r['lp']>=0 and r['lc']>0 and r['s'] in IDX+['XAUUSD']
K=lambda r:r['core']==1 and not r['knife']
def withex(mode,T):
    # точний вихід: повний зворотний сетап із дном M15+ (після 1R)
    i=0
    X={}
    for s in MK:
        E=pickle.load(open(f'ms_{mode}_{s}.pkl','rb'))[1]
        for b in(300,900,3600): X[s,b]=E[(E.typ==1)&(E.base>=b)&(E.pk>=1)].groupby('tid').k.min()
    for r in T:
        for b in(300,900,3600): r[f'x{b}k']=X[r['s'],b].get(r['tid'],10**9)
    return T
if __name__=='__main__':
    TT={m:withex(m,tr(m)) for m in('dec','aut')}
    for mode,T in TT.items():
        print('\n==',mode)
        for nm,f in {'тримати 72г':lambda r:hold2(r),'вихід: зворотний дно M5+':lambda r:hold2(r,ex=r['x300k']),'вихід: зворотний дно M15+':lambda r:hold2(r,ex=r['x900k']),'вихід: зворотний дно H1+':lambda r:hold2(r,ex=r['x3600k']),'M15+ і після 10R стоп 50% піку':lambda r:hold2(r,ex=r['x900k'],lock=[(10,.5)]),'M15+ і після 20R стоп 50% піку':lambda r:hold2(r,ex=r['x900k'],lock=[(20,.5)]),'M15+ і після 10R стоп 5R':lambda r:hold2(r,ex=r['x900k'],lock=[(10,5)]),'M15+ і після 5R стоп 2R':lambda r:hold2(r,ex=r['x900k'],lock=[(5,2)])}.items():
            for N in(99,3): stats(capped(T,G,lambda r:(.25,f(r)),N),f'добори {nm}, макс {N}')
        for wa in(.1,.15,.25):
            for N in(99,3,2):
                L=book(T,lambda r:[(.5,hold(r,2,72,r['kb']))] if K(r) else [])+capped(T,G,lambda r:(wa,hold2(r,ex=r['x900k'],lock=[(20,.5)])),N);stats(sorted(L,key=lambda a:a[0]),f'РАЗОМ 0.5% + {wa}%, макс {N}')
    # чи справді важить «жива угода в плюсі»: мітку переставляємо цілими групами ринок-день-бік
    rg=np.random.default_rng(3)
    for nm,m2 in(('dec',['dec']),('aut',['aut']),('разом',['dec','aut'])):
        q=[(m+r['s'],r['u']//86400,r['sd'],r['lp']>=0 and r['lc']>0,hold2(r,ex=r['x900k'])[0]) for m in m2 for r in TT[m] if r['core']==0]
        d=pd.DataFrame(q,columns='s d g a y'.split());obs=d.y[d.a].mean()-d.y[~d.a].mean();gr=d.groupby(['s','d','g']);c=gr.ngroup().values;fr=d.a.groupby(c).mean();P=[]
        for _ in range(3000):
            u=pd.Series(rg.permutation(fr.values)).values[c];w=u;P.append((d.y*w).sum()/w.sum()-(d.y*(1-w)).sum()/(1-w).sum())
        w=fr.values[c];o2=(d.y*w).sum()/w.sum()-(d.y*(1-w)).sum()/(1-w).sum();print(nm,'за живою',round(d.y[d.a].mean(),2),int(d.a.sum()),'інші',round(d.y[~d.a].mean(),2),int((~d.a).sum()),'p',np.mean(np.array(P)>=o2))
