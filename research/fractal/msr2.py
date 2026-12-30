# денний стоп і межа відкритого ризику
from msf import *
def run2(T,wc,wa,cap,dstop,N=3,ex='x900k',lock=(),noadds=False,Ka=K):
    L=[];op=[]   # (час виходу, ризик, результат*вага, ринок, бік, добір)
    for r in T:
        k=Ka(r);g=G(r) and not noadds
        if not(k or g): continue
        w=wc if k else wa;u=r['u'];day=u//86400
        if sum(x[1] for x in op if x[0]>u)+w>cap: continue
        if g and sum(1 for x in op if x[0]>u and x[3:]==(r['s'],r['sd'],1))>=N: continue
        if sum(x[2] for x in op if day*86400<=x[0]<=u)<=-dstop: continue
        y,kk=hold(r,2,72,r['kb']) if k else hold2(r,ex=r[ex],lock=lock);e=u+r['tt'][kk];op=[x for x in op if x[0]>u-90000]+[(e,w,w*y,r['s'],r['sd'],int(g))];L.append((u,e,w,y,kk,r))
    return L
if __name__=='__main__':
    TT={m:withex(m,tr(m)) for m in('dec','aut')}
    for mode,T in TT.items():
        print('\n==',mode)
        for wc,wa in((.25,0),(.25,.1),(.25,.15),(.3,.1),(.5,.15)):
            for cap,ds in((99,99),(1.5,1.),(1.,1.),(1.,.75)):
                if wa==0 and cap==1.5: continue
                stats(run2(T,wc,wa,cap,ds,noadds=wa==0),f'перші {wc} добори {wa} | разом ≤{cap}% день −{ds}%')
    rg=np.random.default_rng(3)
    for m in('dec','aut'):
        q=[(r['s'],r['u']//86400,r['sd'],r['lp']>=0 and r['lc']>0,hold2(r,ex=r['x900k'])[0]) for r in TT[m] if r['core']==0]
        d=pd.DataFrame(q,columns='s d g a y'.split());c=d.groupby(['s','d','g']).ngroup().values;fr=d.a.groupby(c).mean();f=lambda w:(d.y*w).sum()/w.sum()-(d.y*(1-w)).sum()/(1-w).sum();o=f(fr.values[c]);P=[f(rg.permutation(fr.values)[c]) for _ in range(3000)];print(m,'за плюсовою',round(d.y[d.a].mean(),2),round(pf(d.y[d.a].values),2),int(d.a.sum()),'інші',round(d.y[~d.a].mean(),2),round(pf(d.y[~d.a].values),2),int((~d.a).sum()),'p',np.mean(np.array(P)>=o),'серія стопів',max(len(list(v)) for k,v in __import__('itertools').groupby((d.y[d.a]<=0).values) if k),'10R+',(d.y[d.a]>=10).mean())
        # перші: рівень
    # відомість «тримати/виходити»: що далі після S30-розвороту в угодах-доборах
