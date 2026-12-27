from dec_base import *
W=np.unique(mv,return_inverse=True)[1];names=[n for n in V if 'нафта за' not in n and n not in('рух',)];M=np.array([V[n] for n in names]);C=[]
for r in(1,2,3):
    for t in itertools.combinations(range(len(names)),r):
        m=M[t[0]].copy()
        for j in t[1:]: m&=M[j]
        if m.sum()>=18: C.append((t,m))
S=np.array([c[1] for c in C]);nn=S.sum(1);print('правил-кандидатів',len(C));mvn=np.array([len(np.unique(W[m])) for m in S]);ok=mvn>=14;S=S[ok];C=[c for c,o in zip(C,ok) if o]
Sf=S.astype(np.float32)
def greedy(y,prec=.75,steps=8,show=False):
    cov=np.zeros(len(y),bool);out=[]
    for _ in range(steps):
        rem=(~cov).astype(np.float32);n=Sf@rem;g=Sf@(rem*y);full=(Sf@y.astype(np.float32))/Sf.sum(1);p=np.where(n>=12,g/np.maximum(n,1),0);sc=np.where((p>=prec)&(full>=prec),g-1.5*(n-g),-9);b=int(np.argmax(sc))
        if sc[b]<=5: break
        a=S[b]&~cov;cov|=S[b];out.append((b,a.sum(),y[a].sum(),S[b].sum(),y[S[b]].sum()))
    return cov,out
cov,out=greedy(y)
for b,n,g,N0,G0 in out: print(' + '.join(names[j] for j in C[b][0]),f'| усього {G0} з {N0} = {G0/N0:.0%} | нових {g} з {n}')
print('РАЗОМ',y[cov].sum(),'з',cov.sum(),f'= {y[cov].mean():.0%}; решта {y[~cov].sum()} з {(~cov).sum()}')
# пустушка: перемішуємо результати рухів (рух лишається цілим) і шукаємо так само
rg=np.random.default_rng(0);G=q.groupby('mv').indices;keys=list(G);sz={}
for k_ in keys: sz.setdefault(len(G[k_]),[]).append(k_)
R0=[]
for _ in range(30):
    z=y.copy()
    for L_ in sz.values():
        p=rg.permutation(len(L_))
        for a,b in zip(L_,p): z[G[a]]=y[G[L_[b]]]
    c,o=greedy(z);R0.append((z[c].sum(),c.sum(),len(o)))
R0=pd.DataFrame(R0,columns=['добрих','усього','правил']);print('пустушка: добрих у середньому',R0['добрих'].mean().round(0),'макс',R0['добрих'].max(),'частка',(R0['добрих'].sum()/R0['усього'].sum()).round(2))
