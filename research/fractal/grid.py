import sys,pickle,numpy as np,pandas as pd,itertools
sys.argv=[sys.argv[0],sys.argv[1]]
from lad import run,Q
from lada import TR,q,dy,days,pk,cheap,pf,t
kn=((q.mv1440<-.2)&(q.wt60<-15)&(q.wt30<10)).values;S=[m for m in((1,3,5,10,15,20,30,45,60,120) if sys.argv[1]=='s1' else (15,30,45,60,120))]
P=[]
for r0 in(0,.2,.5,.75,1,1.5,2):
    for a in S:
        for b in(None,60,180,300):
            if b and b<=a: continue
            for r1 in((3,6) if b else (0,)): P.append([(r0,a)]+([(max(r1,r0+.5),b)] if b else []))
Y=np.array([[run(x,p,'F') for x in TR] for p in P])
def show(m,lab):
    M=Y[:,m];o=np.argsort(-M.mean(1));print('\n##',lab,m.sum())
    for i in o[:8]: print(P[i],f"{M[i].mean():+.3f} PF{pf(M[i]):.2f} WR{(M[i]>0).mean():.0%}")
    print('старт супроводу від R → середнє по всіх планах',{r:round(np.mean([M[i].mean() for i,p in enumerate(P) if p[0][0]==r]),3) for r in(0,.2,.5,.75,1,1.5,2)});print('перший ТФ → середнє',{a:round(np.mean([M[i].mean() for i,p in enumerate(P) if p[0][1]==a]),3) for a in S})
    h=[]
    for s in range(60):
        a=np.isin(dy,np.random.default_rng(s).permutation(days)[:12]);i=Y[:,m&a].mean(1).argmax();h.append((Y[i,m&a].mean(),Y[i,m&~a].mean(),Y[:,m&~a].mean()))
    print('обрали на одних днях → на інших; середній план:',np.round(np.mean(h,0),3))
show(np.ones(len(q),bool),'усі');show(~kn,'без ножа');show(~kn&cheap,'без ножа, дешеві')
pickle.dump((P,Y),open(f'grid_{sys.argv[1]}.pkl','wb'))
