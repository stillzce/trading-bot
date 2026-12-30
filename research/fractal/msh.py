import pickle,numpy as np,pandas as pd
from msr import pf,t
from msev import MK
def build(mode):
    out=[]
    for s in MK:
        for r in pickle.load(open(f'ms_{mode}_{s}.pkl','rb'))[0]:
            d={k:v for k,v in r.items() if not isinstance(v,np.ndarray)};n=len(r['c']);l,c,tt=r['l'],r['c'],r['tt'];p=np.r_[0,r['p'][:-1]];hh=(r['u']//3600)%24
            for a in(1,1.5,2,3,5,99):
                S=np.where(p>=a,0,-1.);z=np.flatnonzero(l<=S);k=z[0] if len(z) else 10**9
                for H in(4,12,24,48,72):
                    e=min(np.searchsorted(tt,H*3600),n-1);d[a,H]=(S[k] if k<=e else c[e])-r['co'];d['t',a,H]=tt[min(k,e)]
                for T in(5,10,20): 
                    z2=np.flatnonzero(r['p']>=T);k2=z2[0] if len(z2) else 10**9;d[a,'T%d'%T]=(T if k2<k else S[k] if k<n else c[-1])-r['co'];d['t',a,'T%d'%T]=tt[min(k,k2,n-1)]
            out.append(d)
    return pd.DataFrame(out)
if __name__=='__main__':
    D={m:build(m) for m in('dec','aut')};pickle.dump(D,open('msh.pkl','wb'),protocol=4)
    def show(n,f,c):
        o=f'{n:46s}'
        for m in('dec','aut'):
            q=D[m];q=q[f(q)];y=q[c].values
            o+=f" | {m} n{len(y):4d} {y.mean():+.2f} PF{pf(y):.2f} WR{(y>0).mean():.0%} t{t(y,q):+.1f} без3 {np.sort(y)[:-3].mean():+.2f}" if len(y)>9 else f' | n{len(y)}'
        print(o)
    A=lambda q:(q.core==0)&(q.lp>=0);O=lambda q:(q.core==0)&(q.lp<0);K=lambda q:(q.core==1)&~q.knife
    for n,f in(('добори',A),('сироти',O),('перші',K)):
        for c in((2,4),(2,12),(2,24),(2,48),(2,72),(1,72),(3,72),(5,72),(99,72),(2,'T5'),(2,'T10'),(2,'T20')): show(f'{n}: у 0 після {c[0]}R, до {c[1]}',f,c)
    c=(2,72);print()
    for n,g in {'живій ще не було 1R':lambda q:q.lp<1,'жива була 1–3R':lambda q:(q.lp>=1)&(q.lp<3),'жива була 3–10R':lambda q:(q.lp>=3)&(q.lp<10),'жива була 10R+':lambda q:q.lp>=10,'жива зараз у плюсі':lambda q:q.lc>0,'жива зараз 1R+':lambda q:q.lc>=1,'жива зараз у мінусі':lambda q:q.lc<=0,'ТФ до M2':lambda q:q.f<120,'ТФ M2+':lambda q:q.f>=120,'дно M5+':lambda q:q.base>=300,'дно <M5':lambda q:q.base<300,'лонг':lambda q:q.sd>0,'шорт':lambda q:q.sd<0,'індекси':lambda q:q.s.isin(['NAS100','US500','GER40']),'валюти':lambda q:~q.s.isin(['NAS100','US500','GER40','XAUUSD']),'золото':lambda q:q.s=='XAUUSD','немає угоди проти':lambda q:q.opp==0,'є угода проти':lambda q:q.opp>0,'витрати<0.1':lambda q:q.spr+q.co<.1,'H1 WT угору (за угодою)':lambda q:q.e3600>0,'H1 WT вниз':lambda q:q.e3600<=0,'M15 WT>0':lambda q:q.e900>0,'M15 WT<=0':lambda q:q.e900<=0}.items(): show('добори: '+n,lambda q,g=g:A(q)&g(q),c)
