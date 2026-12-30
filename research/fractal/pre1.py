import pickle,numpy as np,pandas as pd
from lad import run,Q
L=pickle.load(open('lad_s15.pkl','rb'));TR=[x[1] if isinstance(x[0],str) else x for x in L];q=Q.loc[[x[0] for x in TR]]
kn=((q.mv1440<-.2)&(q.wt60<-15)&(q.wt30<10)).values;com=np.where(q.s=='XAUUSD',.06,np.where(q.s.isin(['NAS100','US500','GER40']),0,5e-5))/q.R.values
M=~kn&(q.spr+com<=.2).values;TR=[x for x,a in zip(TR,M) if a];q=q[M];com=com[M];pk=np.array([x[4][min(x[5],len(x[4])-1)] for x in TR]);day=pd.to_datetime(q.now).dt.normalize().values;fs=pd.to_datetime(q.now).values<np.datetime64('2026-12-16')
pf=lambda x:x[x>0].sum()/-x[x<0].sum()
def rep(n,y):
    y=y-com;print(f"{n:44s}{y.mean():+.3f} PF{pf(y):.2f} WR{(y>0).mean():.0%} пол {y[fs].mean():+.2f}/{y[~fs].mean():+.2f} безтоп3 {np.sort(y)[:-3].mean():+.2f} | "+' '.join(f"{a}:{y[(pk>=l)&(pk<h)].mean():+.2f}" for a,l,h in(('<.5',-9,.5),('.5–1',.5,1),('1–2',1,2),('2–5',2,5),('5–10',5,10),('10+',10,9999))));return y
print('угод',len(TR));P=[(1,30),(6,300)];B=np.array([run(x,P,'F') for x in TR]);b=rep('БАЗА S30 з 1R, M5 з 6R',B)
print('--- коли переходити на старший ТФ')
for a in(2,3,4,6,8,10):
    for m in(300,600,900): rep(f'S30 з 1R, S{m} з {a}R',np.array([run(x,[(1,30),(a,m)],'F') for x in TR]))
print('--- до 1R');K=[]
def pre(x,f):   # f -> індекс раннього виходу до першого 1R
    ix,h,l,c,p,st,sg,tt=x;k1=np.searchsorted(p,1);lim=min(st,k1);i=f(x,lim)
    return c[i] if i is not None and i<lim else run(x,P,'F')
def sig(m,lo,hi):
    def f(x,lim):
        k=x[6].get(('F',m),np.empty(0,int));k=k[k<lim];k=k[(x[4][k]>=lo)&(x[4][k]<hi)];return k[0] if len(k) else None
    return f
def tstop(mn,need):
    def f(x,lim):
        i=np.searchsorted(x[7],mn*60);return i if i<len(x[3]) and x[4][i]<need else None
    return f
def give(a,back):
    def f(x,lim):
        k=np.flatnonzero((x[4][:min(lim,len(x[3]))]>=a)&(x[3][:min(lim,len(x[3]))]<=back));return k[0] if len(k) else None
    return f
Y={}
def go(n,f): Y[n]=rep(n,np.array([pre(x,f) for x in TR]))
for m in(15,30,45,60,120,300):
    for lo,hi in((.3,1),(.5,1),(.7,1),(-9,.3)): go(f'розворот S{m} при піку {lo}–{hi}R',sig(m,lo,hi))
for mn in(15,30,60,120,240,480):
    for nd in(.2,.5): go(f'за {mn} хв не дала {nd}R',tstop(mn,nd))
for a in(.5,.7,.8):
    for bk in(0,-.3,-.5): go(f'була {a}R, повернулась до {bk}R',give(a,bk))
for v in(-.5,-.7): go(f'просто ближчий стоп {v}R',give(-99,v))
print('--- чесна перевірка: найкраще правило, обране на інших днях');U=np.unique(day);rg=np.random.default_rng(1);A=np.column_stack([b]+list(Y.values()));N=['БАЗА']+list(Y);d=[];ch=[]
for _ in range(400):
    f=np.isin(day,rg.permutation(U)[:int(len(U)*.63)]);j=A[f].mean(0).argmax();d.append(A[~f,j].mean()-b[~f].mean());ch.append(N[j])
print('приріст на чужих днях',np.mean(d),'>0:',np.mean(np.array(d)>0));print(pd.Series(ch).value_counts().head(5))
