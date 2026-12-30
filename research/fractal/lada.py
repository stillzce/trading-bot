import sys,pickle,numpy as np,pandas as pd,itertools;sys.argv=[sys.argv[0]]+sys.argv[1:]
from lad import run,Q
mode=sys.argv[1];TR=[x for _,x in pickle.load(open(f'lad_{mode}.pkl','rb'))];ix=np.array([x[0] for x in TR]);q=Q.loc[ix];dy=q.day.values;days=np.array(sorted(set(dy)));pk=np.array([x[4][min(x[5],len(x[4])-1)] for x in TR]);cheap=(q.spr<=.1).values
pf=lambda x:x[x>0].sum()/max(-x[x<0].sum(),1e-9);t=lambda x:x.sum()/np.sqrt((np.bincount(np.searchsorted(days,dy),x)**2).sum())
def rep(n,y): print(f"{n:46s} {y.mean():+.3f}R PF{pf(y):.2f} WR{(y>0).mean():.0%} t{t(y):+.1f} | дешеві {y[cheap].mean():+.3f} | забрали від піку ≥1R: {np.clip(y[pk>=1],-1,None).sum()/pk[pk>=1].sum():.0%} | топ10R+: {y[pk>=10].mean():.1f}R")
E1=lambda plan,kind,be=None:np.array([run(x,plan,kind,be) for x in TR])
if __name__=='__main__':
    print(mode,len(TR),'усі піки',pk.sum().round());base=1 if mode=='s1' else 15;S=[m for m in(1,3,5,10,15,20,25,30,45,60,120,180,300,600) if m>=base and m%base==0]
    print('— один ТФ увесь час');[rep(f'{k} {m}с',E1([(0,m)],k)) for k in'FW' for m in S]
    L={'сходинка плавна':[(0,S[0]),(.5,S[1]),(1,30),(2,60),(3,120),(5,180),(10,300)],'сходинка повільна':[(.3,S[0]),(1,60),(3,180),(5,300),(10,600)],'сходинка швидка':[(0,S[0]),(1,S[min(1,len(S)-1)]),(2,30),(4,60),(8,120)],'від 0.5R: 30с→М1→М5':[(.5,30),(2,60),(5,300)],'від 1R: 30с→М1→М5':[(1,30),(3,60),(6,300)],'від 1R одразу М1→М5':[(1,60),(4,300)],'від 2R М1→М5':[(2,60),(5,300)]}
    print('— сходинки')
    for n,p in L.items():
        for k in'FW':
            for bn,be in((' ',None),(' + після 0.5R стоп у нуль',(.5,0.)),(' + після 1R стоп у нуль',(1,0.)),(' + після 1R стоп на +0.5R',(1,.5))): rep(n+' '+k+bn,E1(p,k,be))
