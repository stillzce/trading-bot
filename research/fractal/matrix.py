# МАТРИЦЯ: стан ринку (доба × старший ТФ) → у кожній клітинці своє правило з короткого списку, яке має сенс саме там
import pandas as pd,numpy as np,itertools,warnings;warnings.filterwarnings('ignore')
q=pd.read_pickle('d720.pkl').replace([np.inf],99);days=np.array(sorted(q.day.unique()));dy=q.day.values;w=(q.peak>=1).values;w5=(q.peak>=.5).values
S1=np.where(q.mv1440>.4,'доба ЗА нас',np.where(q.mv1440<-.2,'доба ПРОТИ','доба бокова'));S2=np.where((q.wt60>15)&(q.wt30>0),'H1 вгорі',np.where((q.wt60<-15)&(q.wt30<10),'H1 внизу','H1 посередині'));cell=np.array([a+' / '+b for a,b in zip(S1,S2)])
C={'сильний закріп':q.conf>2,'спокійний закріп':q.conf<1.4,'чисто до FVG M5 (≥0.5R)':q.d5>=.5,'чисто до FVG M30 (≥2R)':q.d30>=2,'FVG M30 поруч (<1R)':q.d30<1,'остання година рівна':q.er60>.14,'остання година пиляє':q.er60<.09,'4 години за нас':q.mv240>.2,'4 години проти':q.mv240<-.4,'перша спроба':q.fail==0,'друга+ спроба':q.fail>=1,'дно видно на старшому ТФ':q.base>q.f,'M5 ще в зоні дна':q.wt5<-35,'M5 вийшов із зони':q.wt5>-10,'M15 уже вгорі':q.wt15>15,'M15 ще внизу':q.wt15<-15,'H4 за нас':q.wt240>25,'H4 внизу':q.wt240<-5,'вчора за нас':q.d_prev>.3,'вчора проти':q.d_prev<-.1,'сьогодні вище відкриття':q.d_open>.08,'сьогодні нижче відкриття':q.d_open<-.08,'сусідній ринок теж дав сетап':q.breadth>=1,'09–15':q.hour.between(9,14),'15–19':q.hour.between(15,18),'19–24':q.hour>=19,'ніч до 09':q.hour<9,'великий стоп':q.Rv>7,'малий стоп':q.Rv<4.5}
N=list(C);X=np.array([C[n].fillna(False).values for n in N]);U=[(i,) for i in range(len(N))]+list(itertools.combinations(range(len(N)),2))
Zp=np.array([X[list(u)].all(0) for u in U]).astype(np.float32);names=sorted(set(cell))
def build(w,mask,nmin=9,per=2,minw=.72):
    cov=np.zeros(len(w),bool);R=[]
    for c in names:
        M=(cell==c)&mask;b=w[M].mean() if M.any() else 0;cc=np.zeros(len(w),bool)
        for _ in range(per):
            f=(M&~cc).astype(np.float32);n=Zp@f;k=Zp@(f*w);p=k/np.maximum(n,1);g=np.where((n>=nmin*mask.mean())&(p>=minw),k-2.2*(n-k)-.3*np.array([len(u) for u in U]),-99);i=g.argmax()
            if g[i]<3*mask.mean(): break
            z=(cell==c)&(Zp[i]>0);cc|=z;R.append((c,i,z))
        cov|=cc
    return R,cov
if __name__=='__main__':
    print(pd.DataFrame({'c':cell,'w':w,'w5':w5}).groupby('c').agg(n=('w','size'),w1=('w','mean'),w5=('w5','mean')).round(2))
    for lab,y,mw,col in(('1R',w,.72,'n1R'),('0.5R',w5,.82,None)):
        R,c=build(y,np.ones(len(q),bool),minw=mw);r=q.n1R.values if col else np.where(w5,.5,-1.);x=r[c];print(f"\n=== {lab}: взято {c.sum()} з {len(q)}, WR {y[c].mean():.0%} ({y[c].sum()} з {y.sum()} профітних), PF {x[x>0].sum()/-x[x<0].sum():.2f} {x.mean():+.2f}R; решта {y[~c].mean():.0%}")
        for a,i,z in R: print(f"  [{a}] {' + '.join(N[j] for j in U[i])}: n{z.sum()} {y[z].mean():.0%}")
        o=[];P=[]
        for s in range(30):
            m=np.isin(dy,np.random.default_rng(s).permutation(days)[:12]);_,cc=build(y,m,minw=mw);o.append((y[cc&m].mean(),y[cc&~m].mean(),(cc&~m).sum(),y[~m].mean(),r[cc&~m].mean()))
            if s<10: p=np.random.default_rng(50+s).permutation(y);_,cc=build(p,np.ones(len(q),bool),minw=mw);P.append((cc.sum(),p[cc].mean()))
        print('  на інших днях грудня (свої, інші, n, усі, R)',np.round(np.nanmean(o,0),3),'пустушка',np.round(np.mean(P,0),2))
