import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,ctypes as C,fractal as X,itertools,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
L=C.CDLL('/home/claude/w/st.so');Q=pd.read_pickle('htf.pkl')[['s','f','now','sd','e','sl','peak','cs','r1','r3','r5']];TF=(5,15,60,240,1440)
def one(s):
    q=Q[Q.s==s].reset_index(drop=True);d,_=get(s);d=d[~d.index.duplicated()].sort_index();up=q.sd.values>0;R=(q.e-q.sl).abs().values
    for m in TF:
        b=X.res(d,m) if m>5 else d;h,l,c=(np.ascontiguousarray(b[k].values,float) for k in'hlc');N=len(b);o=[np.zeros(N) for _ in range(9)];L.st(C.c_long(N),C.c_int(3 if m<1440 else 2),*(v.ctypes.data_as(C.c_void_p) for v in(h,l,c,*o)))
        en=(b.index+pd.Timedelta(minutes=m)).values;i=np.maximum(np.searchsorted(en,q.now.values,side='right')-1,0);D,K,S,SH,SL,PH,PL,A,O=(v[i] for v in o);sd=q.sd.values
        q[f'dir{m}']=D*sd;q[f'k{m}']=K;q[f'seq{m}']=S;q[f'age{m}']=A
        rg=np.maximum(SH-SL,1e-12);q[f'pos{m}']=np.where(up,(q.e-SL)/rg,(SH-q.e)/rg)          # 0 = край на нашому боці, 1 = протилежний
        ref,ref2=np.where(up,SL,SH),np.where(up,PL,PH)
        q[f'sw{m}']=((sd*(q.sl-ref)<0)&(sd*(q.e-ref)>0))|((sd*(q.sl-ref2)<0)&(sd*(q.e-ref2)>0)&(ref2>0))   # зняли свінг і повернулись
        q[f'hold{m}']=(D*sd>0)&(sd*(q.sl-O)>=0)                                                  # початок останнього BOS у наш бік цілий
        q[f'room{m}']=sd*(np.where(up,SH,SL)-q.e)/R
    return q
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,sorted(Q.s.unique()),chunksize=1),ignore_index=True)
    q.to_pickle('ms.pkl');q['y']=(q.peak>=1)*1.;q['y3']=(q.peak>=3)*1.;Y=q.now.dt.year;P=[Y<=2015,Y.between(2016,2019),Y.between(2020,2022),Y>=2023];q['wk']=q.now.dt.to_period('W').astype(str);G=lambda m:q[f'dir{m}']>0
    al=sum(G(m).astype(int) for m in(15,60,240,1440));disc=q.pos240<.5;sweep=q.sw15|q.sw60;ltf=G(5)
    C_={'тренд D':G(1440),'тренд H4':G(240),'тренд H1':G(60),'M15 уже зламана в наш бік':G(15),'M5 уже зламана в наш бік':ltf,
     'усі проти (0 з 4)':al==0,'1 з 4 за нас':al==1,'2 з 4':al==2,'3 з 4':al==3,'усі 4 за нас':al==4,
     'D+H4 за, H1 проти (відкат)':G(1440)&G(240)&~G(60),'  + M5 зламана':G(1440)&G(240)&~G(60)&ltf,'  + дискаунт H4':G(1440)&G(240)&~G(60)&disc,
     'D+H4 за + зняли ліквідність M15/H1':G(1440)&G(240)&sweep,'ПОВНА МОДЕЛЬ: D+H4, дискаунт, зняття, M5 злам':G(1440)&G(240)&disc&sweep&ltf,'  те саме без D':G(240)&disc&sweep&ltf,'  те саме + M15 злам':G(240)&disc&sweep&G(15),
     'H4 за + H1 за + зняття M15':G(240)&G(60)&q.sw15,'зняття D свінгу':q.sw1440,'зняття H4 свінгу':q.sw240,'зняття H4 + M5 злам':q.sw240&ltf,'зняття H4 + M15 злам':q.sw240&G(15),
     'свіжий CHoCH H4 у наш бік':G(240)&(q.k240==2)&(q.age240<=6),'свіжий CHoCH H1 у наш бік':G(60)&(q.k60==2)&(q.age60<=6),'3+ BOS H4 поспіль за нас':G(240)&(q.seq240>=3),'3+ BOS H1 поспіль за нас':G(60)&(q.seq60>=3),'сильне дно H4 ціле':q.hold240,'сильне дно H1+H4 ціле':q.hold240&q.hold60,'місце до свінгу H1 ≥3R':q.room60>=3,'преміум H4 (дорого)':q.pos240>.8,'глибокий дискаунт D':q.pos1440<.2}
    print(f"усі: {len(q)} ≥1R {q.y.mean():.1%} 5R без спреду {q.r5.mean():+.3f}\nознака | ≥1R | різниця (пункти) 08–15 16–19 20–22 23–26 | t | 5R без спреду, t | чисто при спреді ≤0.1R")
    def tt(a,b,c): z=pd.concat([(a[c]-a[c].mean()).groupby(a.wk).sum()/len(a),-(b[c]-b[c].mean()).groupby(b.wk).sum()/len(b)]).groupby(level=0).sum();return (a[c].mean()-b[c].mean())/np.sqrt((z**2).sum())
    for n,m in C_.items():
        a,b=q[m],q[~m];o=[(q.y[p&m].mean()-q.y[p&~m].mean())*100 for p in P];o5=[q.r5[p&m].mean()-q.r5[p&~m].mean() for p in P];t,t5=tt(a,b,'y'),tt(a,b,'r5');v=a[a.cs<=.1]
        print(f"{n:46s} n{len(a):6d} {a.y.mean():.1%} | "+' '.join(f'{x:+5.1f}' for x in o)+f" t{t:+.1f}{' <<<' if len(set(np.sign(o)))==1 and abs(t)>2 else ''} | {a.r5.mean():+.3f} "+' '.join(f'{x:+.2f}' for x in o5)+f" t{t5:+.1f}{' <<<' if len(set(np.sign(o5)))==1 and abs(t5)>2 else ''} | n{len(v)} {(v.r5-v.cs).mean():+.3f}")
    from sklearn.ensemble import HistGradientBoostingClassifier as HG
    from sklearn.metrics import roc_auc_score as A
    F=['f','sd']+[f'{k}{m}' for k in('dir','k','seq','age','pos','sw','hold','room') for m in TF];x=q[F].astype(float).clip(-50,50);tr=Y<=2018;te=Y>=2019
    for yy in('y','y3'):
        p=HG(max_iter=300,learning_rate=.03,max_leaf_nodes=16,min_samples_leaf=300,l2_regularization=5).fit(x[tr],q[yy][tr]).predict_proba(x[te])[:,1];z=q[te];top=p>=np.quantile(p,.9);print('модель із 40 ознак структури',yy,'AUC',round(A(z[yy],p),3),f'топ10% {z[yy][top].mean():.1%} усі {z[yy].mean():.1%}; 5R топ {z.r5[top].mean():+.3f} усі {z.r5.mean():+.3f}')
