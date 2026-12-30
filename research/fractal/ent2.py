# вхід НЕ одразу: чекаємо, поки ціна відійде, і входимо на секундному сигналі в наш бік; стоп той самий, за дном
import pickle,numpy as np,pandas as pd
from lad import Q
L=pickle.load(open('lad2_s15.pkl','rb'));TR=[x[1] if isinstance(x[0],str) else x for x in L];q=Q.loc[[x[0] for x in TR]]
print(list(TR[0][6])[:40],[type(v) for v in TR[0]][:9])
kn=((q.mv1440<-.2)&(q.wt60<-15)&(q.wt30<10)).values;cm=np.where(q.s=='XAUUSD',.06,np.where(q.s.isin(['NAS100','US500','GER40']),0,5e-5))/q.R.values;sp=q.spr.values
day=pd.to_datetime(q.now).values;fs=day<np.datetime64('2026-12-16');pf=lambda x:x[x>0].sum()/max(-x[x<0].sum(),1e-9)
def man(x,j,e,cost):   # ведення від бару j за ціною e (у старих R); новий R=e+1; S30 з 1R, M5 з 6R
    h,l,c=x[1],x[2],x[3];R=e+1;H=(h[j+1:]-e)/R;p=np.maximum.accumulate(H);z=np.flatnonzero(l[j+1:]<=-1);st=z[0] if len(z) else 10**9;b=len(p)-1
    if b<5: return np.nan,np.nan
    for m,a,o in((30,1,6),(300,6,1e9)):
        k=x[6].get(('F',m),np.empty(0,int));k=k[k>j]-j-1;k=k[k<len(p)];k=k[(p[k]>=a)&(p[k]<o)]
        if len(k): b=min(b,k[0])
    return (-1. if st<=b else (c[j+1+b]-e)/R)-cost/R,p[min(st,len(p)-1)]
def test(n,f):
    for nm,cap in(('≤0.2R',.2),):
        Y=np.full(len(TR),np.nan);P=Y.copy();B=Y.copy()
        for i,x in enumerate(TR):
            if kn[i]: continue
            if sp[i]+cm[i]<=cap: B[i]=man(x,0,0,cm[i])[0]
            r=f(x)
            if r is None: continue
            j,e=r;e=e+sp[i]   # купуємо по ask
            if e+1<=.15 or (sp[i]+cm[i])/(e+1)>cap: continue
            Y[i],P[i]=man(x,j,e,cm[i])
        a=~np.isnan(Y);y=Y[a];print(f"{n:52s}{a.sum():4d} {y.mean():+.3f} PF{pf(y):.2f} WR{(y>0).mean():.0%} дійшло1R {(P[a]>=1).mean():.0%} пол {np.nanmean(Y[fs]):+.2f}/{np.nanmean(Y[~fs]):+.2f} безтоп3 {np.sort(y)[:-3].mean():+.2f} сума {y.sum():+.0f}R")
def s(kind,m,dip,mins,top=.5):
    def f(x):
        l,c,tt=x[2],x[3],x[7];n=min(np.searchsorted(tt,mins*60),len(c)-10,x[5]);k=x[6].get((kind,m),np.empty(0,int));k=k[k<n]
        lo=np.minimum.accumulate(l[:n]) if n>0 else np.empty(0);k=k[(lo[k]<=dip)&(c[k]<=top)] if len(k) else k
        return (k[0],c[k[0]]) if len(k) else None
    return f
def lim(d,mins):
    def f(x):
        n=min(np.searchsorted(x[7],mins*60),len(x[3])-10,x[5]);k=np.flatnonzero(x[2][:n]<=d-0);return (k[0],d) if len(k) else None
    return f
if __name__=='__main__':
    test('вхід одразу',lambda x:(0,0-0.0))
    for kd in('f','w'):
        for m in(15,30,45,60,120,300):
            for dip in(9,-.2,-.4,-.6): test(f"сигнал {kd} S{m}, відкат {'будь-який' if dip>0 else dip}, до 4 год",s(kd,m,dip,240))
