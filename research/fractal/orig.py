# research only: від чого розвертається ціна. Події = будь-який свіжий локальний екстремум M15 (8 год) з підтвердженням; ознаки лише з минулого.
import sys;sys.path.insert(0,'/home/claude/wtf')
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
SS=list(pd.read_pickle('htf.pkl').s.unique())
def wt(b):
    a=(b.h+b.l+b.c)/3;e=a.ewm(span=14,adjust=False).mean();d=(a-e).abs().ewm(span=14,adjust=False).mean();return ((a-e)/(.015*d)).ewm(span=28,adjust=False).mean()
def one(s):
    d,co=get(s);b=X.res(d,15);n=len(b);ix=b.index;day=ix.normalize();D=d.resample('1D').agg(X.AG).dropna();D=D[D.h>D.l]
    atr=(D.h-D.l).rolling(14).mean();PD=lambda z:pd.Series(z.shift(1).reindex(day,method='ffill').values,ix)   # лише вчорашнє
    A=PD(atr);A=pd.Series(atr.shift(1).reindex(day).ffill().values,ix)
    W=D.resample('W-SUN').agg(X.AG).dropna();M=D.resample('MS').agg(X.AG).dropna()
    wk=(day-pd.to_timedelta(day.dayofweek,unit='D'));Wi=W.copy();Wi.index=Wi.index-pd.Timedelta('6D');mo=pd.DatetimeIndex(day.values.astype('datetime64[M]').astype('datetime64[ns]'))
    g=b.groupby(day);hr=ix.hour.values
    cl=b.c;tp=(b.h+b.l+b.c)/3;vw=(tp.groupby(day).cumsum()/(g.cumcount()+1)).shift(1)   # середня ціна дня
    ses=lambda a,z,k:(b[k].where((hr>=a)&(hr<z)).groupby(day).cummin() if k=='l' else b[k].where((hr>=a)&(hr<z)).groupby(day).cummax()).groupby(day).ffill().where(hr>=z)
    H1=X.res(d,60);H4=X.res(d,240);ma=lambda B,k,m:pd.Series(B.c.rolling(k).mean().values,B.index+pd.Timedelta(minutes=m)).reindex(ix,method='ffill')
    h5=b.h.rolling(480).max().shift(1);l5=b.l.rolling(480).min().shift(1)
    LV={}
    for sd in(1,-1):
        lo,hi=('l','h') if sd>0 else('h','l');v={}
        v['вчорашній мін/макс']=pd.Series(D[lo].shift(1).reindex(day).values,ix);v['позавчорашній мін/макс']=pd.Series(D[lo].shift(2).reindex(day).values,ix)
        v['вчора протилежний край']=pd.Series(D[hi].shift(1).reindex(day).values,ix);v['середина вчора']=pd.Series(((D.h+D.l)/2).shift(1).reindex(day).values,ix)
        v['закриття вчора']=pd.Series(D.c.shift(1).reindex(day).values,ix);v['відкриття дня']=pd.Series(D.o.reindex(day).values,ix)
        v['минулий тиждень мін/макс']=pd.Series(Wi[lo].shift(1).reindex(wk).values,ix);v['відкриття тижня']=pd.Series(Wi.o.reindex(wk).values,ix)
        v['минулий місяць мін/макс']=pd.Series(M[lo].shift(1).reindex(mo).values,ix);v['відкриття місяця']=pd.Series(M.o.reindex(mo).values,ix)
        v['Азія мін/макс']=ses(1,9,lo);v['Лондон мін/макс']=ses(9,15,lo);v['VWAP дня']=vw
        v['середня 200 H1']=ma(H1,200,60);v['середня 50 H4']=ma(H4,50,240);v['середня 20 D']=pd.Series(D.c.rolling(20).mean().shift(1).reindex(day).values,ix);v['середня 200 D']=pd.Series(D.c.rolling(200).mean().shift(1).reindex(day).values,ix)
        top,bot=(h5,l5) if sd>0 else(l5,h5)
        for f in(.5,.618,.786): v[f'Фібо {f} (5 днів)']=top-(top-bot)*f
        LV[sd]=v
    E15=(ix+pd.Timedelta('15min'));w15=wt(b);ww={m:pd.Series(wt(X.res(d,m)).values,X.res(d,m).index+pd.Timedelta(minutes=m)).reindex(E15,method='ffill').values for m in(60,240)}
    o,h,l,c=(b[k].values for k in'ohlc');aa=A.values;R=[]
    for sd in(1,-1):
        Lo=l if sd>0 else -h;Hi=h if sd>0 else -l;Cc=sd*c;Oo=sd*o;m32=pd.Series(Lo).rolling(32).min().values
        # підтвердження: закрились вище за хай попередньої свічки, мінімум 8 год був не далі 3 свічок тому
        up=np.zeros(n,bool);up[1:]=Cc[1:]>Hi[:-1];r4=pd.Series(Lo).rolling(4).min().values;ev=np.flatnonzero(up&(r4<=m32)&np.isfinite(aa));ev=ev[(ev>500)&(ev<n-20)]
        keep=[];pl=None
        for i in ev:
            k=i-3+int(np.argmin(Lo[i-3:i+1]))
            if k!=pl: keep.append((i,k));pl=k
        LL={k:sd*v.values for k,v in LV[sd].items()};zz=sd*w15.values;z60=sd*ww[60];z240=sd*ww[240]
        prevL=pd.Series(Lo).rolling(480).min().values
        for i,k in keep:
            a=aa[i];S=Lo[k];e=Cc[i];r=e-S;
            if r<.02*a or r>.6*a: continue
            f={}
            for nm,v in LL.items():
                x=v[k] if np.isfinite(v[k]) else np.nan;f[nm]=(S<=x+.03*a)and(x<=e) and x>=S-.03*a   # рівень між стопом і входом
            zs=Lo[max(k-480,0):k-32];f['двійне дно']=len(zs)>0 and np.min(np.abs(zs[np.flatnonzero((zs[1:-1]<zs[:-2])&(zs[1:-1]<=zs[2:]))+1]-S),initial=9e9)<.02*a if len(zs)>3 else False
            f['новий екстремум 5 днів']=S<=prevL[k]
            p=abs(S);st=10**np.floor(np.log10(p))/100;f['кругле число']=np.floor(S/st)!=np.floor(e/st)
            f['WT M15 у зоні']=np.nanmin(zz[max(k-3,0):i+1])<=-60;f['WT H1 у зоні']=z60[i]<=-60;f['WT H4 у зоні']=z240[i]<=-60
            # закріп за FVG M15 проти нас, що виникла на падінні
            q=[max(0,0)];fv=False
            for j in range(max(k-24,2),k+1):
                if Hi[j]<Lo[j-2]:
                    if Cc[i-1]<=Lo[j-2]<Cc[i]: fv=True
            f['закріп за FVG M15']=fv
            rg=max(Hi[i]-Lo[i],1e-12);f['сильна свічка']=(Cc[i]-Oo[i])/a>.12;f['довга тінь']=(min(Cc[k],Oo[k])-Lo[k])/max(Hi[k]-Lo[k],1e-12)>.6
            leg=Hi[max(k-32,0):k+1].max()-S;f['різке падіння']=leg>.8*a;f['млява']=leg<.3*a
            H=hr[i];f['ніч 0-9']=H<9;f['Лондон 9-12']=9<=H<12;f['NY 15-18']=15<=H<18;f['вечір 18+']=H>=18;f['понеділок']=ix[i].dayofweek==0;f["п'ятниця"]=ix[i].dayofweek==4
            t5=S-Lo[max(i-480,0)];f['тренд 5 днів за']=e-Cc[i-480]>a;f['тренд 5 днів проти']=e-Cc[i-480]<-a;f['лонг']=sd>0
            j1=min(i+481,n);u=(Hi[i+1:j1]-e)/r;v=(Lo[i+1:j1]-e)/r;I=10**9;zt=np.flatnonzero(v<=-1);stp=zt[0] if len(zt) else I;cs=co*abs(e)/r;out=[]
            for T in(.3,1,3,5):
                t=np.flatnonzero(u>=T);t=t[0] if len(t) else I;out.append(T if t<stp else (min(-1,(Oo[i+1+stp]-e)/r) if stp<I else (Cc[j1-1]-e)/r))
            R.append((s,E15[i],sd,r/a,cs,*out,*f.values()))
    return pd.DataFrame(R,columns=['s','now','sd','ra','cs','g03','g1','g3','g5',*f.keys()])
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,SS,chunksize=1),ignore_index=True)
    q.to_pickle('orig.pkl');print(len(q))
