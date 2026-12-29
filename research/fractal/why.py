import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
Q=pd.read_pickle('htf.pkl')[['s','f','now','sd','e','sl','peak','cs','r1','r3','r5']]
def one(s):
    q=Q[Q.s==s].reset_index(drop=True);d,_=get(s);d=d[~d.index.duplicated()].sort_index();h,l,c=(d[k].values for k in'hlc');te=(d.index+pd.Timedelta(minutes=5)).values;hm=d.index.hour*60+d.index.minute;rg=(h-l)
    med=pd.Series(rg).rolling(2016,min_periods=500).median().shift(1).values;big=rg>4*med                    # індекс = NY+7: 8:30 NY=15:30, 10:00=17:00, 14:00=21:00
    nw=big&np.isin(hm,(930,1020,1260));an=big&~np.isin(hm,(930,1020,1260));dr=np.sign(c-d.o.values)
    def last(m): i=np.flatnonzero(m);k=np.searchsorted(i,j)-1;return np.where(k>=0,i[np.maximum(k,0)],-10**9)
    j=np.searchsorted(te,q.now.values,side='right');W=np.minimum(q.f.values*8//5+6,600);bot=np.array([a-w+int(np.argmin(l[max(a-w,0):a] if sd>0 else -h[max(a-w,0):a])) for a,w,sd in zip(j,W,q.sd)])
    a=last(nw);b=last(an);q['news_age']=(j-a)*5.;q['news_with']=q.sd*np.where(a>0,dr[np.maximum(a,0)],0);q['bot_news']=nw[np.clip(bot,0,len(c)-1)]|nw[np.clip(bot-1,0,len(c)-1)];q['bot_shock']=an[np.clip(bot,0,len(c)-1)];q['shock_age']=(j-b)*5.
    mn=j*0+hm[np.minimum(j,len(c)-1)];q['to_news']=np.min([np.where(x-mn>0,x-mn,9999) for x in(930,1020,1260)],axis=0)
    # круглі рівні: крок ~0.5–1% ціни у «людських» одиницях
    p=q.sl.values;st=10**np.floor(np.log10(p*.02));st=np.where(p*.02/st>=5,5*st,np.where(p*.02/st>=2,2*st,st))/2;g=lambda x:np.abs(x/st-np.round(x/st))*st
    atr=pd.Series(rg).rolling(288*5,min_periods=300).mean().shift(1).values[np.minimum(j,len(c)-1)]*6;q['round_d']=g(p)/atr;k=np.round(p/st)*st;q['round_swept']=((q.sd*(k-p)>=0)&(q.sd*(q.e-k)>0)&(np.abs(k-p)<atr))
    nx=np.where(q.sd>0,np.ceil(q.e/st)*st,np.floor(q.e/st)*st);q['round_ahead']=np.abs(nx-q.e)/np.abs(q.e-q.sl)
    D=d.resample('1D').agg({'h':'max','l':'min','c':'last'}).dropna();r=np.log(D.c).diff();v5=r.rolling(5).std();v60=r.rolling(60).std();vr=(v5/v60).shift(1);vp=v60.rolling(500,min_periods=100).rank(pct=True).shift(1);di=D.index.searchsorted(q.now.dt.normalize(),side='right')-1
    q['vol_ratio']=vr.values[di];q['vol_pct']=vp.values[di];y=D.groupby([D.index.year,D.index.month]).cumcount().values;z=D.groupby([D.index.year,D.index.month]).cumcount(ascending=False).values;q['tom']=(y[di]<3)|(z[di]<1);q['month_end']=z[di]<3;t=q.now.dt;q['opex']=(t.dayofweek==4)&(t.day.between(15,21));q['opex_wk']=(t.day-t.dayofweek+4).between(15,21);q['fri_pm']=(t.dayofweek==4)&(t.hour>=19);q['mon_am']=(t.dayofweek==0)&(t.hour<11);q['nfp']=(t.dayofweek==4)&(t.day<=7)
    q['day1st']=~q.assign(d=t.date).duplicated(['d','sd']);return q
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,sorted(Q.s.unique()),chunksize=1),ignore_index=True)
    q.to_pickle('why.pkl');q['y']=(q.peak>=1)*1.;q['y5']=(q.peak>=5)*1.;Y=q.now.dt.year;P=[Y<=2015,Y.between(2016,2019),Y.between(2020,2022),Y>=2023];q['wk']=q.now.dt.to_period('W').astype(str)
    idx=q.s.isin(['NAS','SPX','DAX','JP225','USA30IDXUSD','USSC2000IDXUSD','GBRIDXGBP','FRAIDXEUR','EUSIDXEUR','AUSIDXAUD','HKGIDXHKD']);na=q.news_age;fx=q.s.isin(['EURUSD','GBPUSD','AUDUSD','NZDUSD','USDJPY','XAU','XAGUSD'])
    C={'дно на новині':q.bot_news,'дно на новині, вхід проти неї':q.bot_news&(q.news_with<0),'дно на сплеску без новини':q.bot_shock,'0–60 хв після новини':na<=60,'  за новиною':(na<=60)&(q.news_with>0),'  проти новини':(na<=60)&(q.news_with<0),'1–4 год після':(na>60)&(na<=240),'  1–4 год за новиною':(na>60)&(na<=240)&(q.news_with>0),'  1–4 год проти':(na>60)&(na<=240)&(q.news_with<0),'за <30 хв до 15:30/17/21':q.to_news<=30,'дно біля круглої':q.round_d<.15,'круглу зняли і повернулись':q.round_swept,'кругла попереду <0.5R':q.round_ahead<.5,'кругла далі 3R':q.round_ahead>3,'спокій 5 днів':q.vol_ratio<.6,'буря 5 днів':q.vol_ratio>1.4,'низька волатильність':q.vol_pct<.2,'висока волатильність':q.vol_pct>.8,'початок місяця, індекси лонг':q.tom&idx&(q.sd>0),'індекси лонг':idx&(q.sd>0),'кінець місяця':q.month_end,'експірація':q.opex,'тиждень експірації':q.opex_wk,'п’ятниця вечір':q.fri_pm,'понеділок ранок':q.mon_am,'день NFP':q.nfp,'перший сетап дня':q.day1st}
    print('ознака: ≥1R є−нема у 4 періодах, t усього; 5R без спреду');res=[]
    for n,m in C.items():
        o=[];
        for p in P: a,b=q[p&m],q[p&~m];o.append((a.y.mean()-b.y.mean())*100)
        a,b=q[m],q[~m];z=pd.concat([(a.y-a.y.mean()).groupby(a.wk).sum()/len(a),-(b.y-b.y.mean()).groupby(b.wk).sum()/len(b)]).groupby(level=0).sum();t=(a.y.mean()-b.y.mean())/np.sqrt((z**2).sum())
        z5=pd.concat([(a.r5-a.r5.mean()).groupby(a.wk).sum()/len(a),-(b.r5-b.r5.mean()).groupby(b.wk).sum()/len(b)]).groupby(level=0).sum();t5=(a.r5.mean()-b.r5.mean())/np.sqrt((z5**2).sum())
        same=len(set(np.sign(o)))==1;o5=[q.r5[p&m].mean()-q.r5[p&~m].mean() for p in P];s5=len(set(np.sign(o5)))==1
        print(f"{n:34s} n{len(a):6d} ≥1R {a.y.mean():.1%} | "+' '.join(f'{x:+5.1f}' for x in o)+f" t{t:+.1f} {'<<<' if same and abs(t)>2 else ''} | 5R {a.r5.mean():+.3f} "+' '.join(f'{x:+.2f}' for x in o5)+f" t{t5:+.1f} {'<<<' if s5 and abs(t5)>2 else ''} спред {a.cs.median():.2f} net5 {(a.r5-a.cs).mean():+.3f}")
