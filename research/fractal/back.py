# ВІД ВЕЛИКИХ РУХІВ НАЗАД. Кандидат: нове дно за 4 год і відскок на 1r (r = 0.12 денної волатильності). «Космос»: 10R до стопу за дном, до 3 діб
import numpy as np,pandas as pd,importlib,warnings,sys;warnings.filterwarnings('ignore')
from multiprocessing import Pool
ema=lambda x,n:pd.Series(x).ewm(span=n,adjust=False).mean().values
def one(a):
    mode,s=a;ms=importlib.import_module('ms_ind' if mode=='ind' else 'ms');D,base=ms.load(s,mode);sp=float(np.nanmedian(D.ac-D.bc));b=ms.bars(D,300);o,h0,l0,c0=(b[x].values for x in'ohlc');t=b.index.values+300
    ret=np.r_[0,np.diff(np.log(c0))];vol=np.sqrt(ema(ret**2,276*3))*np.sqrt(276);cm=0 if mode=='ind' else ms.CM.get(s,5e-5);w={}
    for m in(300,900,3600,14400): B=ms.bars(D,m);W=ms.X.wt(B);w[m]=W[np.maximum(np.searchsorted(B.index.values+m,t,side='right')-1,0)]
    q={'dec':'d720.pkl','aut':'nine.pkl','ind':'sd2.pkl'}[mode];q=pd.read_pickle(q);q=q[q.s==(ms.AL.get(s,s) if mode=='aut' else s)];qu=ms.secs(pd.DatetimeIndex(q.now));qs=q.sd.values
    day=t//86400;H=pd.Series(h0).groupby(day).max();L=pd.Series(l0).groupby(day).min();ph=H.shift(1).reindex(day).values;pl=L.shift(1).reindex(day).values
    out=[];big=[]
    for g in(1,-1):
        h,l,c=(h0,l0,c0) if g>0 else(-l0,-h0,-c0);m48=pd.Series(l).rolling(48,min_periods=48).min().values;m288=pd.Series(l).rolling(276).min().values;x288=pd.Series(h).rolling(276).max().values;x48=pd.Series(h).rolling(48).max().values;p_low=pl if g>0 else -ph;p_hi=ph if g>0 else -pl
        i=900;n=len(c);last=-1
        lowj=-1
        for i in range(900,n-30):
            if l[i]==m48[i]: lowj=i;continue
            if lowj<0 or lowj==last: continue
            r=.12*vol[i]*abs(c[i])
            if c[i]-l[lowj]<r: continue
            last=lowj;e=c[i]+sp;R=e-l[lowj]+.02*r
            if R>2.5*r or (sp+cm)/R>.2: continue
            j2=min(np.searchsorted(t,t[i]+3*86400),n);hh=(h[i+1:j2]-e)/R;ll=(l[i+1:j2]-e)/R;z=np.flatnonzero(ll<=-1);k=z[0] if len(z) else len(ll);pk=hh[:k].max() if k else 0
            pr=x48[lowj]-l[lowj];hr=(t[i]//3600)%24;su=((qu<=t[i]+0)&(qu>t[lowj]-300)&(qs==g)).any();su2=((qu>t[lowj]-300)&(qu<=t[lowj]+4*3600)&(qs==g)).any()
            out.append(dict(mode=mode,s=s,g=g,u=int(t[i]),pk=pk,end=c[j2-1]*1. if k==len(ll) else np.nan,cost=(sp+cm)/R,f_година=hr,f_день=int((t[i]//86400+3)%7),f_падіння_4г=pr/(vol[i]*abs(c[i])),f_швидк_падіння=(c[max(lowj-12,0)]-l[lowj])/(vol[i]*abs(c[i])),f_хв_відскоку=(i-lowj)*5,f_діапазон_доби=(x288[i]-m288[i])/(vol[i]*abs(c[i])),f_місце_в_добі=(l[lowj]-m288[i])/(x288[i]-m288[i]+1e-12),f_під_вчор_дном=(p_low[i]-l[lowj])/(vol[i]*abs(c[i])),f_від_вчор_верху=(p_hi[i]-c[i])/(vol[i]*abs(c[i])),f_тренд_1д=(c[i]-c[i-276])/(vol[i]*abs(c[i])),f_тренд_3д=(c[i]-c[i-828])/(vol[i]*abs(c[i])),f_вол_росте=np.sqrt((ret[i-36:i]**2).mean()/(ret[i-276:i]**2).mean()),f_WT_M5=g*w[300][i],f_WT_M15=g*w[900][i],f_WT_H1=g*w[3600][i],f_WT_H4=g*w[14400][i],setup=su,setup4=su2,R=R/(vol[i]*abs(c[i]))))
        # найбільші ноги: зигзаг 0.6 денної волатильності
        dr=1;ext=c[900];ej=900
        for i in range(900,n):
            X=.6*vol[i]*abs(c[i])
            if dr*(c[i]-ext)>0: ext=c[i];ej=i
            elif dr*(ext-c[i])>=X:
                if dr<0: sj=ej;sv=ext
                elif 'sj' in dir() and sj>0: big.append((mode,s,g,int(t[sj]),(ext-sv)/(vol[sj]*abs(sv)),(t[ej]-t[sj])/3600,bool(((qu>t[sj]-900)&(qu<=t[sj]+.15*(t[ej]-t[sj])+900)&(qs==g)).any())))
                dr=-dr;ext=c[i];ej=i
    return out,big
if __name__=='__main__':
    import ms,ms_ind
    J=[(m,s) for m in('dec','aut') for s in ms.MK]+[('ind',s) for s in ms_ind.MK]
    with Pool(2,maxtasksperchild=1) as p: r=p.map(one,J,chunksize=1)
    d=pd.DataFrame([x for a in r for x in a[0]]);b=pd.DataFrame([x for a in r for x in a[1]],columns='mode s g u amp hrs his'.split());d.to_pickle('back.pkl');b.to_pickle('big.pkl')
    # спільні ознаки між ринками
    print(d.groupby('mode').size().to_dict());IX={'NAS100','US500','GER40'}
    x=b[b['mode']=='dec'].sort_values('amp',ascending=False).drop_duplicates(['s','g','u']).head(100);print('100 найбільших ніг грудня: розмір',x.amp.min().round(2),'–',x.amp.max().round(2),'денних вол.; годин медіана',x.hrs.median().round(1),'| сетап на старті',x.his.mean().round(2),'| ринки',x.s.value_counts().to_dict(),'| лонг',(x.g>0).mean())
    hr=(x.u//3600)%24;print('час старту',np.histogram(hr,[0,4,8,10,12,14,16,18,20,24])[0].tolist())
    for m in('dec','aut','ind'):
        q=d[d['mode']==m];print(m,'кандидатів',len(q),'≥3R',(q.pk>=3).mean().round(3),'≥5R',(q.pk>=5).mean().round(3),'≥10R',(q.pk>=10).mean().round(3),'витрати',q.cost.median().round(2),'| із сетапом у момент',q.setup.mean().round(2),(q.pk[q.setup]>=5).mean().round(3),(q.pk[q.setup]>=10).mean().round(3),'без',(q.pk[~q.setup]>=5).mean().round(3),(q.pk[~q.setup]>=10).mean().round(3))
    fs=[c for c in d if c.startswith('f_')];rows=[]
    D=d[d['mode']=='dec'];k5=D.pk>=5
    for f in fs:
        ed=np.unique(D[f].quantile([0,.2,.4,.6,.8,1]).values);ed[0]=-np.inf;ed[-1]=np.inf
        for i in range(len(ed)-1):
            o=[f[2:],f'{ed[i]:.2f}…{ed[i+1]:.2f}']
            for m in('dec','aut','ind'):
                q=d[(d['mode']==m)&(d[f]>ed[i])&(d[f]<=ed[i+1])];y=np.where(q.pk>=5,5,-1)-q.cost;o+=[len(q),(q.pk>=5).mean(),(q.pk>=10).mean(),y.mean()]
            rows.append(o)
    R=pd.DataFrame(rows,columns='ознака межі n k5 k10 ev n2 k5_2 k10_2 ev2 n3 k5_3 k10_3 ev3'.split());pd.set_option('display.width',220,'display.max_rows',200);print(R.sort_values('ev',ascending=False).head(22).round(3).to_string(index=False));z=R[(R.ev>0)&(R.ev2>0)&(R.ev3>0)];print('плюс у трьох:',len(z),'з',len(R));print(z.round(3).to_string(index=False));print('кореляція груд–осінь',R.k5.corr(R.k5_2).round(2),'груд–25/26',R.k5.corr(R.k5_3).round(2),'осінь–25/26',R.k5_2.corr(R.k5_3).round(2))
