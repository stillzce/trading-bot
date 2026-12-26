# research only: контекст, якого ще не перевіряли. Усі ознаки лише зі свічок, закритих до входу.
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
Q=pd.read_pickle('htf.pkl')
PE={'EURUSD':['GBPUSD'],'GBPUSD':['EURUSD'],'AUDUSD':['NZDUSD'],'NZDUSD':['AUDUSD'],'SPX':['NAS','USA30IDXUSD'],'NAS':['SPX','USA30IDXUSD'],'USA30IDXUSD':['SPX','NAS'],'USSC2000IDXUSD':['SPX','NAS'],'DAX':['EUSIDXEUR','FRAIDXEUR'],'EUSIDXEUR':['DAX','FRAIDXEUR'],'FRAIDXEUR':['DAX','EUSIDXEUR'],'GBRIDXGBP':['DAX','EUSIDXEUR'],'OIL':['BRENTCMDUSD'],'BRENTCMDUSD':['OIL'],'XAU':['XAGUSD'],'XAGUSD':['XAU'],'BTCUSD':['ETHUSD'],'ETHUSD':['BTCUSD'],'JP225':['SPX','NAS'],'HKGIDXHKD':['AUSIDXAUD','JP225'],'AUSIDXAUD':['SPX','JP225'],'COPPERCMDUSD':['AUDUSD','XAGUSD'],'USDJPY':['EURUSD','GBPUSD']}
INV={('USDJPY','EURUSD'),('USDJPY','GBPUSD')}
m5=np.timedelta64(5,'m');H=np.timedelta64(1,'h')
def arr(s):
    d,_=get(s);return d,(d.index.values.astype('datetime64[ns]')+m5),d.o.values,d.h.values,d.l.values,d.c.values
def one(s):
    d,T,o,h,l,c=arr(s);q=Q[Q.s==s].sort_values('now').copy();n=q.now.values.astype('datetime64[ns]')
    D=d.resample('1D').agg({'o':'first','h':'max','l':'min','c':'last'}).dropna();DE=(D.index+pd.Timedelta('1D')).values.astype('datetime64[ns]')
    atr=(D.h-D.l).rolling(14).mean().values;P=[(p,-1 if (s,p) in INV else 1)+arr(p)[1:] for p in PE[s]]
    hist=[];R=[]
    for x,t in zip(q.itertuples(),n):
        j=np.searchsorted(T,t,side='right');sd=x.sd;r={};rk=abs(x.e-x.sl);k=np.searchsorted(DE,t,side='right')-1
        if j<600 or k<15: R.append(r);continue
        A=atr[k];nb=x.f//5
        LO=(l if sd>0 else -h);HI=(h if sd>0 else -l);C=sd*c;OO=sd*o;e=sd*x.e;sl=sd*x.sl
        w=np.searchsorted(T,t-24*H,side='right');a=j-1-np.argmin(LO[w:j][::-1]) if j>w else j-1   # дно за 24 год
        # власне дно сетапу: остання свічка, де ціна була на стопі
        z=np.flatnonzero(LO[max(j-60*nb,0):j]<=sl+rk*.12);b=max(j-60*nb,0)+z[-1] if len(z) else j-1
        r['bars_from_low']=(j-b)/nb
        # свічка закріпу на ТФ сетапу
        i0=max(j-nb,0);rg=HI[i0:j].max()-LO[i0:j].min();bd=C[j-1]-OO[i0]
        pr=[HI[j-nb*(g+1):j-nb*g].max()-LO[j-nb*(g+1):j-nb*g].min() for g in range(1,15)]
        r['disp']=rg/np.mean(pr);r['body']=bd/rg if rg>0 else 0;r['closepos']=(C[j-1]-LO[i0:j].min())/rg if rg>0 else .5
        # новий мінімум відносно попередніх 24 год (без самого дна) 
        w0=np.searchsorted(T,T[b]-24*H);lb=max(b-12*nb,w0)
        own=len(LO[w0:lb])>0 and sl<LO[w0:lb].min();r['own_new_low']=own
        pe=[]
        for p,iv,PT,po,ph,pl,pc in P:
            g=sd*iv;pj=np.searchsorted(PT,t,side='right')
            if pj<300 or t-PT[pj-1]>np.timedelta64(30,'m'): continue
            PL=(pl if g>0 else -ph);PC=g*pc;tb=T[b];pw=np.searchsorted(PT,tb-24*H);pm=np.searchsorted(PT,T[lb]);
            if pm-pw<30 or pj<=pm: continue
            pa=np.mean(np.abs(np.diff(pc[pj-289:pj])))*17 # ~масштаб денного ходу
            nl=PL[pm:pj].min()<PL[pw:pm].min()
            mv=(PC[pj-1]-PC[max(np.searchsorted(PT,tb,side='right')-1,0)])/pa
            pe.append((nl,mv,(PC[pj-1]-PC[pj-13])/pa,(PC[pj-1]-PC[max(pj-289,0)])/pa))
        if pe:
            nl=[v[0] for v in pe];r['peer_new_low']=np.mean(nl);r['smt']=own and not any(nl);r['smt_rev']=(not own) and all(nl);r['both_low']=own and all(nl)
            r['peer_since_low']=np.mean([v[1] for v in pe]);r['peer_1h']=np.mean([v[2] for v in pe]);r['peer_24h']=np.mean([v[3] for v in pe])
        # спроби: сигнали в той самий бік за 24 год, та скільки з них уже вибито
        S=[(tt,ss,sls) for tt,ss,sls in hist if t-tt<=24*H and tt<t];r['try_n']=len({tt for tt,ss,_ in S if ss==sd});r['opp_n']=len({tt for tt,ss,_ in S if ss!=sd})
        r['failed_n']=sum(1 for tt,ss,sls in S if ss==sd and (LO[np.searchsorted(T,tt,side='right'):j].min(initial=1e18)<=sls));hist.append((t,sd,sl));hist=hist[-60:]
        # місце в сьогоднішньому і тижневому діапазоні, ціна відкриття
        dd=np.searchsorted(T,D.index.values[min(k+1,len(D)-1)].astype('datetime64[ns]'),side='right');dd=min(dd,j-1)
        r['vs_dayopen']=(e-OO[dd])/A;hh,ll=HI[dd:j].max(),LO[dd:j].min();r['day_used']=(hh-ll)/A;r['pos_today']=(e-ll)/(hh-ll) if hh>ll else .5
        wk=pd.Timestamp(t).normalize()-pd.Timedelta(days=pd.Timestamp(t).dayofweek);ww=min(np.searchsorted(T,np.datetime64(wk),side='right'),j-1);hw,lw=HI[ww:j].max(),LO[ww:j].min();r['pos_week']=(e-lw)/(hw-lw) if hw>lw else .5;r['vs_weekopen']=(e-OO[ww])/A
        # стиснення: діапазон 6 год до дна проти звичайного
        r['squeeze']=(HI[max(b-72,0):b+1].max()-LO[max(b-72,0):b+1].min())/A
        r['stop_vs_leg']=rk/max(HI[max(b-72,0):b+1].max()-sl,1e-12)
        r['fall_speed']=(HI[max(b-12,0):b+1].max()-sl)/A
        # денний контекст: закриття вчора за позавчорашнім екстремумом або зняття з поверненням
        dh,dl2,dc=(D.h.values,D.l.values,D.c.values) if sd>0 else(-D.l.values,-D.h.values,-D.c.values)
        r['ctx']=1 if dc[k]>dh[k-1] or(dl2[k]<dl2[k-1] and dc[k]>dl2[k-1] and not dh[k]>dh[k-1]) else -1 if dc[k]<dl2[k-1] or(dh[k]>dh[k-1] and dc[k]<dh[k-1] and not dl2[k]<dl2[k-1]) else 0
        r['yday_dir']=(dc[k]-sd*D.o.values[k])/A;r['inside_yday']=bool(D.h.values[k]<D.h.values[k-1] and D.l.values[k]>D.l.values[k-1])
        r['yday_rng']=(D.h.values[k]-D.l.values[k])/A
        pw10=10**np.floor(np.log10(x.e)-1.0001);st=pw10/ (1 if x.e/pw10<30 else 1);r['round']=abs((x.sl/st)-round(x.sl/st))*st/A
        h1=j-j%1;r['h4_mom']=(C[j-1]-C[max(j-49,0)])/A
        R.append(r)
    F=pd.DataFrame(R,index=q.index);return pd.concat([q,F],axis=1)
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,list(Q.s.unique()),chunksize=1))
    q.to_pickle('nctx.pkl');print(len(q));print(q.iloc[:,72:].describe().T.round(2).to_string())
