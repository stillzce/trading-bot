import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import pandas as pd,numpy as np,warnings;warnings.filterwarnings('ignore')
d7=pd.read_pickle('d720.pkl').replace([np.inf],99);TH=lambda f,p:d7[f].astype(float).quantile(p)
t={'d30hi':TH('d30',.66),'conf':TH('conf',.66),'wt15':TH('wt15',.66),'er1440':TH('er1440',.34),'wt120':TH('wt120',.66),'d30lo':TH('d30',.34),'wt5':TH('wt5',.66),'mv1440':TH('mv1440',.66),'er60':TH('er60',.66),'mv240':TH('mv240',.34),'d5':TH('d5',.66),'pos':TH('pos',.66)}
def rules(q,idx):
    x=q.replace([np.inf],99);br=np.array([((x.now<=a)&(x.now>a-pd.Timedelta(hours=2))&x.s.isin(idx)&(x.s!=s)&(x.sd==sd)).any() if s in idx else False for a,s,sd in zip(x.now,x.s,x.sd)])
    return [(x.fail==0)&(x.d30>t['d30hi'])&(x.conf>t['conf']),(x.wt15>t['wt15'])&(x.er1440<=t['er1440']),(x.sd>0)&(x.wt120>t['wt120'])&(x.d30<=t['d30lo']),(x.spr<=.1)&(x.wt5>t['wt5'])&(x.mv1440>t['mv1440']),(x.fail==0)&(x.er60>t['er60'])&(x.mv240<=t['mv240']),pd.Series(br,index=x.index)&(x.wt5>t['wt5']),(x.d5>t['d5'])&(x.conf>t['conf'])&(x.pos>t['pos'])]
# самоперевірка на грудні
c=pd.read_csv('dec_set.csv')['взяти'].values;r=np.logical_or.reduce([a.values for a in rules(d7,['NAS100','US500','GER40'])]);print('самоперевірка: збіг із набором',(r==c).mean(),r.sum(),c.sum())
def dd(q):
    q=q.sort_values(['now','f']).reset_index(drop=True);k=[];La={}
    for x in q.itertuples():
        a=La.setdefault((x.s,x.sd),[]);ok=not any(x.now-u<pd.Timedelta(hours=48) and abs(sl-x.sl)<.25*max(R,x.R) for sl,R,u in a);k.append(ok)
        if ok:a.append((x.sl,x.R,x.now))
    return q[k].reset_index(drop=True)
sp={};px={}
for s in('EURUSD','GBPUSD','XAUUSD','NAS100','US500'): z=np.load(f'sec/{s}_s15.npz');sp[s]=np.nanmedian(z['ac']-z['bc']);px[s]=np.nanmedian(z['bc'])
a=pd.read_pickle('t5_new.pkl');a=a[(a.k!='sec')&(a.now>='2026-08-28')&a.g1.notna()].copy();CR=['BTC','ETH','SOL']
def cost(x):
    e=x.e;s=x.s
    return np.select([s=='EURUSD',s=='GBPUSD',s=='XAUUSD',s=='QQQ',s.isin(['SPY','IWM']),s.isin(CR)],[sp['EURUSD']+5e-5,sp['GBPUSD']+5e-5,sp['XAUUSD']+.06,sp['NAS100']/px['NAS100']*e,sp['US500']/px['US500']*e,1e-3*e],1e-4*e)
a['cost']=cost(a);a['spr']=a.cost/a.R;a.loc[a.s.isin(['EURUSD','GBPUSD']),'spr']=(a.cost-5e-5)/a.R;a.loc[a.s=='XAUUSD','spr']=(a.cost-.06)/a.R;a['c']=a.cost/a.R
def comp(m,T):
    m=m.sort_values('now');eq=1000
    for g in m[f'g{T}']-m.c: eq*=1+.01*g
    return eq
def line(n,x,T=1):
    y=x[f'g{T}']-x.c;return f"{n:22s} n{len(x):5d} WR {(y>0).mean():.0%} PF {y[y>0].sum()/max(-y[y<0].sum(),1e-9):.2f} сер {y.mean():+.2f}R $1000→{comp(x,T):,.0f}"
for lab,S,idx in(('EUR GBP золото NASDAQ(QQQ) S&P(SPY)',['EURUSD','GBPUSD','XAUUSD','QQQ','SPY'],['QQQ','SPY']),('УСІ 22 ринки',list(a.s.unique()),['QQQ','SPY','IWM'])):
    q=dd(a[a.s.isin(S)]);r=np.logical_or.reduce([v.values for v in rules(q,idx)]);q['r']=r;q=q[q.now>='2026-09-01'];q['m']=q.now.dt.month;print('\n####',lab)
    for T in(1,3,5):
        print('ціль',T)
        for m in(9,10,11,12): print('  за правилами',line(str(m),q[q.r&(q.m==m)],T),' || усі',line('',q[q.m==m],T))
        print('  за правилами',line('вер–лис',q[q.r&(q.m<12)],T),' || усі',line('',q[q.m<12],T));print('  за правилами',line('вер–груд',q[q.r],T),' || усі',line('',q,T))
    if S!=list(a.s.unique()): print({s:line('',q[q.r&(q.s==s)&(q.m<12)]) for s in S});
    q=q.reset_index(drop=True);[print('  правило',i+1,'вер–лис',line('',q[v.values&(q.m<12)]),'| груд',line('',q[v.values&(q.m==12)])) for i,v in enumerate(rules(q,idx))]
print(a.groupby('s').now.max().loc[['EURUSD','GBPUSD','XAUUSD','QQQ','SPY']])
