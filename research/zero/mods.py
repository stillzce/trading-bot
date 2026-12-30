import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
M,D=pd.read_pickle('base.pkl');D={k:v for k,v in D.items()}
IDX=['US500','NAS100','US30','US2000','GER40','EU50','FRA40','UK100','JP225','HK50','AUS200'];COM=['XAUUSD','XAG','OIL','BRENT','COPPER'];CRY=['BTC','ETH'];FX=[k for k in D if k not in IDX+COM+CRY];ALL=IDX+COM+CRY+FX
G={k:'idx' for k in IDX}|{k:'com' for k in COM}|{k:'cry' for k in CRY}|{k:'fx' for k in FX}
# витрати туди-назад, частки ціни (з запасом)
RT={'US500':.8,'NAS100':.9,'US30':.8,'US2000':2.5,'GER40':.8,'EU50':3,'FRA40':1.5,'UK100':1.5,'JP225':2,'HK50':4,'AUS200':2.5,'XAUUSD':1.5,'XAG':6,'OIL':5,'BRENT':5,'COPPER':7,'BTC':12,'ETH':12,'EURUSD':1.0,'GBPUSD':1.3,'USDJPY':1.2,'AUDUSD':1.6,'NZDUSD':2.2,'USDCAD':1.5,'USDCHF':1.6,'EURGBP':1.6,'EURJPY':1.6,'EURCHF':1.8,'GBPJPY':2}
RT={k:RT.get(k,2.8 if k[-3:] not in('NOK','SEK') else 5)*1e-4 for k in ALL}
FF={2004:1.35,2005:3.2,2006:5,2007:5,2008:1.9,2016:.4,2017:1,2018:1.8,2019:2.2,2020:.4,2021:.1,2022:1.7,2023:5,2024:5.1,2025:4.2,2026:3.7}
C=pd.DataFrame({k:D[k].c for k in ALL}).sort_index();C=C[C.index.dayofweek<5]
O=pd.DataFrame({k:D[k].o for k in ALL}).reindex(C.index);H=pd.DataFrame({k:D[k].h for k in ALL}).reindex(C.index);L=pd.DataFrame({k:D[k].l for k in ALL}).reindex(C.index)
CF=C.ffill(limit=5);R=CF.pct_change().where(C.notna()|CF.notna());R=R.clip(-.5,.5)
V=(R.ewm(span=40,min_periods=30).std()*16).clip(lower=.03);V=np.maximum(V,.6*V.rolling(500,min_periods=60).median())
ff=pd.Series(C.index.year,C.index).map(lambda y:FF.get(y,.15))/100
FL=pd.DataFrame(0.,C.index,ALL);FS=FL.copy()
for k in ALL:
    if G[k]=='idx': FL[k]=ff+.025-.02;FS[k]=.025-ff+.02   # дивіденди ~2% враховано приблизно
    elif G[k]=='com': FL[k]=ff+.025 if k in('XAUUSD','XAG') else .04;FS[k]=(.025-ff).clip(lower=0) if k in('XAUUSD','XAG') else .04
    elif G[k]=='cry': FL[k]=.10;FS[k]=.03
    else: FL[k]=.01;FS[k]=.01
def pnl(S,buf=.0,gross=1.,tv=.10):
    """S: сигнал -1..1 на закриття дня -> денний результат кожного ринку у частках рахунку при ризику tv/рік на ринок"""
    W=(S*tv/V).clip(-4,4).where(CF.notna()).fillna(0)
    if buf:
        a=W.values.copy();b=(tv/V).fillna(0).values
        for i in range(1,len(a)): keep=np.abs(a[i]-a[i-1])<buf*b[i];a[i]=np.where(keep,a[i-1],a[i])
        W=pd.DataFrame(a,W.index,W.columns)
    w=W.shift(1).fillna(0);nd=pd.Series(W.index,W.index).diff().dt.days.fillna(1)
    fin=(w.clip(lower=0)*FL+(-w).clip(lower=0)*FS).mul(nd,axis=0)/365
    co=W.diff().abs().fillna(0)*pd.Series(RT)/2
    return w*R.fillna(0)-co.shift(0)-fin,W
P=[('≤2017','2004','2017'),('2018–21','2018','2021'),('2022–26','2022','2026')]
def port(X):   # рівний ризик між групами, що активні
    n=(X!=0).rolling(60,min_periods=1).max().sum(axis=1).clip(lower=1);return X.sum(axis=1)/np.sqrt(n)
def sh(x,a,b): x=x[a:b];x=x[x.ne(0).cumsum()>0];return x.mean()/x.std()*np.sqrt(256) if len(x)>100 and x.std()>0 else np.nan
def show(n,X,lock=True,groups=True):
    y=port(X) if isinstance(X,pd.DataFrame) else X;o=f'{n:52s}'+' '.join(f'{l}:{sh(y,a,b):+.2f}' for l,a,b in(P[:2] if lock else P))
    if groups and isinstance(X,pd.DataFrame): o+=' | '+' '.join(f"{g} {sh(port(X[c]),'2004','2017'):+.2f}/{sh(port(X[c]),'2018','2021'):+.2f}" for g,c in(('інд',IDX),('сир',COM),('вал',FX),('крипт',CRY)) if X[c].abs().sum().sum()>0)
    print(o,flush=True);return y
