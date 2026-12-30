# СУПРОВІД «СХОДИНКОЮ»: ТФ виходу росте разом із досягнутим R. Дані: S1 (або S15). Вихід = перший зустрічний сигнал на поточному або старшому ТФ
import sys,os,lzma,pickle,itertools;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
T0=pd.Timestamp('2026-01-01');PT={'XAUUSD':1e-3,'NAS100':1e-3,'US500':1e-3,'GER40':1e-3};SEC=[1,3,5,10,15,20,25,30,45,60,120,180,300,600,900]
Q=pd.read_pickle('d720.pkl')
def load(s,mode):
    if mode=='s1':
        o=pickle.loads(lzma.decompress(open(f'/home/claude/rs2/data/{s}_s1.xz','rb').read()));t=np.cumsum(o['t']);bc=np.cumsum(o['bc'].astype('int64'));p=PT.get(s,1e-5);D=pd.DataFrame({c:(bc if c=='bc' else bc+o[c])*p for c in('bo','bh','bl','bc','ao','ah','al','ac')},index=t);D=D[~D.index.duplicated()].sort_index();T=D.index.values;g=np.flatnonzero(np.diff(T)>5400);g=[i for i in g if not(pd.Timestamp(T[i],unit='s').dayofweek==4 and pd.Timestamp(T[i],unit='s').hour>=20)];D=D.iloc[:g[0]+1] if g else D
        return D,1
    z=np.load(f'sec/{s}_s15.npz');return pd.DataFrame({c:z[c] for c in('bo','bh','bl','bc','ao','ah','al','ac')},index=z['t']),15
def wt(o,h,l,c):
    b=pd.DataFrame({'o':o,'h':h,'l':l,'c':c});return np.asarray(X.wt(b))
def opp(D,base):   # зустрічні сигнали на кожному ТФ: (а) WT був у зоні за 12 свічок і тіло закрилось за FVG; (б) WT вийшов із зони
    out={}
    for m in SEC:
        if m<base or m%base: continue
        k=D.index.values//m;i=np.flatnonzero(np.r_[True,k[1:]!=k[:-1]]);h=np.maximum.reduceat(D.bh.values,i);l=np.minimum.reduceat(D.bl.values,i);o=D.bo.values[i];c=D.bc.values[np.r_[i[1:]-1,len(D)-1]];end=(k[i]+1)*m;w=wt(o,h,l,c);r=pd.Series(w)
        for sd in(1,-1):   # сигнал проти позиції sd: для лонга шукаємо вершину
            W=sd*w;z=pd.Series(W).rolling(12,min_periods=1).max().values>=60;H,L,C=(h,l,c) if sd>0 else (-l,-h,-c)
            # остання жива бичача FVG під ціною: рівень = high[k-2]; закриття нижче = злам
            g=np.r_[False,False,L[2:]>H[:-2]];lv=pd.Series(np.where(g,np.r_[np.nan,np.nan,H[:-2]],np.nan)).ffill(limit=30).values
            br=z&(C<lv)&(np.r_[np.nan,C[:-1]]>=np.r_[np.nan,lv[:-1]]);ex=(W<60)&(np.r_[0,W[:-1]]>=60)
            out[m,sd]=(end[br],end[ex])
    return out
def one(a):
    s,mode=a;D,base=load(s,mode);S=opp(D,base);t=D.index.values;q=Q[Q.s==s];tu=(pd.DatetimeIndex(q.now)-pd.Timedelta(hours=7)).tz_localize('America/New_York').tz_convert('UTC').tz_localize(None).values.astype('datetime64[s]').astype('int64');out=[]
    for x,tn in zip(q.itertuples(),tu):
        g=x.sd;j=np.searchsorted(t,tn);j2=np.searchsorted(t,tn+3*86400)
        if j2-j<50 or (mode=='s1' and t[-1]-tn<6*3600): continue
        e=D.ao.values[j] if g>0 else D.bo.values[j];R=g*(e-x.sl)
        if R<=0: continue
        h,l,c=((g*(D[k].values[j:j2]-e))/R for k in(('bh','bl','bc') if g>0 else('al','ah','ac')));tt=t[j:j2];z=np.flatnonzero(l<=-1);st=z[0] if len(z) else 10**9;pk=np.maximum.accumulate(h);sg={}
        for (m,sd),(b,ex) in S.items():
            for n,v in(('F' if sd==g else 'f',b),('W' if sd==g else 'w',ex)): p=np.searchsorted(v,tn+1,side='right');p2=np.searchsorted(v,tt[-1],side='right');k=np.searchsorted(tt,v[p:p2],side='left');sg[n,m]=k[k<len(tt)]
        out.append((x.Index,h,l,c,pk,st,sg,tt-tn))
    return s,out
def run(tr,plan,kind,be=None):   # plan: [(R від, ТФ)], вихід на першому сигналі потрібного ТФ при досягнутому піку
    ix,h,l,c,pk,st,sg,_=tr;best=len(c)-1
    for i,(r0,m) in enumerate(plan):
        r1=plan[i+1][0] if i+1<len(plan) else 1e9;k=sg.get((kind,m),np.empty(0,int));k=k[(pk[k]>=r0)&(pk[k]<r1)]
        if len(k): best=min(best,k[0])
    if be is not None:   # захист: після піку be[0] стоп на be[1]
        a=np.searchsorted(pk,be[0]);
        if a<len(c):
            b=np.flatnonzero(l[a+1:]<=be[1])
            if len(b) and a+1+b[0]<min(best,st): return min(be[1],c[a+1+b[0]]) if c[a+1+b[0]]<be[1] else be[1]
    return -1. if st<=best else c[best]
if __name__=='__main__':
    mode=sys.argv[1]
    with Pool(2) as p: r=p.map(one,[(s,mode) for s in Q.s.unique()],chunksize=1)
    pickle.dump([(s,x) for s,o in r for x in o],open(f'lad2_{mode}.pkl','wb'),protocol=4);print(mode,sum(len(o) for _,o in r))
