from ladder import *
from valbt import P
from exl import get,COST,N
from multiprocessing import Pool
M5=[*range(5,61,5),75,90,120,150,180,240,360]
def feats(r,tfs):
    nb=[];bl=[];top=[];AL=sorted(tfs)
    for f,b,o in zip(r.f.values,r.bot.values,r.op.values):
        L=[f]+[g for g in AL if g>f];b=int(b);o=int(o);S=[a for a in range(len(L)) if b>>a&1];t=max(S);c=[a for a in range(1,t+1) if o>>a&1]
        nb.append(len(S)/len(L));bl.append(len(c)/max(t,1) if t else 0);top.append(L[t]/f)
    r['share'],r['blocked'],r['span']=nb,bl,top;b,k=judge(r,AL,{5,15,30,60,120,240} if AL[0]==5 else {1,3,5,15,30,60,120,240},None);r['std']=k;return r
def go(s):
    d,co=get(s);B={m:(d if m==5 else X.res(d,m)) for m in M5};r=cand(B,[15,30,60]);T=(d.index+pd.Timedelta(minutes=5)).values.astype('datetime64[ns]');H,L,C,O=d.h.values,d.l.values,d.c.values,d.o.values;o=[]
    for x in r.itertuples():
        j=np.searchsorted(T,np.datetime64(x.now),side='right');n=min(j+x.f*40,len(C));R=abs(x.e-x.sl)
        if n-j<2: o.append((np.nan,)*3);continue
        u=((H[j:n]-x.e) if x.sd>0 else(x.e-L[j:n]))/R;v=((L[j:n]-x.e) if x.sd>0 else(x.e-H[j:n]))/R;z=np.flatnonzero(v<=-1);st=z[0] if len(z) else 10**9;sw=1.4e-4*x.e/R/288*1.4
        def h(k): a=np.flatnonzero(u>=k);a=a[0] if len(a) else 10**9;return k-sw*a if a<st else (min(-1.,x.sd*(O[j+st]-x.e)/R)-sw*st if st<10**9 else x.sd*(C[n-1]-x.e)/R-sw*(n-j))
        o.append((h(1),h(3),co*x.e/R))
    r[['r1','r3','cs']]=o;r['s']=s;return r.dropna()
def tab(r,t):
    f=lambda y:f"n={len(y):6d} 1R {(y.r1>=.9).mean():.1%} PF3 {P(y.r3):.2f}→{P(y.r3-y.cs):.2f}"
    print('==',t);print('  усі кандидати      ',f(r));v=r[r['std']==0];print('  валідні (звичні ТФ) ',f(v))
    for a,b in((0,.001),(.001,.2),(.2,.5),(.5,1.01)): print(f'  валідні, проти {a:.0%}-{b:.0%} хвилин',f(v[(v.blocked>=a)&(v.blocked<b)]))
    for a,b in((1,1.01),(1.01,2),(2,4),(4,12),(12,999)): print(f'  дно до {b}× ТФ входу',f(v[(v.span>=a)&(v.span<b)]),'| без жодної хв. проти',f(v[(v.span>=a)&(v.span<b)&(v.blocked==0)]))
    for a,b in((0,.1),(.1,.3),(.3,.6),(.6,1.01)): print(f'  дно видно на {a:.0%}-{b:.0%} ТФ',f(v[(v.share>=a)&(v.share<b)]))
    for a,b in((1,2),(2,3),(3,9)): print(f'  FVG в зоні {a}+',f(v[(v.nf>=a)&(v.nf<b)]))
if __name__=='__main__':
    o=pd.read_pickle('lad2.pkl').reset_index(drop=True);o=feats(o[(o.cs<.5)&o.f.isin([3,5,15,30,60])].reset_index(drop=True),ALL+[240] if 240 not in ALL else ALL);tab(o,'EUR GBP XAU 2026, M3+');tab(o[o.f>=15],'EUR GBP XAU 2026, M15+')
    with Pool(2) as p: r=pd.concat(p.map(go,list(COST)+list(N),chunksize=1),ignore_index=True)
    r=feats(r,M5);r.to_pickle('conf.pkl');tab(r,'23 ринки, M15-H1, усі роки');tab(r[r.now>='2020'],'23 ринки з 2020')
