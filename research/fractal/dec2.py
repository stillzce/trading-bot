import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
Q=pd.read_pickle('htf.pkl')
def one(s):
    d,_=get(s);q=Q[Q.s==s];T=(d.index+pd.Timedelta(minutes=5)).values.astype('datetime64[ns]');H,L=d.h.values,d.l.values;o=[]
    for x in q.itertuples():
        a=np.searchsorted(T,np.datetime64(x.now),side='right');b=min(a+2000,len(H));R=abs(x.e-x.sl);u=((H[a:b]-x.e) if x.sd>0 else(x.e-L[a:b]))/R;v=((L[a:b]-x.e) if x.sd>0 else(x.e-H[a:b]))/R
        z=np.flatnonzero(v<=-1);st=z[0] if len(z) else len(v);w=np.flatnonzero(u[:st]>=1)
        if len(w): i=w[0];o.append((v[:i+1].min(),(i+1)*5/x.f,int(u[:st].argmax()+1)*5/60 if st else np.nan))
        else: o.append((np.nan,np.nan,np.nan))
    q=q.copy();q[['dip','bars1R','hpeak']]=o;return q
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,list(Q.s.unique()),chunksize=1))
    dec=(q.now>='2026-12-01');top=q.peak>=10
    print('FVG попереду ближче 0.6R: груд топ {:.0%} решта {:.0%} | усі роки топ {:.0%} решта {:.0%}'.format(*[(q[m].near<.6).mean() for m in(dec&top,dec&~top,~dec&top,~dec&~top)]))
    r=q[q.dip.notna()]
    for n,m in(('грудень',r.now>='2026-12-01'),('січ-лис 26',(r.now>='2026')&(r.now<'2026-12-01')),('2019-25',(r.now>='2019')&(r.now<'2026')),('до 2019',r.now<'2019')):
        z=r[m];b=z.peak>=10;print(f'{n}: дійшли до 1R {len(z)}, з них ≥10R {b.mean():.1%} | просадка до 1R медіана: топ {z[b].dip.median():.2f} решта {z[~b].dip.median():.2f} | свічок до 1R: топ {z[b].bars1R.median():.1f} решта {z[~b].bars1R.median():.1f} | годин до піка топ {z[b].hpeak.median():.0f}')
        for a,c in((-1,-.75),(-.75,-.5),(-.5,-.25),(-.25,.01)): y=z[(z.dip>a)&(z.dip<=c)];print(f'    просадка {a}..{c}: n={len(y)} далі ≥3R {(y.peak>=3).mean():.0%} ≥5R {(y.peak>=5).mean():.0%} ≥10R {(y.peak>=10).mean():.1%}')
        for a,c in((0,1),(1,3),(3,10),(10,999)): y=z[(z.bars1R>a)&(z.bars1R<=c)];print(f'    1R за {a}-{c} свічок: n={len(y)} ≥3R {(y.peak>=3).mean():.0%} ≥5R {(y.peak>=5).mean():.0%} ≥10R {(y.peak>=10).mean():.1%}')
