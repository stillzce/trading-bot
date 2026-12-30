# УСІ секунди на всьому грудні: S1 + діри заповнені S15. Рахуємо в процесі, без великих файлів
import sys,lzma,pickle,time,gc,os,numpy as np,pandas as pd,lad as LD
from lad import Q,PT
TF=[1,3,5,7,10,12,15,17]+list(range(20,61))+[70,80,90,105,120,150,180,240,300,600]
CO=['bo','bh','bl','bc','ao','ah','al','ac']
def rd(s,tg):
    f=f'/home/claude/rs2/data/{s}_s1{tg}.xz'
    if not os.path.exists(f): return None
    o=pickle.loads(lzma.decompress(open(f,'rb').read()));t=np.cumsum(o['t']);bc=np.cumsum(o['bc'].astype('int64'));p=PT.get(s,1e-5);return pd.DataFrame({c:(bc if c=='bc' else bc+o[c])*p for c in CO},index=t)
def one(s):
    t0=time.time();D=pd.concat([x for x in(rd(s,g) for g in('','_x','_r')) if x is not None]);D=D[~D.index.duplicated()].sort_index()
    z=LD.load(s,'s15')[0];miss=np.setdiff1d(z.index.values//3600,D.index.values//3600);D=pd.concat([D,z[np.isin(z.index.values//3600,miss)][CO]]).sort_index();del z;mh=len(miss)/len(np.unique(D.index.values//3600))
    LD.SEC=TF;S=LD.opp(D,1);S={k:v[0] for k,v in S.items()};t=D.index.values;ms=set(miss.tolist())
    q=Q[Q.s==s];kn=((q.mv1440<-.2)&(q.wt60<-15)&(q.wt30<10)).values;com=.06 if s=='XAUUSD' else 0 if s in('NAS100','US500','GER40') else 5e-5
    q=q[~kn&(q.spr+com/q.R<=.2).values];tu=(pd.DatetimeIndex(q.now)-pd.Timedelta(hours=7)).tz_localize('America/New_York').tz_convert('UTC').tz_localize(None).values.astype('datetime64[s]').astype('int64');out=[]
    for x,tn in zip(q.itertuples(),tu):
        g=x.sd;j=np.searchsorted(t,tn);j2=np.searchsorted(t,tn+3*86400)
        if j2-j<200: continue
        e=D.ao.values[j] if g>0 else D.bo.values[j];R=g*(e-x.sl)
        if R<=0: continue
        h,l,c=((g*(D[k].values[j:j2]-e)/R).astype('f4') for k in(('bh','bl','bc') if g>0 else('al','ah','ac')));tt=t[j:j2];z=np.flatnonzero(l<=-1);st=z[0] if len(z) else 10**9;n=len(c);h=h[:min(st+1,n)];p=np.maximum.accumulate(h);L=len(p);co=com/x.R;r={'i':x.Index,'s':s,'now':x.now,'pk':p[-1],'gap':len(ms.intersection(range(tn//3600,tn//3600+3)))}
        sg={}
        for m in TF:
            v=S[m,g];k=np.searchsorted(tt,v[(v>tn)&(v<=tt[L-1])]);sg[m]=k[k<L]
        end=-1. if st<10**9 else c[-1]
        def ex(plan,pre=None):
            b=10**9
            for a,o,m in plan:
                k=sg[m];k=k[(p[k]>=a)&(p[k]<o)]
                if len(k): b=min(b,k[0])
            if pre is not None: b=min(b,pre)
            return (c[b] if b<min(st,n) else end)-co
        I=1e9
        for m in TF: r['s',m]=ex([(1,I,m)]);r['m',m]=ex([(1,6,m),(6,I,300)])
        k1=np.searchsorted(p,1)
        P=[(1,6,30),(6,I,300)]
        for m in(1,3,5,10,15,20,30,45,60,120):
            k=sg[m][sg[m]<k1]
            for a,o in((-9,.3),(.3,1),(.5,1),(.7,1),(-9,1)):
                w=k[(p[k]>=a)&(p[k]<o)];r['p',m,a,o]=ex(P,w[0] if len(w) else None)
        for a in(.3,.5,.7):     # була a, повернулась у 0
            ka=np.searchsorted(p,a);w=np.flatnonzero(c[ka:min(k1,L)]<=0);r['z',a]=ex(P,ka+w[0] if len(w) and ka<k1 else None)
        # згода: частка ТФ, що дали розворот від останнього максимуму
        for lo,hi in((20,60),(5,60),(20,300)):
            T=[m for m in TF if lo<=m<=hi];ev=sorted((k,m) for m in T for k in sg[m] if p[k]>=1);
            for th in(.05,.1,.2,.3,.5,.7):
                A=set();top=0;b=None
                for k,m in ev:
                    if p[k]>top+1e-6: A=set();top=p[k]
                    A.add(m)
                    if len(A)>=th*len(T): b=k;break
                r['g',lo,hi,th]=(c[b] if b is not None and b<min(st,n) else end)-co
        out.append(r)
    print(s,len(out),f'діри {mh:.0%}',round(time.time()-t0),flush=True);return out
if __name__=='__main__':
    r=one(sys.argv[1]);pickle.dump(r,open(f's1f_{sys.argv[1]}.pkl','wb'))
