# Три ідеї входу, правила записано ДО розрахунку (31.12)
import sys,numpy as np,pandas as pd,pickle,gc,importlib,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
def one(a):
    mode,s=a;import lad as LD;ms=importlib.import_module('ms_ind' if mode=='ind' else 'ms')
    D,base=ms.load(s,mode);n=D.index.values;m0=30 if mode=='dec' else 60;LD.SEC=[m0,300];R0=LD.opp(D[['bo','bh','bl','bc']],base);sec=ms.secs
    if mode=='dec': q=pd.read_pickle('d720.pkl');q=q[q.s==s]
    elif mode=='aut': q=pd.read_pickle('nine.pkl');q=q[(q.s==ms.AL.get(s,s))&(q.now<'2026-11-28')]
    else: q=pd.read_pickle('sd2.pkl');q=q[(q.s==s)&(q.now<'2026-08-31')]
    kn=((q.mv1440<-.2)&(q.wt60<-15)&(q.wt30<10)).values;q=q[~kn];u=sec(pd.DatetimeIndex(q.now));cm=0. if mode=='ind' else ms.CM.get(s,5e-5)
    ny=2e-4 if s not in('EURUSD','GBPUSD','AUDUSD','NZDUSD','USDCAD') else 1e-4
    bo,bh,bl,bc,ao,ah,al,ac=(D[c].values for c in('bo','bh','bl','bc','ao','ah','al','ac'))
    def man(j,e,sl,g):     # вхід за ціною e, діє з бару j; -> R нетто, пік, час
        R=g*(e-sl);j2=min(np.searchsorted(n,n[j]+3*86400),len(n))
        if g>0: h,l,c,o=(bh[j:j2]-e)/R,(bl[j:j2]-e)/R,(bc[j:j2]-e)/R,(bo[j:j2]-e)/R
        else: h,l,c,o=(e-al[j:j2])/R,(e-ah[j:j2])/R,(e-ac[j:j2])/R,(e-ao[j:j2])/R
        p=np.maximum.accumulate(h);S=np.where(np.r_[0,p[:-1]]>=2,0,-1.);z=np.flatnonzero(l<=S);k=z[0] if len(z) else 10**9;x=len(c)-1
        for m,a0,b0 in((m0,1,6),(300,6,1e9)):
            v=R0[m,g][0];v=v[(v>n[j])&(v<=n[j2-1])];w=np.searchsorted(n[j:j2],v);w=w[(p[w]>=a0)&(p[w]<b0)]
            if len(w): x=min(x,w[0])
        y=min(S[k],max(o[k],l[k])) if k<=x else c[x];kk=min(k,x);nt=n[j+kk]//86400-n[j]//86400
        return y-cm/R-nt*ny*e/R,p[kk]
    out=[]
    for r,t in zip(q.itertuples(),u):
        g=r.sd;j=np.searchsorted(n,t);jd=np.searchsorted(n,t+86400)
        if jd>=len(n) or jd-j<30: continue
        e=ao[j] if g>0 else bo[j];sp=ao[j]-bo[j];R=g*(e-r.sl)
        if R<=0: continue
        d=dict(mode=mode,s=s,u=t,sd=g,base=r.base,cost=(sp+cm)/R)
        if d['cost']<=.2: d['b'],d['bp']=man(j,e,r.sl,g)
        # 1: стоп вибито -> повернення за рівень
        lo=(bl if g>0 else -ah)[j:jd];z=np.flatnonzero(lo<=g*r.sl)
        if d['cost']<=.2 and len(z):
            k=j+z[0]
            hi=((bh if g>0 else -al)[j:k+1].max()-g*e)/R
            d['pk0']=hi;L4=np.searchsorted(n,n[k]+4*3600);cl=(bc if g>0 else -ac)[k:L4];tm=n[k:L4];ok=(cl>g*r.sl)&((tm+base)%60==0);w=np.flatnonzero(ok)
            if len(w) and k+w[0]+1<len(n)-30:
                i=k+w[0]+1;low=(bl if g>0 else -ah)[k:i].min();e1=ao[i] if g>0 else bo[i];R1=g*e1-low
                if R1>0 and (ao[i]-bo[i]+cm)/R1<=.2 and i<np.searchsorted(n,t+2*86400): d['a'],d['ap']=man(i,e1,g*low-g*1e-9*abs(e1),g);d['ar']=R1/R
        # 2: лімітка на половині шляху
        lv=g*e-.5*R;askl=(al if g>0 else -bh)[j:np.searchsorted(n,t+4*3600)];hh=(bh if g>0 else -al)[j:j+len(askl)];f=np.flatnonzero(askl<=lv);y1=np.flatnonzero(hh>=g*e+R);d['fill']=0
        if len(f) and (not len(y1) or f[0]<=y1[0]) and (sp+cm)/(.5*R)<=.2 and j+f[0]<len(n)-30:
            i=j+f[0];
            if (bl if g>0 else -ah)[i]<=g*r.sl: d['l'],d['lp']=-1-cm/(.5*R),0
            else: d['l'],d['lp']=man(i,g*lv,r.sl,g)
            d['fill']=1
        out.append(d)
    return out
if __name__=='__main__':
    import ms,ms_ind
    J=[('dec',s) for s in ms.MK]+[('aut',s) for s in ms.MK]+[('ind',s) for s in ms_ind.MK]
    with Pool(2,maxtasksperchild=1) as p: d=pd.DataFrame([x for r in p.imap_unordered(one,J) for x in r])
    d.to_pickle('three.pkl');pf=lambda y:y[y>0].sum()/max(-y[y<0].sum(),1e-9)
    def st(q,c,pc):
        q=q[q[c].notna()];y=q[c].values
        if len(y)<10: return f'n{len(y)}'
        w=pd.Series(y).groupby((q.u//86400).values).sum();return f'n{len(y):5d} {y.mean():+.3f}R PF{pf(y):.2f} WR{(y>0).mean():.0%} t{y.sum()/np.sqrt((w**2).sum()):+.1f} 5R+ {(q[pc]>=5).mean():.0%} 10R+ {(q[pc]>=10).mean():.0%} без3 {np.sort(y)[:-3].mean():+.2f}'
    IX={'NAS100','US500','GER40','SPY','QQQ','IWM','EWJ'};US={'EURUSD':-1,'GBPUSD':-1,'AUDUSD':-1,'NZDUSD':-1,'USDCAD':1};CR={'BTC','ETH','SOL'};ME={'XAUUSD','PAXG','XAG'}
    d['gr']=[('i',g) if s in IX else ('u',g*US[s]) if s in US else ('c',g) if s in CR else ('m',g) if s in ME else ('o',g) if s=='CL' else ('s',g) for s,g in zip(d.s,d.sd)]
    d['one']=False
    for (m,g),x in d[d.b.notna()].sort_values('u').groupby(['mode','gr']):
        last=-1e18;cur=[]
        def flush():
            if cur: b=max(cur,key=lambda i:(d.base[i],-d.cost[i]));d.loc[b,'one']=True
        for i,t in zip(x.index,x.u):
            if t-last>900: flush();cur=[];last=t
            cur.append(i)
        flush()
    for m,n in(('dec','ГРУДЕНЬ'),('aut','ВЕР–ЛИС'),('ind','СІЧ25–СЕР26')):
        q=d[d['mode']==m];print('\n',n);print('  база        ',st(q,'b','bp'));print('  1 після стопу',st(q,'a','ap'),'| ризик новий/старий',round(q.ar.median(),2));print('  1 ті самі, база',st(q[q.a.notna()],'b','bp'));print('  2 лімітка    ',st(q,'l','lp'));print('  2 база тих самих',st(q[q.l.notna()],'b','bp'),'| пропущені',st(q[q.l.isna()],'b','bp'));print('  3 одна       ',st(q[q.one],'b','bp'),'| відкинуті',st(q[~q.one],'b','bp'))
