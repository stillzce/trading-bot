import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
q=pd.read_pickle('modes.pkl').replace([np.inf],99);A=[]
for s in q.s.unique():
    z=np.load(f'sec/{s}_s15.npz');D=pd.DataFrame({c:z[c] for c in z.files if c!='t'},index=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True)));D=D[~D.index.duplicated()].sort_index();D=D[D.index.dayofweek<5]
    m1=X.res(D[['bo','bh','bl','bc']].set_axis(list('ohlc'),axis=1),1);te=(m1.index+pd.Timedelta(minutes=1)).values;Z={}
    for m in(1,3,5,15,30,60):
        b=X.res(m1,m) if m>1 else m1;en=(b.index+pd.Timedelta(minutes=m)).values;H,L,C=b.h.values,b.l.values,b.c.values
        for g in(1,-1):
            hh,ll,cc=(H,L,C) if g>0 else (-L,-H,-C);k=np.flatnonzero(hh[2:]<ll[:-2])+2;Z[m,g]=(en,en[k],k,hh[k],ll[k-2],cc,hh)
    for x in q[q.s==s].itertuples():
        g=x.sd;j=np.searchsorted(D.index.values,np.datetime64(x.now));j2=min(j+5760,len(D));e=x.ent;R=x.Rr;h,l=((D.bh,D.bl) if g>0 else (-D.al,-D.ah));u=(h.values[j:j2]-g*e)/R;v=(l.values[j:j2]-g*e)/R;st=np.flatnonzero(v<=-1);rec=dict(ix=x.Index)
        if len(st):   # що було після стопа за добу
            a,b=u[st[0]:],v[st[0]:];y=np.flatnonzero(b<=-3);y=y[0] if len(y) else 10**9
            for T in(1,3): w=np.flatnonzero(a>=T);rec[f'aft{T}']=float(len(w)>0 and w[0]<y)
            rec['over']=-b[:min(np.flatnonzero(a>=1)[0],len(b))+1].min() if (a>=1).any() else np.nan;rec['tst2']=st[0]/4
        t=np.datetime64(x.now);tb=t-np.timedelta64(int(max(30*x.f,60)),'m')
        for m in(1,3,5,15,30,60):
            en,ek,k,lo,hi,cc,hh=Z[m,g];b=np.searchsorted(ek,t,side='right');nb=np.searchsorted(en,t,side='right');n=th=fr=bg=0;near=99
            for i in range(b-1,max(b-300,-1),-1):
                if hi[i]<=g*e or lo[i]>g*e+3*R: continue
                if (cc[k[i]+1:nb]>hi[i]).any(): continue
                d=max((lo[i]-g*e)/R,0);near=min(near,d)
                if d<=1: n+=1;sz=(hi[i]-max(lo[i],g*e))/R;th+=min(sz,1-d if d<1 else 0);bg+=sz>=.25;fr+=not (hh[k[i]+1:np.searchsorted(en,tb,side='right')]>=lo[i]).any()
            rec.update({f'c{m}':n,f'th{m}':th,f'bg{m}':bg,f'fr{m}':fr,f'ne{m}':near})
        A.append(rec)
q=q.join(pd.DataFrame(A).set_index('ix'));q.to_pickle('road.pkl');p=q.peak;N=len(q)
print('ПОЛИЧКИ (реальний спред)',N)
for a,b in((0,.2),(.2,.5),(.5,1),(1,2),(2,3),(3,5),(5,10),(10,999)): m=(p>=a)&(p<b);print(f'{a}–{b}R: {m.sum()} {m.mean():.0%} | до стопа/цілі хв {q.tst2[m].median() if a<1 else q.t1[m].median():.0f}')
L=q[p<1];print('стопи',len(L),'за добу після стопа ціна все ж дала +1R від входу (не пішовши на −3R):',L.aft1.mean().round(2),(L.aft1==1).sum(),'+3R',(L.aft3==1).sum(),'| на скільки проколола: медіана',L.over[L.aft1==1].median().round(2),'квартилі',L.over[L.aft1==1].quantile([.25,.5,.75]).round(2).tolist())
print('сума R при цілі 1/2/3/5:',{c:round(q[c].sum()) for c in('T1','T2','T3','T5')},'сума піків',p.sum().round())
