exec(open('dset.py').read().split("if __name__")[0])
import sys
L=np.where(q.n1R.values<0,np.minimum(q.n1R.values,0),-1.);L=np.where((q.peak.values<1)&(q.n1R.values>-.99),q.n1R.values,-1.)
def R_(T): return np.where(q.peak.values>=T,T,np.where(q.peak.values>=1,-1,L))
print('ГРУДЕНЬ, 719, реальний спред; у дужках чесний випадок')
for T in(.2,.3,.5,.7,1,1.5,2):
    r=R_(T);s='';
    for cap in(9,.2,.1): m=(q.spr<=cap).values;x=r[m];s+=f" | спред≤{cap}: n{m.sum()} WR {(q.peak.values[m]>=T).mean():.1%} PF {x[x>0].sum()/-x[x<0].sum():.2f} {x.mean():+.3f}R"
    print(f'ціль {T}R ({1/(1+T):.0%})',s)
n=pd.read_pickle('nine.pkl').reset_index(drop=True);A=n[n.now<'2026-12-01'].reset_index(drop=True)
print('ВЕРЕСЕНЬ–ЛИСТОПАД, 9 ринків')
for T in(.3,.5,.7,1):
    s=''
    for cap in(9,.2,.1): x=A[A.c<=cap];y=np.where(x.pk>=T,T,-1)-x.c;s+=f" | ≤{cap}: n{len(x)} WR {(x.pk>=T).mean():.1%} PF {y[y>0].sum()/-y[y<0].sum():.2f} {y.mean():+.3f}R"
    print(f'ціль {T}R',s)
# пошук набору під 0.5R
def grd(w,mask,minw,maxr=8,lam=3.2,nmin=18):
    ok=np.ones(len(Z),bool);W=w*mask
    for t in range(3):
        m=(third==t)&mask
        if m.sum()<20: continue
        nn=Zf@m.astype(np.float32);k=Zf@(w&m).astype(np.float32);ok&=(nn>=4)&(k/np.maximum(nn,1)>=minw-.05)
    nn=Zf@mask.astype(np.float32);k=Zf@(w&mask).astype(np.float32);ok&=(k/np.maximum(nn,1)>=minw)&(nn>=nmin);idx=np.flatnonzero(ok);cov=np.zeros(len(w),bool);R=[]
    for _ in range(maxr):
        fr=(~cov&mask).astype(np.float32);a=Zf[idx]@fr;b=Zf[idx]@(fr*w);g=b-lam*(a-b)-.15*np.array([len(K[i]) for i in idx])
        if not len(g) or g.max()<4: break
        i=idx[g.argmax()];R.append(i);cov|=Z[i]
    return R,cov
w5=(q.peak>=.5).values;r5=R_(.5)
for mw,lam in((.78,3.2),(.84,4.5),(.9,8)):
    R,c=grd(w5,np.ones(len(q),bool),mw,lam=lam);x=r5[c];print(f"\nнабір під 0.5R (поріг {mw}): взято {c.sum()}, WR {w5[c].mean():.0%}, PF {x[x>0].sum()/-x[x<0].sum():.2f}, {x.mean():+.2f}R; решта WR {w5[~c].mean():.0%}; усіх профітних {w5.sum()}")
    for i in R: print('  ',' + '.join(N[j] for j in K[i]),f"n{Z[i].sum()} {w5[Z[i]].mean():.0%}")
    o=[];P=[]
    for s in range(20):
        m=np.isin(dy,np.random.default_rng(s).permutation(days)[:12]);R,c=grd(w5,m,mw,lam=lam)
        if (c&~m).sum()>5:o.append((w5[c&m].mean(),w5[c&~m].mean(),(c&~m).sum(),w5[~m].mean(),r5[c&~m].mean()))
        if s<8: p=np.random.default_rng(100+s).permutation(w5);_,c=grd(p,np.ones(len(q),bool),mw,lam=lam);P.append((c.sum(),p[c].mean() if c.any() else np.nan))
    print('   інші дні: свої, інші, n, усі, R:',np.round(np.mean(o,0),3) if o else '-','| пустушка',np.round(np.nanmean(P,0),2))
