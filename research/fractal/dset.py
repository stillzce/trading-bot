exec(open('ds.py').read().split("def score(")[0].replace("z.sum()>=40","z.sum()>=22"))
win=(q.peak>=1).values;net=q.n1R.values;third=np.digitize(di,[len(days)/3,2*len(days)/3]);mk=pd.factorize(q.s)[0];Zf=Z.astype(np.float32)
bad={'спред ≤0.1R'}
def cand(w,net,mask,minw=.6):
    ok=np.ones(len(Z),bool);W=w*mask
    for t in range(3):
        m=(third==t)&mask
        if m.sum()<20: continue
        n=Zf@m.astype(np.float32);k=Zf@(w&m).astype(np.float32);ok&=(n>=4)&(k/np.maximum(n,1)>=minw-.04)
    n=Zf@mask.astype(np.float32);k=Zf@(w&mask).astype(np.float32);ok&=(k/np.maximum(n,1)>=minw+.06)&(n>=18);return ok,n,k
def greedy(w,net,mask,maxr=6,lam=1.9,minw=.6):
    ok,n,k=cand(w,net,mask,minw);idx=np.flatnonzero(ok);cov=np.zeros(len(w),bool);R=[]
    for _ in range(maxr):
        free=(~cov&mask).astype(np.float32);nn=Zf[idx]@free;kk=Zf[idx]@(free*w);g=kk-lam*(nn-kk)-.15*np.array([len(K[i]) for i in idx])
        if not len(g) or g.max()<4: break
        b=idx[g.argmax()];R.append(b);cov|=Z[b]
    return R,cov
if __name__=='__main__':
    for lam,minw in((1.3,.58),(1.9,.6),(2.6,.64)):
        R,cov=greedy(win,net,np.ones(len(q),bool),7,lam,minw);a=q[cov];print(f"\n=== λ{lam}: взято {cov.sum()} із {len(q)}, дійшли 1R {win[cov].sum()} ({win[cov].mean():.0%}) з {win.sum()}; решта {win[~cov].mean():.0%} | чисто 1R {a.n1R.mean():+.2f} 3R {a.n3R.mean():+.2f} 5R {a.n5R.mean():+.2f} | днів {a.day.nunique()}/{len(days)}, на день {len(a)/len(days):.1f}")
        for b in R: z=Z[b];print(f"  {' + '.join(N[j] for j in K[b])}: n{z.sum()} {win[z].mean():.0%} | третини {[f'{win[z&(third==t)].mean():.0%}' for t in range(3)]} | ринків {q.s[z].nunique()} | 1R {q.n1R[z].mean():+.2f} 3R {q.n3R[z].mean():+.2f} 5R {q.n5R[z].mean():+.2f}")
        rng=np.random.default_rng(0);P=[]
        for _ in range(12): r2,c2=greedy(rng.permutation(win),net,np.ones(len(q),bool),7,lam,minw) if 0 else (lambda w:(lambda x:(x[1].sum(),w[x[1]].mean() if x[1].any() else np.nan))(greedy(w,net,np.ones(len(q),bool),7,lam,minw)))(rng.permutation(win));P.append((r2,c2))
        print('   на перемішаних: взято, %',np.round(np.nanmean(P,0),2));o=[]
        for s in range(12):
            m=np.isin(dy,np.random.default_rng(s).permutation(days)[:12]);r,c=greedy(win,net,m,7,lam,minw)
            if (c&~m).sum()>5:o.append((win[c&m].mean(),win[c&~m].mean(),(c&~m).sum(),win[~m].mean(),net[c&~m].mean()))
        print('   інші дні грудня: на своїх, на інших, n, усі, чисто 1R',np.round(np.mean(o,0),3))
    print({f:(round(q[f].astype(float).replace([np.inf],99).quantile(.34),2),round(q[f].astype(float).replace([np.inf],99).quantile(.66),2)) for f in 'wt5 wt15 wt30 wt60 wt120 wt240 d3 d5 d15 d30 Rv er60 mv60 mv240 er1440 mv1440 conf pos d_open d_prev d_used late'.split()})
