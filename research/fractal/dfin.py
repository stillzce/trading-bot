exec(open('ds.py').read().split("def score(")[0].replace("z.sum()>=40","z.sum()>=22").replace(",late='запізнення'",'').replace("Rv='розмір стопа',",'').replace("'база = вхід':q.base==q.f,",''))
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

R,cov=greedy(win,net,np.ones(len(q),bool),7,1.3,.58);a=q[cov];H=(q.day<'2026-12-15').values
print(f"взято {cov.sum()} із {len(q)}, 1R {win[cov].sum()} = {win[cov].mean():.0%} (усіх профітних {win.sum()}); решта {win[~cov].sum()} із {(~cov).sum()} = {win[~cov].mean():.0%} | чисто 1R {a.n1R.mean():+.2f} 3R {a.n3R.mean():+.2f} 5R {a.n5R.mean():+.2f}; решта {q.n1R[~cov].mean():+.2f} {q.n3R[~cov].mean():+.2f} {q.n5R[~cov].mean():+.2f} | половини {win[cov&H].mean():.0%} {win[cov&~H].mean():.0%} | ≥3R {(a.peak>=3).sum()} з {(q.peak>=3).sum()}, ≥5R {(a.peak>=5).sum()} з {(q.peak>=5).sum()}, ≥10R {(a.peak>=10).sum()} з {(q.peak>=10).sum()}")
h=pd.read_pickle('his.pkl');h=h[(h.k!='sec')&(h.now<'2026-12-01')].copy();h['spr']=np.where(h.s.isin(['BTC','ETH','SOL']),6e-4,1e-4)*h.e/h.R;h['near']=0;h['pd_sw']=np.nan;h['breadth']=np.nan;[h.__setitem__(c,np.nan) for c in('d_open','d_prev','d_used')]
q0=q.replace([np.inf],99);TH={}
import re
src=open('ds.py').read();FE=eval('dict('+src.split("in dict(")[1].split(").items()")[0]+')');inv={v:k for k,v in FE.items()}
def ap(name,x):
    if name[-1] in'↓↑': f=inv[name[:-2]];v=x[f].astype(float).replace([np.inf],99);t=q0[f].astype(float).quantile(.34 if name[-1]=='↓' else .66);TH[name]=(f,round(t,3));return (v<=t) if name[-1]=='↓' else (v>t)
    return {'лонг':x.sd>0,'шорт':x.sd<0,'перша спроба':x.fail==0,'є невдала спроба':x.fail>=1,'спред ≤0.1R':x.spr<=.1,'0 FVG M15':x.n15==0,'0 FVG M5':x.n5==0,'ніч':x.hour<9,'09–15':x.hour.between(9,14),'15–18':x.hour.between(15,17),'18+':x.hour>=18,'вхід M1':x.f==1,'вхід M2–M5':x.f.between(2,5),'вхід M6+':x.f>5,'база старша':x.base>x.f}.get(name)
U_=np.zeros(len(h),bool);used=np.zeros(len(q),bool)
for b in R:
    z=Z[b];nm=[N[j] for j in K[b]];m=np.ones(len(h),bool);okk=True
    for n_ in nm:
        v=ap(n_,h)
        if v is None: okk=False;break
        m&=v.values
    x=f"{' + '.join(nm)}: n{z.sum()} {win[z].mean():.0%}, нових {(z&~used).sum()} | 1R {q.n1R[z].mean():+.2f} 3R {q.n3R[z].mean():+.2f} 5R {q.n5R[z].mean():+.2f} | половини {win[z&H].mean():.0%} {win[z&~H].mean():.0%}";used|=z
    if okk: U_|=m;x+=f" || січ–лис n{m.sum()} {(h.pk[m]>=1).mean():.1%}"
    print(x)
print('січ–лис, разом (крім правил без даних)',U_.sum(),(h.pk[U_]>=1).mean(),'усі',(h.pk>=1).mean());print(TH)
o=[]
for s_ in range(20):
    m=np.isin(dy,np.random.default_rng(s_).permutation(days)[:12]);r,c=greedy(win,net,m,7,1.3,.58);o.append((win[c&m].mean(),win[c&~m].mean(),win[~m].mean(),net[c&~m].mean(),net[~m].mean()))
print('інші дні:',np.round(np.mean(o,0),3));print(a.groupby('s').apply(lambda g:f"{(g.peak>=1).sum()}/{len(g)}").to_dict())
q.assign(взяти=cov)[['now','s','f','base','sd','e','sl','peak','n1R','n3R','n5R','взяти']].to_csv('dec_set.csv',index=False)
