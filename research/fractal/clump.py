import pandas as pd,numpy as np
rng=np.random.default_rng(0)
def chi(y,g,n=400):
    c=pd.factorize(g)[0];N=np.bincount(c);ok=N[c]>=2;y,c=y[ok],pd.factorize(c[ok])[0];N=np.bincount(c);f=lambda z:(((np.bincount(c,z)-N*z.mean())**2)/(N*z.mean()*(1-z.mean()))).sum()/len(N)
    v=f(y);p=np.array([f(rng.permutation(y)) for _ in range(n)]);return f"{v:.2f} (випадок {p.mean():.2f}±{p.std():.2f}, шанс випадково {(p>=v).mean():.1%})"
def seq(q,y,by,mins,close):
    r=[]
    for _,g in q.assign(y=y).groupby(by):
        t=g.now.values;e=g[close].values;yy=g.y.values
        for i in range(1,len(g)):
            k=np.flatnonzero(e[:i]<t[i]);k=k[t[i]-t[k]<np.timedelta64(mins,'m')]
            if len(k): r.append((yy[k[-1]],yy[i]))
    r=np.array(r);return f"після профітної {r[r[:,0]==1,1].mean():.1%} (n{(r[:,0]==1).sum()}), після збиткової {r[r[:,0]==0,1].mean():.1%} (n{(r[:,0]==0).sum()})"
q=pd.read_pickle('d720.pkl').sort_values('now').reset_index(drop=True);y=(q.pk>=1).values*1.;q['end']=q.now+pd.to_timedelta(q.t1.fillna(q.tst).fillna(0),unit='m')
g={'день':q.day,'день+бік':q.day+q.sd.astype(str),'ринок':q.s,'ринок+день':q.s+q.day,'ринок+день+бік':q.s+q.day+q.sd.astype(str),'година доби':q.hour.astype(str),'долар: бік+день':q.usd.astype(str)+q.day,'блок 2 год, усі ринки, бік':q.now.dt.floor('2h').astype(str)+q.sd.astype(str)}
print('ГРУДЕНЬ, 1.0 = купок нема');[print(f'{k:28s}',chi(y,v.values)) for k,v in g.items()]
for m in(240,1440): print('серії, той самий ринок і бік, до',m//60,'год:',seq(q,y,['s','sd'],m,'end'),'| будь-який бік:',seq(q,y,['s'],m,'end'))
f=pd.read_pickle('fam.pkl').sort_values('now').reset_index(drop=True)
for t,x in(('2026 січ–лис',f[(f.k!='sec')&(f.k!='old')]),('2008–2026',f[f.k=='old'])):
    x=x.reset_index(drop=True);y=(x.pk>=1).values*1.;d=x.now.dt.date.astype(str);sd=x.sd.astype(str);print('\n'+t);[print(f'{k:28s}',chi(y,v.values,60)) for k,v in {'день':d,'день+бік':d+sd,'ринок+день':x.s+d,'ринок+день+бік':x.s+d+sd,'ринок+тиждень+бік':x.s+x.now.dt.to_period('W').astype(str)+sd}.items()]
