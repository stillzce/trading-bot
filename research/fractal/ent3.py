from ent2 import *
def ev(f,mask=None):
    Y=np.full(len(TR),np.nan);J={}
    for i,x in enumerate(TR):
        if kn[i]: continue
        r=f(i,x)
        if r is None: continue
        j,e=r
        if j>0: e+=sp[i]
        if e+1<=.15 or (sp[i]+cm[i])/(e+1)>.2: continue
        Y[i]=man(x,j,e,cm[i])[0];J[i]=x[7][j]
    return Y,J
B,_=ev(lambda i,x:(0,0.));print('одразу (правильно)',(~np.isnan(B)).sum(),round(np.nanmean(B),3),round(pf(B[~np.isnan(B)]),2))
rg=np.random.default_rng(2);dd=pd.to_datetime(q.now).dt.normalize().values
for kd,m in(('f',15),('f',30),('f',45),('f',60),('w',30),('w',45),('w',60),('w',120)):
    g=s(kd,m,9,240);Y,J=ev(lambda i,x:g(x));a=~np.isnan(Y);y=Y[a];D=pd.Series(y).groupby(dd[a]).agg(['sum','size']);t=y.sum()/np.sqrt(((D['sum']-D['size']*y.mean())**2).sum());dl=np.array(list(J.values()));ids=list(J)
    C=[];C2=[]
    for _ in range(60):
        pr=dict(zip(ids,rg.permutation(dl)))
        def h(i,x,al=False):
            if i not in pr: return None
            n=np.searchsorted(x[7],pr[i]);return (n,x[3][n]) if n<min(x[5],len(x[3])-10) and x[3][n]<=.5 else None
        Z,_=ev(h);C.append(np.nanmean(Z))
        pa=rg.choice(dl,len(TR))
        def h2(i,x):
            n=np.searchsorted(x[7],pa[i]);return (n,x[3][n]) if n<min(x[5],len(x[3])-10) and x[3][n]<=.5 else None
        Z,_=ev(h2);C2.append(np.nanmean(Z))
    print(f"{kd} S{m}: {a.sum()} угод {y.mean():+.3f} t {t:.1f} | ті самі угоди одразу {np.nanmean(B[a]):+.3f} | випадк. момент у тих самих {np.mean(C):+.3f} p={np.mean(np.array(C)>=y.mean()):.2f} | у всіх {np.mean(C2):+.3f} p={np.mean(np.array(C2)>=y.mean()):.2f} | безтоп3 {np.sort(y)[:-3].mean():+.2f} | медіана чекання {np.median(dl)/60:.0f} хв | топ {np.round(np.sort(y)[-4:],1)}")
