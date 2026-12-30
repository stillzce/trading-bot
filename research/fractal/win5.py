exec(open('wintypes.py').read().split("for k in(8,20):")[0].replace("print('ТИПИ","0 and print('"))
c=KMeans(8,n_init=4,random_state=0).fit_predict(Z);m=c==5;print((Z[m].mean()-.5).sort_values().round(2).to_dict())
A['g3']=np.where(A.pk>=3,3,np.where(A.open.astype(bool),0,-1.))-A.spread;A['g1']=np.where(A.pk>=1,1,-1.)-A.spread;A['g5']=np.where(A.pk>=5,5,np.where(A.open.astype(bool),0,-1.))-A.spread
wk=A.now.dt.to_period('W').astype(str)
for n,x in(('грудень',dec),('січ–лис',e)):
    for nn,k in(('тип',x&m),('решта',x&~m)):
        a=A[k&(A.spread<=.1)];print(n,nn,'усі до1R',Y[k].mean().round(3),k.sum(),'спред≤.1',len(a),a[['g1','g3','g5']].mean().round(3).to_dict())
a=A[e];d=Y[e]-Y[e].mean();mm=m[e];w=wk[e];z=pd.Series(np.where(mm,(Y[e]-Y[e][mm].mean())/mm.sum(),-(Y[e]-Y[e][~mm].mean())/(~mm).sum())).groupby(w.values).sum();print('t січ–лис',(Y[e][mm].mean()-Y[e][~mm].mean())/np.sqrt((z**2).sum()));print(A[m&dec].groupby('s').size().to_dict(),A[m].f.describe().round(1).to_dict())
