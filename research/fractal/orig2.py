import numpy as np,pandas as pd,itertools
q=pd.read_pickle('orig.pkl');F=list(q.columns[9:]);q[F]=q[F].astype(bool);q['w']=q.s+q.now.dt.strftime('%y%m%d')
P=[('до19',q.now<'2019'),('19-22',(q.now>='2019')&(q.now<'2023')),('23-26',q.now>='2023')]
for n,m in P: z=q[m];print(n,len(z),'0.3R %.1f%% | 1R %.1f%% | 3R %.1f%% | брутто 0.3R %+.3f 1R %+.3f 3R %+.3f 5R %+.3f | спред %.2fR'%((z.g03>0).mean()*100,(z.g1>=1).mean()*100,(z.g3>=3).mean()*100,z.g03.mean(),z.g1.mean(),z.g3.mean(),z.g5.mean(),z.cs.median()))
D=[]
wc,_=pd.factorize(q.w)
def st(k,m,col='g3'):
    x=(q[col].values-B[col][m]);i=k&P[m][1].values;v=x[i]
    if len(v)<150: return np.nan,np.nan,len(v),np.nan
    c=np.bincount(wc[i],v);return q[col].values[i].mean(),c.sum()/np.sqrt((c**2).sum()),len(v),(q.g1.values[i]>=1).mean()
B={c:[q[m][c].mean() for _,m in P] for c in('g1','g3','g5')}
V={f:q[f].values for f in F}
print('\nПООДИНЦІ (брутто 3R, t відносно всіх подій)');R=[(f,*[y for m in range(3) for y in st(V[f],m)]) for f in F]
C=['f']+[f'{a}{n}' for n in('1','2','3') for a in('g','t','n','h')];r=pd.DataFrame(R,columns=C).sort_values('t1',ascending=False);print(r.round(3).to_string(index=False))
R=[]
for a,b in itertools.combinations(F,2):
    k=V[a]&V[b];x=st(k,0)
    if x[2]>=400: R.append((a+' + '+b,*x))
r=pd.DataFrame(R,columns=['f','g1','t1','n1','h1']).sort_values('t1',ascending=False);print('\nпар перевірено',len(r));best=r.head(25);W=[]
for x in best.f:
    a,b=x.split(' + ');k=V[a]&V[b];W.append((x,*[y for m in range(3) for y in st(k,m)]))
print(pd.DataFrame(W,columns=C).round(3).to_string(index=False))
# трійки з одиночних
R=[]
for t in itertools.combinations(F,3):
    k=V[t[0]]&V[t[1]]&V[t[2]]
    if (k&P[0][1].values).sum()>=400: x=st(k,0);R.append((' + '.join(t),*x))
r=pd.DataFrame(R,columns=['f','g1','t1','n1','h1']).sort_values('t1',ascending=False);print('\nтрійок',len(r));W=[]
for x in r.head(20).f:
    k=np.logical_and.reduce([V[a] for a in x.split(' + ')]);W.append((x,*[y for m in range(3) for y in st(k,m)]))
w=pd.DataFrame(W,columns=C);print(w.round(3).to_string(index=False));print('середнє топ-20 трійок: до19 %+.3f | 19-22 %+.3f (усі %+.3f) | 23-26 %+.3f (усі %+.3f)'%(w.g1.mean(),w.g2.mean(),B['g3'][1],w.g3.mean(),B['g3'][2]))
# твій тригер проти будь-якого розвороту
for nm,k in(('WT у зоні + закріп FVG',V['WT M15 у зоні']&V['закріп за FVG M15']),('WT у зоні без FVG',V['WT M15 у зоні']&~V['закріп за FVG M15']),('FVG без WT',~V['WT M15 у зоні']&V['закріп за FVG M15']),('нічого з цього',~V['WT M15 у зоні']&~V['закріп за FVG M15'])): print(nm,[tuple(np.round(st(k,m),3)) for m in range(3)])
for T,c in((.3,'g03'),(1,'g1'),(3,'g3'),(5,'g5')): print('ціль',T,'R: винрейт %.0f%%, у середньому брутто %+.3f, після спреду %+.3f'%((q[c]>=T).mean()*100,q[c].mean(),(q[c]-q.cs).mean()))
