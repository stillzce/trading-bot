import numpy as np,pandas as pd,glob,warnings;warnings.filterwarnings('ignore')
R=[]
for f in sorted(glob.glob('/home/claude/rf2/fpc/*.npz')):
    z=np.load(f,allow_pickle=True);d=pd.DataFrame(z['x'],columns=list(z['xc']));d['now']=pd.to_datetime(z['now'],unit='s');n=f.split('/')[-1][:-4].split('_');d['s'],d['yr']=n[0],int(n[1]);R.append(d)
r=pd.concat(R,ignore_index=True);F=[c for c in r.columns if c not in('i','f','now','sd','e','sl','R','pk','open','base','hour','s','yr')]
o=pd.read_pickle('fp.pkl');o=o[o.s.isin(['BTC','ETH','SOL'])].assign(yr=2026);assert [c for c in F if c in o]==F
r=pd.concat([r,o],ignore_index=True).sort_values('now').reset_index(drop=True);r['open']=r.open.astype(float)>0
r['cs']=1e-3*r.e/r.R;r['y1']=(r.pk>=1)*1.;r['wk']=r.now.dt.to_period('W').astype(str)
for T in(3,5): r[f'g{T}']=np.where(r.pk>=T,T,np.where(r.open,0,-1.))
r['g1']=np.where(r.pk>=1,1,np.where(r.open,0,-1.))
r.columns=[str(c) for c in r.columns];F=[str(f) for f in F]
rk=r.groupby(['s','yr'])[F].rank(pct=True);N=r.yr<=2025;print('сетапів',r.groupby(['s','yr']).size().unstack().to_string(),'\n2021–25: до 1R',r.y1[N].mean().round(4),'n',N.sum())
def T(m,g,c):
    a,b=r[c][m&g],r[c][~m&g];z=pd.concat([(a-a.mean())/len(a),-(b-b.mean())/len(b)]);z=z.groupby(r.wk[z.index]).sum();d=a.mean()-b.mean();return d,d/np.sqrt((z**2).sum())
print('\nЗАФІКСОВАНІ НА 2026, ПЕРЕВІРКА НА 2021–2025')
H=[('великі, загалом',1),('сплеск обсягу на дні',1),('поглинання: продали на дні / усі продажі',1),('обсяг на дні / вся зона',1),('дельта хвилини дна',1),('зусилля: обсяг відскоку на хвилину',-1),('великі, частка на дні',1),('великі у відскоку',-1)]
def line(n,m):
    d,t=T(m,N,'y1');v=r[m&N&(r.cs<=.15)];return f"{n:48s} n{(m&N).sum():5d} до1R {r.y1[m&N].mean():.1%} різн {d*100:+.1f} t{t:+.1f} | роки "+' '.join(f"{T(m,r.yr==y,'y1')[0]*100:+.1f}" for y in range(2021,2027))+' | '+' '.join(f"{s}{T(m,N&(r.s==s),'y1')[0]*100:+.1f}" for s in('BTC','ETH','SOL'))+f" | 5R {T(m,N,'g5')[0]:+.2f} t{T(m,N,'g5')[1]:+.1f} | комісія≤0.15R n{len(v)} чисто 1R {(v.g1-v.cs).mean():+.2f} 3R {(v.g3-v.cs).mean():+.2f} 5R {(v.g5-v.cs).mean():+.2f}"
for f,s in H: print(line(f+(' ↑' if s>0 else ' ↓'),rk[f]>=.7 if s>0 else rk[f]<=.3))
sc=sum(rk[f].where(rk[f].notna(),.5) if s>0 else (-rk[f].where(rk[f].notna(),.5)) for f,s in H[:5]);sr=sc.groupby([r.s,r.yr]).rank(pct=True)
for q in(.7,.9): print(line(f'разом перші п’ять, топ {1-q:.0%}',sr>=q))
r.to_pickle('cr5.pkl');rk.to_pickle('cr5rk.pkl')
print('\nУСІ ОЗНАКИ, 2021–2025, за силою');L=[]
for f in F:
    for n,m in((' ↓',rk[f]<=.3),(' ↑',rk[f]>=.7)): L.append((abs(T(m,N,'y1')[1]),line(f+n,m)))
for _,x in sorted(L,reverse=True)[:14]: print(x)
from sklearn.ensemble import HistGradientBoostingClassifier as HG
from sklearn.metrics import roc_auc_score as AU
x=rk.assign(f=np.log(r.f),b=np.log(r.base),v=r.R/r.e);print('\nмодель: вчиться на минулому, перевіряється на наступному році')
for c,k in(('1R',1),('3R',3),('5R',5)):
    P=[]
    for y in range(2023,2027):
        a,b=r.yr<y,r.yr==y;p=HG(max_iter=150,learning_rate=.03,max_leaf_nodes=8,min_samples_leaf=100,l2_regularization=10).fit(x[a],(r.pk>=k)[a]).predict_proba(x[b])[:,1];P.append(pd.DataFrame({'p':p,'top':p>=np.quantile(p,.8)},index=r.index[b]))
    P=pd.concat(P);z=r.loc[P.index];t=P.top;print(c,'AUC по роках',' '.join(f"{AU((z.pk>=k)[z.yr==y],P.p[z.yr==y]):.3f}" for y in range(2023,2027)),f'| топ20% {(z.pk>=k)[t].mean():.1%} проти {(z.pk>=k).mean():.1%}; комісія≤0.15R:',*[f"{n} {(w.g5-w.cs).mean():+.2f} (n{len(w)})" for n,w in(('топ',z[t&(z.cs<=.15)]),('усі',z[z.cs<=.15]))])
for l in(.05,.1,.15,.3,9): v=r[N&(r.cs<=l)];print('усі, комісія ≤',l,'n',len(v),*(f"{T_}R {(v[f'g{T_}']-v.cs).mean():+.3f}" for T_ in(1,3,5)))
