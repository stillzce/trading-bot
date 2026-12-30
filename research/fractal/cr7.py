import numpy as np,pandas as pd,glob,warnings;warnings.filterwarnings('ignore')
R=[];NEW=['XRP','BNB','DOGE','ADA','LINK','LTC']
for f in sorted(glob.glob('/home/claude/rf2/fpc/*.npz')):
    z=np.load(f,allow_pickle=True);d=pd.DataFrame(z['x'],columns=[str(c) for c in z['xc']]);d['now']=pd.to_datetime(z['now'],unit='s');n=f.split('/')[-1][:-4].split('_');d['s'],d['yr']=n[0],int(n[1]);R.append(d)
o=pd.read_pickle('fp.pkl');R.append(o[o.s.isin(['BTC','ETH','SOL'])].assign(yr=2026));r=pd.concat(R,ignore_index=True).sort_values('now').reset_index(drop=True)
r['open']=r.open.astype(float)>0;r['cs']=1e-3*r.e/r.R;r['wk']=r.now.dt.to_period('W').astype(str)
for T in(1,3,5,10): r[f'g{T}']=np.where(r.pk>=T,T,np.where(r.open,0,-1.));r[f'n{T}']=r[f'g{T}']-r.cs
A,D,S='великі, загалом','дельта падіння','продавці на дні, частка'
yr=r.groupby(['s','yr'])[[A,D,S]].rank(pct=True);past=r.groupby('s')[[A,D,S]].transform(lambda x:x.rolling(300,min_periods=100).rank(pct=True))   # ранг лише за минулими сетапами
def ev(nm,x,g):
    q=x.notna()&g
    def tt(m,c):
        a,b=r[c][m&q],r[c][~m&q];z=pd.concat([(a-a.mean())/len(a),-(b-b.mean())/len(b)]);z=z.groupby(r.wk[z.index]).sum();d=a.mean()-b.mean();return d,d/np.sqrt((z**2).sum())
    for l,th in(('A',.7),):
        m=x>=th;d,t=tt(m,'g5');d1,t1=tt(m,'pk1');print(f"{nm}: n{(m&q).sum()} | до1R {r.pk1[m&q].mean():.1%} проти {r.pk1[~m&q].mean():.1%} t{t1:+.1f} | 5R без ком. різниця {d:+.3f} t{t:+.1f}; роки",' '.join(f"{r.g5[m&q&(r.yr==y)].mean()-r.g5[~m&q&(r.yr==y)].mean():+.2f}" for y in range(2021,2027)))
        for c in(.05,.1,.15):
            v=r[m&q&(r.cs<=c)];w=r[~m&q&(r.cs<=c)];wk=v.n5.groupby(v.wk).sum();print(f"     комісія ≤{c}R n{len(v)} чисто",' '.join(f"{T}R {v[f'n{T}'].mean():+.3f} ({w[f'n{T}'].mean():+.3f})" for T in(1,3,5,10)),f"| 5R t{v.n5.sum()/np.sqrt((wk**2).sum()):+.1f} роки",' '.join(f"{y%100}:{k.n5.mean():+.2f}" for y,k in v.groupby('yr')))
if __name__=='__main__':
    r['pk1']=(r.pk>=1)*1.;n=r.s.isin(NEW);print(r.groupby(['s','yr']).size().unstack().to_string())
    for t,g in(('НОВІ 6 монет',n),('старі 3',~n)):
        print('\n'+t);ev('A великі (ранг за рік)',yr[A],g);ev('A великі (ранг за минулим)',past[A],g);b=(past[A]+past[D]+1-past[S]);ev('B разом (за минулим)',b.groupby(r.s).transform(lambda x:x.rolling(300,min_periods=100).rank(pct=True)),g)
    x=past[A]>=.7;print('\nпо монетах, 5R різниця без ком.:',{s:round(r.g5[x&(r.s==s)].mean()-r.g5[~x&(r.s==s)].mean(),3) for s in r.s.unique()})
    d=past[A];print('новi, 10 груп:',' '.join(f"{r.g5[n&(d>i/10)&(d<=(i+1)/10)].mean():+.2f}" for i in range(10)))
