import pandas as pd,numpy as np
o=pd.read_pickle('stopw.pkl');o['m']=o.now.dt.month
def L(a,c): y=a[c];return f"{y.mean():+.3f} PF{y[y>0].sum()/max(-y[y<0].sum(),1e-9):.2f} WR{(y>0).mean():.0%} t{y.sum()/np.sqrt((y.groupby(a.d).sum()**2).sum()):+.1f}"
for k in(1,1.5,2,3):
    for cap in(.1,.2):
        for kn in(0,1):
            print(f"стоп×{k} витрати≤{cap} {'без ножа' if kn else 'усі'}",*(f"|| {p} n{len(a)} "+' | '.join(f'{c} '+L(a,c) for c in('T1','T2','T3')) for p in('груд','осінь') for a in[o[(o.p==p)&(o.k==k)&(o.c<=cap)&(~o.kn.astype(bool) if kn else True)]]))
a=o[(o.k==1.5)&(o.c<=.1)&~o.kn.astype(bool)];print('місяці T1/T2',{m:(len(g),round(g.T1.mean(),3),round(g.T2.mean(),3)) for m,g in a.groupby('m')});print('ринки груд',{m:(len(g),round(g.T2.mean(),2)) for m,g in a[a.p=='груд'].groupby('s')})
x=a[a.p=='груд'].sort_values('now');print('груд $1000 1%:',{c:round(1000*np.prod(1+.01*x[c])) for c in('T1','T2','T3')})
