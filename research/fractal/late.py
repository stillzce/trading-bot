# «друга ціна»: угода жива через k хв і стоїть у мінусі → вхід на відкритті наступної свічки з тим самим стопом; R рахуємо від НОВОГО ризику, спред і гепи враховані
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
o=pd.read_pickle('after.pkl');Y=o.now.dt.year;P=[Y<=2015,Y.between(2016,2019),Y.between(2020,2022),Y>=2023];o['wk']=o.now.dt.to_period('W').astype(str)
o['nr']=o.x+1;o['ncs']=o.cs/o.nr
def L(n,m,k):
    a=o[m&(o.k==k)]
    for lab,t in(('усі',9),('новий спред≤0.1',.1),('≤0.05',.05)):
        b=a[a.ncs<=t]
        if len(b)<200: continue
        r='';
        for T in(1,3,5):
            g=(b[f'o{T}']-b.x)/b.nr;z=(g-b.ncs);w=z.groupby(b.wk).sum();r+=f" | ціль {T}R: без спр {g.mean():+.3f}, чисто {z.mean():+.3f} "+' '.join(f"{z[p[b.index]].mean():+.2f}" for p in P)+f" t{z.sum()/np.sqrt((w**2).sum()):+.1f}"
        print(f"{n} {k*5}хв {lab} n{len(b)}{r}")
for k in(3,6,12,24): 
    L('мертва ≤-0.5R',o.x<=-.5,k);L('ніколи не в плюсі',o.mfe<.1,k)
