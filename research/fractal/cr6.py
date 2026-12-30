import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
r=pd.read_pickle('cr5.pkl');rk=pd.read_pickle('cr5rk.pkl');a=rk['великі, загалом'];b=(a+rk['дельта падіння']+1-rk['продавці на дні, частка']).groupby([r.s,r.yr]).rank(pct=True)
r['g10']=np.where(r.pk>=10,10,np.where(r.open,0,-1.));r['b']=(r.R/r.e*100)
for n,x in(('A великі угоди',a),('B великі+дельта+продавці',b)):
    print('\n'+n,'| 10 груп від «проти нас» до «за нас»: 5R без комісії');print(' '.join(f"{r.g5[(x>i/10)&(x<=(i+1)/10)].mean():+.2f}" for i in range(10)))
    for q in(.7,.8,.9):
        m=x>=q;print(f'топ {1-q:.0%} по роках 5R без комісії, різниця:',' '.join(f"{y}:{r.g5[m&(r.yr==y)].mean()-r.g5[~m&(r.yr==y)].mean():+.2f}" for y in range(2021,2027)))
        for l in(.05,.1,.15,.25):
            v=r[m&(r.cs<=l)];w=r[~m&(r.cs<=l)];print(f'  комісія ≤{l}R (стоп ≥{.1/l:.1f}%) n{len(v)}',' '.join(f"{T}R {(v[f'g{T}']-v.cs).mean():+.3f} (решта {(w[f'g{T}']-w.cs).mean():+.3f})" for T in(1,3,5,10)),'| 5R роки',' '.join(f"{(z.g5-z.cs).mean():+.2f}" for _,z in v.groupby('yr')))
    m=x>=.7;print('  лонг/шорт',*(f"{'L' if s>0 else 'S'} {r.g5[m&(r.sd==s)].mean():+.2f}/{r.g5[~m&(r.sd==s)].mean():+.2f}" for s in(1,-1)),'| вхід M1–3, M5+',*(f"{r.g5[m&g].mean():+.2f}/{r.g5[~m&g].mean():+.2f}" for g in(r.f<=3,r.f>=5)),'| за розміром стопа, 4 групи',*(f"{r.g5[m&(k==i)].mean()-r.g5[~m&(k==i)].mean():+.2f}" for k in[pd.qcut(r.b,4,labels=False)] for i in range(4)))
