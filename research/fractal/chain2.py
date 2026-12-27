import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
q=pd.read_pickle('chain.pkl').sort_values(['now','f']).reset_index(drop=True);q['c']=np.where(q.pk>=1,.95*q.pk,-1)-q.cs;q['c10']=np.minimum(q.c,10)
for k in(1,3,5,10): q[f'n{k}']=q[f'r{k}']-q.cs
q['d']=q.now.dt.strftime('%y%m%d');q['y']=(q.pk>=1)*1.
PF=lambda r:r[r>0].sum()/max(-r[r<0].sum(),1e-9)
PR=(('08-18',lambda z:z.now<'2019'),('19-22',lambda z:(z.now>='2019')&(z.now<'2023')),('23-26',lambda z:z.now>='2023'))
def tt(v,w): c=v.groupby(w).sum();return c.sum()/np.sqrt((c**2).sum()+1e-12)
def table(z,rows,title):
    print('\n###',title)
    for n,k in rows:
        o=[]
        for pn,pf in PR:
            m=pf(z);x=z[m&k];b=z[m]
            if len(x)<60: o.append('—');continue
            o.append(f'n{len(x):5d} {x.y.mean():.1%} t{tt(x.y-b.y.mean(),x.d):+.1f} пік{x.c10.mean():.2f} t{tt(x.c10-b.c10.mean(),x.d):+.1f} PF1 {PF(x.n1):.2f} PF3 {PF(x.n3):.2f} PF10 {PF(x.n10):.2f}')
        print(f'{n:40s}',' | '.join(o))
# входи
first=q.drop_duplicates('dno');base=lambda b:q[q.base>=b].drop_duplicates('dno')
mx=q.groupby('dno').base.max()
Z={'перший сигнал':first,'коли дно вже на M15+':base(15),'коли дно на H1+':base(60),'коли дно на H4+':base(240),'коли дно на D':base(1440)}
for n,z in Z.items(): table(z,[('усі',z.y>=0)],n)
def feats(z):
    al=lambda s:(z.tr60>0).astype(int)+(z.tr240>0)+(z.tr1440>0)
    a=al(0);F=lambda m:(z[f'fvg{m}']>0);O=lambda m:(z[f'ob{m}']>0);L=lambda m:(z[f'liq{m}']>0)
    st=[(f'структура {n} за',z[f'tr{m}']>0) for m,n in((30,'M30'),(60,'H1'),(240,'H4'),(1440,'D'))]+[(f'структура {n} проти',z[f'tr{m}']<0) for m,n in((60,'H1'),(240,'H4'),(1440,'D'))]+[('H4 і D за',(z.tr240>0)&(z.tr1440>0)),('H1, H4, D усі за',a==3),('усі проти',a==0),('H4 за, H1 проти (відкат)',(z.tr240>0)&(z.tr60<0)),('D за, H4 проти (відкат)',(z.tr1440>0)&(z.tr240<0)),('H4 злам (CHoCH) у наш бік <30 св',(z.tr240>0)&(z.kind240==2)&(z.age240<30)),('H1 злам у наш бік <30 св',(z.tr60>0)&(z.kind60==2)&(z.age60<30)),('H4 продовження (BOS) <30 св',(z.tr240>0)&(z.kind240==1)&(z.age240<30)),('H4 за + дно в знижці',(z.tr240>0)&(z.pos240<.5)),('D за + дно в знижці',(z.tr1440>0)&(z.pos1440<.5))]
    zo=[]
    for m,n in((60,'H1'),(240,'H4'),(1440,'D')): zo+=[(f'FVG {n}',F(m)),(f'FVG {n} свіжа',z[f'fvg1{m}'.replace('fvg1','fvg1')]>0),(f'ордерблок {n}',O(m)),(f'ордерблок {n} свіжий',z[f'ob1{m}']>0),(f'знято ліквідність {n}',L(m))]
    any_=F(240)|O(240)|L(240)|F(1440)|O(1440)|L(1440);h1=F(60)|O(60)|L(60);zo+=[('будь-яка зона H4/D',any_),('жодної зони H1/H4/D',~any_&~h1),('FVG+OB H4 разом',F(240)&O(240)),('ліквідність + FVG/OB H4',L(240)&(F(240)|O(240))),('ліквідність H4 + FVG/OB D',L(240)&(F(1440)|O(1440)))]
    co=[('СТРУКТУРА H4 за + зона H4/D',(z.tr240>0)&any_),('СТРУКТУРА D за + зона H4/D',(z.tr1440>0)&any_),('H4+D за + зона H4/D',(z.tr240>0)&(z.tr1440>0)&any_),('H4 за + знято ліквідність H4',(z.tr240>0)&L(240)),('H4 за + свіжа FVG/OB H4',(z.tr240>0)&((z.fvg1240>0)|(z.ob1240>0))),('D за + свіжа FVG/OB D',(z.tr1440>0)&((z.fvg11440>0)|(z.ob11440>0))),('D за + знято ліквідність H4',(z.tr1440>0)&L(240)),('H4 проти + знято ліквідність H4',(z.tr240<0)&L(240)),('повний ланцюжок: H4 за + ліквідність + FVG/OB',(z.tr240>0)&(L(60)|L(240))&(F(240)|O(240))),('повний + дешевий спред',(z.tr240>0)&(L(60)|L(240))&(F(240)|O(240))&(z.cs<=.05))]
    return st,zo,co
if __name__=='__main__':
    for n in('перший сигнал','коли дно на H1+'):
        z=Z[n];st,zo,co=feats(z);table(z,st,n+' — СТРУКТУРА');table(z,zo,n+' — ЗОНА');table(z,co,n+' — РАЗОМ')
