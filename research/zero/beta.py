# H12/D1 дно + закриття за FVG, індекси лонг: проти випадкового входу тих самих років і розміру стопу
from wtb import *
cf=[dict(n=n,tf=q,kind='fvg',side=(1,),H=24*250) for q,n in((12,'H12'),(24,'D1'))]
d=run(cf);d=d[d.g=='idx'].reset_index(drop=True);d['per']=np.where(d.y<2018,'≤2017',np.where(d.y<2022,'18–21','22–26'));rg=np.random.default_rng(1)
B={}
def sim(s,q,js,slp):   # та сама механіка: стоп slp (частка), вихід на протилежному fvg того ж ТФ
    if (s,q) not in B:
        m=M[s];b=agg(m,q);x=sigs(b,-1,60,'exit',20)[0];B[s,q]=(m.o.values,m.l.values,m.c.values,b['j'][x],m.index.values.astype('datetime64[s]').astype('int64'),m.index.year.values)
    o,l,c,xh,t,y=B[s,q];out=[]
    for j,p in zip(js,slp):
        e=o[j+1];R=e*p;m=min(j+1+24*250,len(o)-1);xx=xh[np.searchsorted(xh,j+1):];end=min(m,xx[0] if len(xx) else 10**9);w=np.flatnonzero(l[j+1:end+1]<=e-R)
        if len(w): k=j+1+w[0];px=min(e-R,o[k])
        else: k=end;px=c[k]
        out.append((px-e)/R-RT[s]/p-(t[k]-t[j+1])/86400/365*FL[s].values[min(np.searchsorted(FL.index.values,np.datetime64(int(t[j]),'s')),len(FL)-1)]/p)
    return out
pf=lambda y:y[y>0].sum()/-y[y<0].sum()
for q,n in((12,'H12'),(24,'D1')):
    x=d[d.n==n];print('\n',n,'усього',len(x),'сер',round(x.r.mean(),2),'PF',round(pf(x.r.values),2),'WR',round((x.r>0).mean(),2),'5R+',round((x.r>=5).mean(),3),'10R+',round((x.r>=10).mean(),3),'макс',round(x.r.max(),1),'без3',round(np.sort(x.r)[:-3].mean(),2),'тримаємо днів',round(((x.t1-x.t0)/86400).median(),1),'стоп %',round(x.sl.median()*100,2),'на рік',round(len(x)/12.5))
    C={p:[] for p in('≤2017','18–21','22–26','разом')}
    for _ in range(200):
        a=[]
        for (s,y),g in x.groupby(['s','y']):
            if (s,q) not in B: sim(s,q,[2500],[.02])
            J=np.flatnonzero(B[s,q][5]==y);J=J[(J>2400)&(J<len(B[s,q][0])-30)]
            if len(J)<50: continue
            a+=[(g.per.iloc[0],v) for v in sim(s,q,rg.choice(J,len(g)),g.sl.values)]
        a=pd.DataFrame(a,columns=['p','r'])
        for p in C: C[p].append(a.r[a.p==p].mean() if p!='разом' else a.r.mean())
    for p in C: z=x if p=='разом' else x[x.per==p];c=np.array(C[p]);print(f'  {p:7s} n{len(z):4d} наш {z.r.mean():+.2f}R PF{pf(z.r.values):.2f} WR{(z.r>0).mean():.0%} | випадковий {np.nanmean(c):+.2f}R  шанс випадково {np.mean(c>=z.r.mean()):.3f}')
    print(x.groupby('y').r.agg(['size','sum']).round(1).T.to_string());w=x[x.t0>=pd.Timestamp('2026-09-01').timestamp()];print(' вер–груд 2026:',[(r.s,str(pd.to_datetime(r.t0,unit='s'))[:16],round(r.r,1),round(r.pk,1)) for r in w.itertuples()]);print(' кінець даних',{s:str(M[s].index[-1])[:10] for s in('US500','NAS100','GER40','US30')})
    e=x.sort_values('t1').r.cumsum();print(' найбільша просадка',round((e.cummax()-e).max(),1),'R; серія стопів',max(len(list(v)) for k,v in __import__('itertools').groupby(x.sort_values('t0').r<=0) if k))
