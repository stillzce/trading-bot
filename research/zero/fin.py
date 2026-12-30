from cos import *
IDX=['US500','NAS100','US30','US2000','GER40','EU50','FRA40','UK100','JP225','HK50','AUS200'];COM=['XAUUSD','XAG','OIL','BRENT','COPPER'];CR=['BTC','ETH'];SS=IDX+COM+CR
def one2(s):
    d=pickle.load(open('b15.pkl','rb'))[s];t=d.index.values.astype('datetime64[s]').astype('int64');X=prep(d,1);c,h,l,o,a=X['c'],X['h'],X['l'],X['o'],X['atr'];pc=np.r_[c[0],c[:-1]]
    b={n:(c>X[v])&(pc<=X[v]) for n,v in((1,'hi64'),(2,'hi192'),(3,'hi480'))};g=G[s]
    e0=(b[2]&~b[3]) if g=='idx' else b[1]|b[2]|b[3];K=np.flatnonzero(e0);K=K[(K>9600)&(K<len(d)-3)];ww,mu=(16,2) if g=='com' else (4,1)
    SL=np.minimum(X[f'lo{ww}'][K],c[K]-mu*a[K])-.1*a[K];en=o[K+1];R=en-SL;co=RT[s]*en/R;ok=(R>0)&(co<=.15);K,SL,en,R,co=K[ok],SL[ok],en[ok],R[ok],co[ok]
    dayi=np.minimum(np.searchsorted(FL.index.values,d.index.values),len(FL)-1);fin=FL[s].values[dayi];q=[]
    for mo in(0,2,3,5,10):
        ex,xi,pk=sim(X,K,SL,3,2,96*20,0,mo,X['lo480']);w=xi>0;cx=co[w]+(t[xi[w]]-t[K[w]])/86400/365*fin[K[w]]*en[w]/R[w]
        q.append(pd.DataFrame(dict(mo=mo,s=s,g=g,t0=t[K[w]+1],t1=t[xi[w]],e=en[w],R=R[w],cx=cx,r=(ex[w]-en[w])/R[w]-cx,pk=pk[w])))
    day=pd.Series(c,index=t//86400).groupby(level=0).last();return pd.concat(q),s,day
def curve(q,DC,W):   # щоденна оцінка рахунку, % від старту без компаунду; W — ризик % на угоду за групою
    d0=int(q.t0.min()//86400);d1=int(q.t1.max()//86400)+1;eq=np.zeros(d1-d0+1)
    for r in q.itertuples():
        w=W[r.g];a,b=r.t0//86400-d0,r.t1//86400-d0
        if b>a: eq[a:b]+=w*((DC[r.s][a:b]-r.e)/r.R-r.cx*.5)
        eq[b:]+=w*r.r
    return pd.Series(eq,index=pd.to_datetime(np.arange(d0,d1+1)*86400,unit='s')),d0
def stat(q,DCr,W,lab):
    d0=int(q.t0.min()//86400);d1=int(q.t1.max()//86400)+1;ix=np.arange(d0,d1+1);DC={s:v.reindex(ix).ffill().bfill().values for s,v in DCr.items()};eq,_=curve(q,DC,W);dd=(eq.cummax().clip(lower=0)-eq);w=q.g.map(W).values;y=q.r.values*w;m=eq.resample('ME').last().diff().fillna(eq.iloc[0]);dr=eq.diff();yr=eq.resample('YE').last().diff();yr.iloc[0]=eq.resample('YE').last().iloc[0]
    print(f"{lab:22s} угод/міс {len(q)/(len(eq)/30.4):4.0f} PF {y[y>0].sum()/-y[y<0].sum():.2f} WR {(y>0).mean():.0%} сер.плюс {q.r[q.r>0].mean():.1f}R 10R+ {(q.r>=10).mean():.1%} | рік {eq.iloc[-1]/len(eq)*365:+.1f}% просадка {dd.max():.1f}% день {-dr.min():.1f}% міс+ {(m>0).mean():.0%} шарп {dr.mean()/dr.std()*365**.5:.2f} | "+' '.join(f"{i.year}:{v:+.0f}" for i,v in yr.items()))
    return eq
if __name__=='__main__':
    with Pool(2) as p: r=p.map(one2,SS,chunksize=1)
    q=pd.concat([x[0] for x in r]).sort_values('t0');DC={x[1]:x[2] for x in r};pickle.dump((q,DC),open('fin.pkl','wb'),protocol=4)
    L=pd.Timestamp('2022-01-01').timestamp();o=q[(q.t1<L)&(q.t0>=pd.Timestamp('2014-06-01').timestamp())]
    for mo in(0,2,3,5,10):
        x=o[o.mo==mo];sd={g:pd.Series(x.r[x.g==g].values).groupby(x.t0[x.g==g].values//604800).sum().std() for g in('idx','com','cry')}
        W={g:1/sd[g] for g in sd};k=.05/np.mean(list(W.values()));W={g:round(v*k,3) for g,v in W.items()};print('\nмакс відкритих на ринок',mo or 'без межі',W)
        for g in('idx','com','cry'): stat(x[x.g==g],DC,W,'  '+g)
        stat(x,DC,W,'  РАЗОМ')
