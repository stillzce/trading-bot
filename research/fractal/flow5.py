import numpy as np,pandas as pd,sys,warnings;warnings.filterwarnings('ignore')
sys.path[:0]=['/home/claude/wtf'];import fractal as X
q=pd.read_pickle('flow4.pkl');T=q[q.g=='tradfi'].copy()
net=lambda x,G:np.where(x.pk>=G,G,np.where(x.open,0,-1))-x.cost.values
def cl(r,d): r=np.asarray(r,float);a=pd.Series(r).groupby(np.asarray(d)).agg(['sum','count']);m=r.mean();return m,m/(np.sqrt(((a['sum']-m*a['count'])**2).sum())/len(r))
RT={}
def ratio(s,key='topacc'):
    if (s,key) not in RT: z=np.load(f'flow/{s}.npz');o=np.argsort(z['mt'],kind='stable');RT[s,key]=(z['mt'][o]+300,np.log(z['m_'+key][o].astype(float)))
    return RT[s,key]
def agree(s,t,sd,lag=0,win=60,key='topacc'):
    mt,v=ratio(s,key);i=np.searchsorted(mt,t-lag,side='right')-1;dd=pd.Series(v).groupby(mt//86400).mean();out=np.full(len(t),np.nan)
    di=dd.index.values;dv=dd.values;D=(t-lag)//86400
    for k in range(len(t)):
        if i[k]<0 or not np.isfinite(v[i[k]]): continue
        w=(di<D[k])&(di>=D[k]-win)
        if w.sum()>=20: out[k]=np.nanmean(dv[w]<v[i[k]])
    return np.where(sd>0,out,1-out)
def A(lag=0,win=60,key='topacc'):
    r=pd.Series(np.nan,T.index)
    for s,x in T.groupby('s'): r[x.index]=agree(s,x.t.values,x.sd.values,lag,win,key)
    return r
def rep(n,m):
    s=f'{n:30s}'
    for tr in(True,False):
        x=T[m&(T.tr==tr)];a=cl(net(x,5),x.day);s+=f"{'пошук' if tr else 'ПЕРЕВ'} n {len(x)} 5R {a[0]:+.3f} (t {a[1]:.1f}) 3R {net(x,3).mean():+.3f} 10R {net(x,10).mean():+.3f} | "
    print(s)
a0=A()
for th in(.1,.2,.3,.4,.5): rep(f'проти натовпу ≤{th}',a0<=th)
for lag,n in((3600,'дані старі на 1 год'),(4*3600,'на 4 год'),(86400,'на добу'),(3*86400,'на 3 доби')): rep(n,A(lag)<=.3)
for w in(20,30,90): rep(f'норма за {w} днів',A(0,w)<=.3)
rep('лонги проти',(a0<=.3)&(T.sd>0));rep('шорти проти',(a0<=.3)&(T.sd<0));rep('вхід M1–M3',(a0<=.3)&(T.f<=3));rep('вхід M5+',(a0<=.3)&(T.f>=5));rep('+ за трендом 5 д',(a0<=.3)&(T.tr5>0));rep('+ проти тренду 5 д',(a0<=.3)&(T.tr5<=0));rep('лише тренд 5 д',T.tr5>.5)
hr=pd.to_datetime(T.t,unit='s').dt.hour;rep('08–23 Київ',(a0<=.3)&hr.between(6,20))
# випадковий вхід: той самий ринок і стоп, випадковий час, обидва боки
rng=np.random.default_rng(1);C=[]
for s,x in T.groupby('s'):
    z=np.load(f'flow/{s}.npz');o=np.argsort(z['t']);t,h,l,c=(z[k][o] for k in('t','h','l','c'));dw=pd.to_datetime(t,unit='s').dayofweek.values
    ix=np.flatnonzero((t>=x.t.min())&(t<=x.t.max())&(dw<5));J=rng.choice(ix,len(x)*6);R=rng.choice(x.R.values,len(J));sd=rng.choice([1,-1],len(J));pk=np.zeros(len(J));op=np.zeros(len(J),bool)
    for k,(j,r,d) in enumerate(zip(J,R,sd)):
        e=c[j];hh,ll=h[j+1:j+20001],l[j+1:j+20001];u,w=(hh/e-1,ll/e-1) if d>0 else (1-ll/e,1-hh/e);st=np.flatnonzero(w<=-r);op[k]=not len(st);n=st[0] if len(st) else len(u);pk[k]=u[:n].max()/r if n else 0
    f=pd.DataFrame(dict(s=s,t=t[J]+60,sd=sd,R=R,pk=pk,open=op));f['a']=agree(s,f.t.values,sd);C.append(f)
C=pd.concat(C,ignore_index=True);C['cost']=1e-4/C.R;C['day']=C.t//86400;cut=T.t[T.tr].max()
print('\nВИПАДКОВИЙ вхід');
for n,m in(('усі',C.a.notna()),('проти натовпу',C.a<=.3),('з натовпом',C.a>=.7)):
    for tr in(True,False): x=C[m&((C.t<=cut)==tr)];a=cl(net(x,5),x.day);print(n,'пошук' if tr else 'ПЕРЕВ',len(x),f'≥1R {(x.pk>=1).mean():.1%} ≥5R {(x.pk>=5).mean():.1%} 5R {a[0]:+.3f} (t {a[1]:.1f})')
# рахунок по порядку, макс 1 угода на ринок одночасно не враховано
x=T[a0<=.3].sort_values('t')
for y,n in((x,'усі'),(x[~x.tr],'лише перевірка')):
    for rk in(.0025,.005,.01): r=net(y,5);e=np.r_[1,np.cumprod(1+rk*r)];print(n,len(y),f'ризик {rk:.2%}: $1000→{1000*e[-1]:,.0f}, просадка {(1-e/np.maximum.accumulate(e)).max():.0%}')
print('угод на день',round(len(x)/x.day.nunique(),1),'виграшних 5R',f'{(x.pk>=5).mean():.1%}','найдовша серія без 5R',max(len(k) for k in ''.join('1' if v>=5 else '0' for v in x.pk).split('1')))
n=pd.read_pickle('nctx.pkl');n['y']=pd.to_datetime(n.now).dt.year;print('\nдовга історія, рух 5 днів за угодою / проти');m=n.mom5d.abs().quantile(.3)
for a,b in((2008,2013),(2014,2019),(2020,2023),(2024,2026)): v=n[n.y.between(a,b)];print(a,b,len(v),*(f'{k}: ≥5R {(z.peak>=5).mean():.1%} 5R {(z.r5-0).mean():+.3f}' for k,z in(('за',v[v.mom5d>m]),('проти',v[v.mom5d<-m]))))
