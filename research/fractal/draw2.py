import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
P=[(1,'NZDUSD','07:18',1),(2,'NAS100','07:40',2),(3,'GBPUSD','10:00',5),(4,'XAUUSD','11:03',1),(5,'US500','12:02',2)]
r=pd.read_pickle('today.pkl');UP,DN='#26a69a','#ef5350'
q0=pd.read_pickle('d720.pkl');q0=q0[(q0.spr<=.2)&q0.hour.between(9,21)&(q0.now<'2026-12-24')&(q0.now>'2026-12-07')];g=q0.sample(frac=1,random_state=77).drop_duplicates('s').head(5);g[['now','s','f','base','sd','e','sl','pk','n1','n3','n5','wt30','wt60','mv1440']].to_pickle('set2_key.pkl')
for num,x in enumerate(g.itertuples(),6):
    s,f,t=x.s,x.f,x.now.strftime('%H:%M');d=pd.read_pickle(f'now_{s}.pkl');d=d[d.index<x.now];dg={'XAUUSD':1,'NAS100':0,'US500':1}.get(s,5);R=abs(x.e-x.sl)
    TF=[f,5 if f<5 else 15,30 if f<5 else 60];fig,ax=plt.subplots(6,1,figsize=(9,16),dpi=120,gridspec_kw=dict(height_ratios=[3.2,1]*3,hspace=.12),facecolor='#131722')
    for p,m in enumerate(TF):
        b=X.res(d,m) if m>1 else d;w=np.asarray(X.wt(b));K=min(90,len(b));st=len(b)-K;q=b.iloc[st:];a,c=ax[2*p],ax[2*p+1]
        full=b.index[-1]+pd.Timedelta(minutes=m)<=x.now
        for i,(o,h,l,cl) in enumerate(zip(q.o,q.h,q.l,q.c)): col=UP if cl>=o else DN;a.plot([i,i],[l,h],color=col,lw=1);a.add_patch(Rectangle((i-.35,min(o,cl)),.7,max(abs(cl-o),(q.h.max()-q.l.min())*1e-3),color=col))
        lo,hi=min(q.l.min(),x.sl,x.e),max(q.h.max(),x.sl,x.e);pad=(hi-lo)*.06;H,L_,C=b.h.values,b.l.values,b.c.values
        for k in range(max(2,st-200),len(b) if full else len(b)-1):
            for sg in(1,-1):
                z=(H[k],L_[k-2]) if sg<0 and H[k]<L_[k-2] else (H[k-2],L_[k]) if sg>0 and L_[k]>H[k-2] else None
                if z is None or z[1]<lo or z[0]>hi or (z[1]-z[0])<(hi-lo)*.006: continue
                if ((C[k+1:]>z[1]) if sg<0 else (C[k+1:]<z[0])).any(): continue
                x0=max(k-2-st,-1);a.add_patch(Rectangle((x0,z[0]),K+6-x0,z[1]-z[0],color=DN if sg<0 else UP,alpha=.18,lw=0))
        a.axhline(x.e,color='#e0e3eb',lw=1,ls='--');a.axhline(x.sl,color='#ff9800',lw=1.2);a.text(K+6.4,x.e,f'вхід {x.e:.{dg}f}',color='#e0e3eb',fontsize=10,va='center');a.text(K+6.4,x.sl,f'стоп {x.sl:.{dg}f}',color='#ff9800',fontsize=10,va='center')
        a.set_ylim(lo-pad,hi+pad);a.text(.01,.96,f'M{m}' if m<60 else 'H1',transform=a.transAxes,color='white',fontsize=17,weight='bold',va='top',bbox=dict(facecolor='#131722',edgecolor='none',alpha=.75,pad=2))
        ww=w[st:];sig=pd.Series(w).rolling(4).mean().values[st:];c.plot(ww,color='#2962ff',lw=1.8);c.plot(sig,color='#787b86',lw=1);c.axhline(60,color=DN,lw=.9,ls=':');c.axhline(-60,color=UP,lw=.9,ls=':');c.fill_between(range(K),60,np.maximum(ww,60),color=DN,alpha=.4);c.fill_between(range(K),-60,np.minimum(ww,-60),color=UP,alpha=.4);c.set_ylim(-95,95);c.set_yticks([-60,60])
        tk=list(range(0,K,18));c.set_xticks(tk);c.set_xticklabels([q.index[i].strftime('%H:%M') for i in tk])
        for g in(a,c): g.set_xlim(-1,K+6);g.set_facecolor('#131722');g.tick_params(colors='#b2b5be',labelsize=9);[v.set_color('#2a2e39') for v in g.spines.values()];g.grid(color='#1e222d',lw=.6)
        a.set_xticks([]);a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.{dg}f}'))
    fig.suptitle(f"№{num}   {s}   {'ЛОНГ' if x.sd>0 else 'ШОРТ'}   вхід M{f}   {t}",color='white',fontsize=19,weight='bold',y=.985);fig.subplots_adjust(left=.1,right=.86,top=.955,bottom=.04);fig.savefig(f'out/setup_{num}.png',facecolor=fig.get_facecolor());plt.close(fig)
