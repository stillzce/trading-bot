import numpy as np,pandas as pd
q=pd.read_pickle('orig.pkl');F=list(q.columns[9:]);q[F]=q[F].astype(bool);q['y']=q.now.dt.year;q['d']=q.now.dt.strftime('%y%m%d');q['dw']=q.now.dt.dayofweek
def tt(v,w): c=v.groupby(w).sum();return c.sum()/np.sqrt((c**2).sum())
def row(t,z):
    if len(z)<100: print(t,len(z));return
    print(f'{t:44s} n={len(z):6d} 1R {(z.g1>=1).mean():.1%} брутто 1R {z.g1.mean():+.3f} 3R {z.g3.mean():+.3f} (t по днях, всі ринки разом {tt(z.g3,z.d):+.1f}) 5R {z.g5.mean():+.3f} | нетто 3R {(z.g3-z.cs).mean():+.3f}; спред<=0.05R: n={(z.cs<=.05).sum()} нетто {(z.g3-z.cs)[z.cs<=.05].mean():+.3f}')
a=q['тренд 5 днів проти'];m=q.dw==0;nw=q['новий екстремум 5 днів']
for d,n in enumerate(['пн','вт','ср','чт','пт']): row(f'{n}: проти руху 5 днів',q[a&(q.dw==d)])
for d,n in enumerate(['пн','вт','ср','чт','пт']): row(f'{n}: новий екстремум 5 днів',q[nw&(q.dw==d)])
row('пн не проти',q[m&~a])
for h0,h1 in((0,9),(9,15),(15,24)): row(f'пн проти {h0}-{h1} год',q[a&m&q.now.dt.hour.between(h0,h1-1)])
for sd in(1,-1): row(f'пн проти {"лонг" if sd>0 else "шорт"}',q[a&m&(q.sd==sd)])
z=q[a&m];print(z.groupby('y').agg(n=('g3','size'),h=('g1',lambda x:(x>=1).mean()),g=('g3','mean')).round(2).T.to_string())
t=z.assign(net=z.g3-z.cs).groupby('s').agg(n=('g3','size'),h=('g1',lambda x:(x>=1).mean()),g=('g3','mean'),net=('net','mean'),g5=('g5','mean')).round(3);print(t.to_string());print('ринків у плюсі брутто',(t.g>0).sum(),'нетто',(t.net>0).sum(),'з',len(t))
u=z.sort_values('now').groupby(['s','d']).head(1);row('лише перший у понеділок на ринок',u);row('  із них 23-26',u[u.y>=2023])
# інструмент перевірки: скільки таких "живих" пар дає чиста випадковість (перемішані тижні)
h=pd.read_pickle('htf.pkl');h['d']=h.now.dt.strftime('%y%m%d');h['n3']=h.g3-h.cs;H=[]
print('\nСЕТАПИ БОГДАНА')
for n,k in(('пн + проти 5 днів',(h.dow==0)&(h.mom5d<-1)),('пн решта',(h.dow==0)&~(h.mom5d<-1)),('вт-пт + проти 5 днів',(h.dow>0)&(h.mom5d<-1)),('решта',(h.dow>0)&~(h.mom5d<-1))):
    y=h[k];print(f'{n:24s} n={len(y)} 1R {(y.r1>0).mean():.1%} брутто 3R {y.g3.mean():+.3f} t {tt(y.g3,y.d):+.1f} нетто {y.n3.mean():+.3f} | по періодах',[(len(v),round(v.g3.mean(),3),round(v.n3.mean(),3)) for v in(y[y.now<'2019'],y[(y.now>='2019')&(y.now<'2023')],y[y.now>='2023'])],'≥10R %.1f%%'%((y.peak>=10).mean()*100))
y=h[(h.dow==0)&(h.mom5d<-1)];g=y.groupby('s').agg(n=('g3','size'),g=('g3','mean'),net=('n3','mean')).round(2);print(g.T.to_string());print('у плюсі нетто',(g.net>0).sum(),'з',len(g));w=y[y.cs<=.05];print('спред<=0.05R:',len(w),'нетто',round(w.n3.mean(),3),'t',round(tt(w.n3,w.d),1),[round(v.n3.mean(),3) for v in(w[w.now<'2019'],w[(w.now>='2019')&(w.now<'2023')],w[w.now>='2023'])])
for f,v in y.groupby('f'): print(f,len(v),round(v.g3.mean(),3),round(v.n3.mean(),3),end=' | ')
