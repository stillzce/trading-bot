from dec_base import *
from exl import get
R=[]
for s,z in q.groupby('s'):
    d,_=get(s);T=d.index.values.astype('datetime64[ns]')+np.timedelta64(5,'m');H,L,Cc=d.h.values,d.l.values,d.c.values
    for x in z.itertuples():
        j=int(np.searchsorted(T,np.datetime64(x.now),side='right'));sd=x.sd;e=sd*x.e;r=e-sd*x.sl;hi=(H if sd>0 else -L)[j:];lo=(L if sd>0 else -H)[j:]
        u=(hi-e)/r;v=(lo-e)/r
        if len(u)==0: R.append([np.nan]*8);continue
        o=[]
        for w in(1.,1.25,1.5,2.,3.):   # стоп ширший у w разів; дійшли до 1 старого R і до 1 нового R
            st=np.flatnonzero(v<=-w);st=st[0] if len(st) else len(u);o.append(u[:st].max() if st else 0)
        st=np.flatnonzero(v<=-1);h=np.nan;ov=np.nan
        if len(st):
            a=st[0];b=min(a+288,len(u));h=u[a:b].max();ov=v[a:b].min()
        R.append([*o,h,ov,(st[0]*5/60 if len(st) else np.nan)])
    
D=pd.DataFrame(R,index=pd.concat([z for _,z in q.groupby('s')]).index,columns='p1 p125 p15 p2 p3 after over hrs'.split());q=q.join(D)
b=q[q.y==0];print('погані',len(b));print('дійшли майже: 0.8-1R',b.peak.between(.8,1).sum(),'0.5-0.8R',b.peak.between(.5,.8).sum(),'0.2-0.5',b.peak.between(.2,.5).sum(),'<0.2R',(b.peak<.2).sum(),'без стопа (дані скінчились)',b.hrs.isna().sum())
print('час до стопа, год: медіана',b.hrs.median(),'за 1 год',(b.hrs<=1).sum())
x=b[b.hrs.notna()];print('після стопа за добу ціна ВСЕ Ж пройшла +1R від старого входу:',(x.after>=1).sum(),'+2R',(x.after>=2).sum(),'з',len(x));k=x[x.after>=1];print('  у них стоп прокололи на (R): медіана',(-1-k.over).median().round(2),'до 0.25R',((-1-k.over)<=.25).sum(),'до 0.5R',((-1-k.over)<=.5).sum(),'до 1R',((-1-k.over)<=1).sum())
for w,c in((1,'p1'),(1.25,'p125'),(1.5,'p15'),(2,'p2'),(3,'p3')): print(f'стоп x{w}: +1 старий R взяли {(q[c]>=1).sum()} з {len(q)}; +1 НОВИЙ R {(q[c]>=w).sum()} = {(q[c]>=w).mean():.0%}')
# другий вхід після стопа
z=q.sort_values(['s','sd','now']);z['prevbad']=(z.y.shift()==0)&(z.s==z.s.shift())&(z.sd==z.sd.shift())&((z.now-z.now.shift())<pd.Timedelta('24h'));print('сетап після вибитого в той самий бік за добу',z.prevbad.sum(),z.y[z.prevbad].sum())
print('погані по роду:',{n:int((K[n]&(q.y==0)).sum()) for n in('вчора проти нас','3-9 год','вхід M5','вхід M30+')})
