import io,contextlib
src=open('dec_dyn.py').read()
with contextlib.redirect_stdout(io.StringIO()): exec(src[:src.index("print(len(use),'умов')")])
from exl import get
al=pd.read_pickle('htf.pkl');al=al[al.now>='2026-11-26'][['s','f','now','sd','e','sl']].sort_values('now')
rows={}
def wt(b):
    a=(b.h+b.l+b.c)/3;e=a.ewm(span=14,adjust=False).mean();d=(a-e).abs().ewm(span=14,adjust=False).mean();return ((a-e)/(.015*d)).ewm(span=28,adjust=False).mean()
import fractal as X
SES=lambda h:0 if h<9 else 1 if h<15 else 2
for s,z in q.groupby('s'):
    d,_=get(s);d=d[d.index>='2026-10-01'];T=d.index.values.astype('datetime64[ns]')+np.timedelta64(5,'m');H,L,C=d.h.values,d.l.values,d.c.values;p=al[al.s==s];w5=wt(d).values;w15=pd.Series(wt(X.res(d,15)).values,X.res(d,15).index+pd.Timedelta('15min')).reindex(d.index+pd.Timedelta('5min'),method='ffill').values
    pr=[]
    for x in p.itertuples():
        j=int(np.searchsorted(T,np.datetime64(x.now),side='right'));lo=(L if x.sd>0 else -H)[j:];k=np.flatnonzero(lo<=x.sd*x.sl);st=j+k[0] if len(k) else 10**9;pr.append((x.now,x.sd,x.e,x.sl,x.f,j,st))
    for x in z.itertuples():
        j=int(np.searchsorted(T,np.datetime64(x.now),side='right'));sd=x.sd;e=sd*x.e;S=sd*x.sl;r=e-S;A=r/x.stop_atr;P=[a for a in pr if a[1]==sd and x.now-pd.Timedelta('48h')<=a[0]<x.now];dead=[a for a in P if a[6]<j];live=[a for a in P if a[6]>=j];op=[a for a in pr if a[1]==-sd and x.now-pd.Timedelta('24h')<=a[0]<x.now]
        o=dict(dead=len(dead),live=len(live),opp=len(op),oppdead=sum(a[6]<j for a in op))
        if dead:
            a=max(dead,key=lambda t:t[6]);pe,ps=sd*a[2],sd*a[3];ps_all=min(sd*b[3] for b in dead);hi=(H if sd>0 else -L);lo=(L if sd>0 else -H);seg=slice(a[5],a[6]);ppk=(hi[a[5]:a[6]].max()-pe)/(pe-ps) if a[6]>a[5] else 0
            zlow=a[6]+int(np.argmin(lo[a[6]:j])) if j>a[6] else a[6];m0=max(a[5]-60,0);plow=m0+int(np.argmin(lo[m0:a[5]]))
            o.update(since=(j-a[6])/12,deeper=(ps-S)/A,above_prev_entry=(e-pe)/A,prev_peak=ppk,prev_f=a[4],bigger_tf=x.f>a[4],bigger_stop=r/(pe-ps),overshoot=(ps-lo[a[6]:j].min())/A,under_all=(ps_all-S)/A,newses=(SES(x.now.hour)!=SES(pd.Timestamp(T[a[6]]).hour)) or pd.Timestamp(T[a[6]]).date()!=x.now.date(),newday=pd.Timestamp(T[a[6]]).date()!=x.now.date(),wdiv5=sd*(w5[zlow]-w5[plow]),wdiv15=sd*(w15[zlow]-w15[plow]),reclaim=e>pe,bounce=(hi[zlow:j].max()-lo[zlow])/A if j>zlow else 0,hh=e>hi[a[5]:a[6]].max() if a[6]>a[5] else False)
        rows[x.Index]=o
F=pd.DataFrame.from_dict(rows,orient='index');q=q.join(F);D=(q.dead>0).values;print('повтори після вибитого:',D.sum(),'добрих',y[D].sum(),'| перші (нікого за 48г)',((q.dead==0)&(q.live==0)).sum(),y[((q.dead==0)&(q.live==0)).values].sum(),'| живий попередній, без вибитих',((q.dead==0)&(q.live>0)).sum(),y[((q.dead==0)&(q.live>0)).values].sum(),'| і живий, і вибитий',((q.dead>0)&(q.live>0)).sum(),y[((q.dead>0)&(q.live>0)).values].sum())
rep('повтори',D);print('  великих рухів у повторах',bg(D),'із',len(big));rep('перші',~D)
z=q[D].copy();z['y']=y[D];
print('\nдобрі проти поганих (медіани), і дуже великі ≥10R');c='since deeper above_prev_entry prev_peak bigger_stop overshoot under_all wdiv5 wdiv15 bounce dead live opp oppdead hour yday_dir trend_d20 mom5d stop_atr leg_day vol4h disp dwt_240 dwt_60 wt_240 pos_today vs_dayopen'.split()
t=pd.DataFrame({'добрі':z[z.y==1][c].median(),'погані':z[z.y==0][c].median(),'≥10R':z[z.pk>=10][c].median()});u=z.groupby('mv').first();t['z']=[(z[z.y==1][k].mean()-z[z.y==0][k].mean())/np.sqrt(z[k].var()*(1/max((u.y==1).sum(),1)+1/max((u.y==0).sum(),1))) for k in c];print(t.round(2).sort_values('z',key=abs,ascending=False).to_string())
E2={}
b2=lambda n,v:E2.__setitem__(n,(v.fillna(False).astype(bool).values)&D)
b2('один вибитий',q.dead==1);b2('2 вибитих',q.dead==2);b2('3+ вибитих',q.dead>=3);b2('є ще живий попередній',q.live>0);b2('живого нема',q.live==0)
for a,b_ in((0,1),(1,3),(3,8),(8,48)): b2(f'після стопа {a}-{b_} год',q.since.between(a,b_))
b2('дно глибше за всі попередні',q.under_all>0);b2('дно вище за вибите (вищий мін)',q.deeper<0);b2('зняли глибоко >0.3 ходу',q.overshoot>.3);b2('зняли трохи <0.1',q.overshoot<.1);b2('вхід вище попереднього входу',q.above_prev_entry>0);b2('закрились вище піку попередньої',q.hh==True)
b2('старший ТФ ніж минулий',q.bigger_tf==True);b2('стоп ширший за минулий x1.5',q.bigger_stop>1.5);b2('стоп вужчий',q.bigger_stop<.7);b2('минула дала ≥1R до стопа',q.prev_peak>=1);b2('минула одразу впала <0.3R',q.prev_peak<.3);b2('нова сесія',q.newses==True);b2('новий день',q.newday==True);b2('та сама сесія',q.newses==False);b2('дивергенція WT M15',q.wdiv15>5);b2('нема дивергенції',q.wdiv15<0);b2('протилежний вибито',q.oppdead>0);b2('протилежних не було',q.opp==0)
base={n:v&D for n,v in V.items() if not n.startswith(('нафта за','BTC','S&P','золото за','пн','вт','ср','чт','пт','індекси','форекс','крипта','метали','нафта','вхід M','перша','2+','попередні','жодної'))}
AL={**E2,**base}
def st(m): g=y[m];uu=q[m].groupby('mv').y.first();return m.sum(),g.sum(),g.mean(),len(uu),uu.mean(),bg(m),np.where(pk[ded(m)]>=1,.95*pk[ded(m)],-1).sum()-cs[ded(m)].sum()
cl='умова n добрих частка рухів по_рухах великих потолокR'.split();r=pd.DataFrame([(n,*st(m)) for n,m in E2.items() if m.sum()>=15],columns=cl);print('\n',r.sort_values('частка',ascending=False).round(2).to_string(index=False))
R2=[]
for k in(2,3):
    for t_ in itertools.combinations(AL,k):
        if not any(a in E2 for a in t_): continue
        m=np.logical_and.reduce([AL[a] for a in t_])
        if m.sum()<16: continue
        s_=st(m)
        if s_[2]>=.65 and s_[3]>=12 and s_[4]>=.62 and y[m&h1].mean()>=.55 and y[m&~h1].mean()>=.55: R2.append((' + '.join(t_),*s_))
R2=pd.DataFrame(R2,columns=cl);print('\nкомбінацій живих',len(R2));print(R2.sort_values(['великих','потолокR'],ascending=False).head(14).round(2).to_string(index=False));print(R2.sort_values('потолокR',ascending=False).head(10).round(2).to_string(index=False))
q.to_pickle('dec_re.pkl')
print(z.sort_values('pk',ascending=False).drop_duplicates('mv')[['s','f','now','sd','pk','dead','since','deeper','overshoot','above_prev_entry','prev_peak','bigger_stop','newses','wdiv15','yday_dir','trend_d20']].head(16).round(2).to_string(index=False))
