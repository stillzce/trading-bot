import pandas as pd,numpy as np
q=pd.read_pickle('htf.pkl');print('останні дані по ринках:',q.groupby('s').now.max().dt.strftime('%d.%m.%y').to_dict())
q=q.sort_values(['s','sd','now']).reset_index(drop=True)
# один рух = один сетап: той самий ринок і бік, наступний сигнал у межах 6 год від попереднього і той самий/близький стоп
def moves(z):
    z=z.sort_values(['s','sd','now']);new=(z.s!=z.s.shift())|(z.sd!=z.sd.shift())|((z.now-z.now.shift())>pd.Timedelta('6h'));z=z.assign(mv=new.cumsum());return z
d=moves(q[(q.now>='2026-12-01')&(q.now<'2026-12-23')]);top=d[d.peak>=10]
print('грудень: сетапів',len(d),'рухів',d.mv.nunique(),'| ≥5R',(d.peak>=5).sum(),'| ≥10R сетапів',len(top),'рухів',top.mv.nunique())
best=top.sort_values('peak',ascending=False).drop_duplicates('mv')
F=['s','f','now','sd','peak','stop_atr','leg_day','trend_d20','mom5d','hour','hi','near','prev_D','prev_W','fr_H4x','fr_Dx','fr_Wx','fvg_H4x','fvg_Dx','fvg1_Dx','fvg_Wx','sweep_asia','fresh_day_low','cs']
pd.set_option('display.width',260);pd.set_option('display.max_columns',40);print(best[F].round(2).to_string(index=False))
B=['prev_D','prev_W','prev_M','fr_H4x','fr_Dx','fr_Wx','fvg_H4x','fvg_Dx','fvg1_Dx','fvg_Wx','fvg_Mx','sweep_asia','fresh_day_low','inFVGagainst_H4','inFVGagainst_D']
q['trend_yes']=q.trend_d20>0;q['mom_yes']=q.mom5d>0;q['ny']=q.hour.between(15,18);q['eu']=q.hour.between(9,12);q['night']=q.hour<9;q['stop_small']=q.stop_atr<.1;q['leg_big']=q.leg_day>1;q['clear']=q.near>2;q['calm']=q.vol4h<.8;q['m5']=q.f==5;q['long']=q.sd>0;q['level']=q.prev_D|q.prev_W|q.fr_Dx|q.fr_Wx;q['any_left']=q.level|q.fvg_Dx|q.fvg_Wx|q.fvg_H4x|q.fr_H4x
G=B+['level','any_left','trend_yes','mom_yes','ny','eu','night','stop_small','leg_big','clear','calm','m5','long']
d=moves(q[(q.now>='2026-12-01')&(q.now<'2026-12-23')]);t1=d[d.peak>=10].sort_values('peak',ascending=False).drop_duplicates('mv');rest=d[~d.mv.isin(t1.mv)].drop_duplicates('mv')
o=q[(q.now>='2026-01-01')&(q.now<'2026-12-01')];o=moves(o);ot=o[o.peak>=10].sort_values('peak',ascending=False).drop_duplicates('mv');ore=o[~o.mv.isin(ot.mv)].drop_duplicates('mv')
a=moves(q[q.now<'2026']);at=a[a.peak>=10].sort_values('peak',ascending=False).drop_duplicates('mv');are=a[~a.mv.isin(at.mv)].drop_duplicates('mv')
print('\nрухів: грудень топ',len(t1),'решта',len(rest),'| січ-лис топ',len(ot),'решта',len(ore),'| до 2026 топ',len(at),'решта',len(are));R=[]
for c in G:
    p,r=t1[c].mean(),rest[c].mean();s=np.sqrt(p*(1-p)/len(t1)+r*(1-r)/len(rest)+1e-9);R.append((c,p,r,(p-r)/s,ot[c].mean(),ore[c].mean(),at[c].mean(),are[c].mean()))
print(pd.DataFrame(R,columns='ознака топ_груд решта_груд z топ_2026 решта_2026 топ_до26 решта_до26'.split()).sort_values('z',key=abs,ascending=False).round(2).to_string(index=False))
# кластери: дні і ринки
print('\nтоп по днях',t1.now.dt.strftime('%d.%m').value_counts().sort_index().to_dict());print('по ринках',t1.s.value_counts().to_dict());print('бік',t1.sd.value_counts().to_dict(),'година',t1.hour.value_counts().sort_index().to_dict())
# перевірка найкращих грудневих ознак правилом: частка ≥10R і ≥5R з ознакою та без, грудень/2026/раніше
for c in pd.DataFrame(R).sort_values(3,key=abs,ascending=False)[0][:6]:
    print(c,*[f"{n}: з {z[z[c]].peak.ge(10).mean():.1%}/{z[z[c]].g5.mean():+.2f} без {z[~z[c]].peak.ge(10).mean():.1%}/{z[~z[c]].g5.mean():+.2f}" for n,z in(('груд',d),('січ-лис',o),('до 2026',a))],sep=' | ')
m=pd.read_pickle('left1.pkl');m=m[m.now>='2026-12-01'];print('\nM1-дані, грудень EUR/GBP/XAU, ≥8R:');print(m[m.peak>=8].sort_values('peak',ascending=False)[['s','f','now','sd','peak','sweep_day','fr_H4','fvg_H4','trend_d20','hour','lo','hi','cs']].round(2).to_string(index=False));print('усього',len(m))
