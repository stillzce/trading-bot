import pandas as pd,numpy as np
q=pd.read_pickle('htf.pkl');q['day']=q.s+q.now.dt.strftime('%Y%m%d');T=q.now<'2019'
for k in('g3','g5','g10'): q['n'+k]=q[k]-q.cs
def E(z,k):
    g=z.groupby('day')[k].agg(['sum','size']);n=g['size'].sum();m=g['sum'].sum()/n;return m,m/(np.sqrt(((g['sum']-m*g['size'])**2).sum())/n+1e-12)
def row(t,z):
    if len(z)<150: print(f'{t:34s} n={len(z)}');return
    c=z[z.cs<=.05];A,B=z[z.now<'2019'],z[z.now>='2019'];f=lambda v:f'{v[0]:+.3f}({v[1]:+.1f})'
    print(f"{t:34s} n={len(z):6d} ≥10R {(z.peak>=10).mean():.1%} | без витрат 5R: до19 {f(E(A,'g5'))} 19+ {f(E(B,'g5'))} | 10R: {f(E(A,'g10'))} {f(E(B,'g10'))} | дешеві n={len(c):5d} нетто 3R {f(E(c,'ng3'))} 5R {f(E(c,'ng5'))}")
row('усі',q)
print('--- мінімум/максимум попереднього періоду');[row(g,q[q['prev_'+g]]) for g in 'DWMQ']
print('--- фрактал зняли');[row(g,q[q['fr_'+g+'x']]) for g in('H4','D','W','M','Q')]
print('--- фрактал, якого ще не торкались');[row(g,q[q['frU_'+g]]) for g in 'DWMQ']
print('--- дно в старшій FVG за нас');[row(g,q[q['fvg_'+g+'x']]) for g in('H4','D','W','M','Q')]
print('--- те саме, перший торк');[row(g,q[q['fvg1_'+g+'x']]) for g in('H4','D','W','M','Q')]
print('--- вхід у FVG проти нас');[row(g,q[q['inFVGagainst_'+g]]) for g in('H4','D','W','M')]
print('--- дно в нижній чверті діапазону 20 свічок');[row(g,q[q['pos_'+g]<=.25]) for g in('D','W','M')];[row('верхня '+g,q[q['pos_'+g]>=.75]) for g in('D','W','M')]
print('--- разом');L=q.prev_D
row('вчора + нетронутий D',L&False if 0 else q[L&q.frU_D]);row('вчора + тиждень',q[L&q.prev_W]);row('вчора без тижня',q[L&~q.prev_W]);row('вчора + FVG D',q[L&q.fvg_Dx]);row('вчора + FVG W',q[L&q.fvg_Wx]);row('вчора + FVG H4',q[L&q.fvg_H4x]);row('вчора, немає FVG D/W проти',q[L&~q.inFVGagainst_D&~q.inFVGagainst_W])
row('будь-який W/M/Q рівень',q[q.prev_W|q.prev_M|q.prev_Q|q.fr_Wx|q.fr_Mx])
row('рівень (D/W/M) + FVG (D/W/M)',q[(q.prev_D|q.prev_W|q.prev_M|q.frU_D|q.frU_W)&(q.fvg_Dx|q.fvg_Wx|q.fvg_Mx)]);row('жодного рівня і FVG D+',q[~(q.prev_D|q.prev_W|q.prev_M|q.fr_Dx|q.fr_Wx|q.fr_Mx|q.fvg_Dx|q.fvg_Wx|q.fvg_Mx)])
big=q.peak>=10
print('\nчастка серед великих ≥10R / решти');[print(f'  {c:18s} {q.loc[big,c].mean():.0%} / {q.loc[~big,c].mean():.0%}') for c in q.columns if c.startswith(('prev_','fr_','frU_','fvg_','fvg1_')) and c[-1] in 'DWMQx']
