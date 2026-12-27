import io,contextlib
src=open('dec_dyn.py').read();exec(src[:src.index("print(len(use),'умов')")])
A=(yd>.4)&V['9-18 год']&V['WT H4 вже розвернувся'];Bm=(np.abs(yd)<=.4)&V['тренд D20 за']&V['стоп 0.1-0.25']&V['перша спроба'];Cm=(yd<-.4)&V['рух 5 днів проти']&V['ціна вже пройшла відкриття дня']
print('-----')
for n,m in(('А',A),('Б тренд',Bm),('А+Б, В пропускаємо',A|Bm),('А+Б+В',A|Bm|Cm)):
    d=rep(n,m);z=q[d];print('   великих',bg(m),'з',len(big),{k:int((z.pk>=k).sum()) for k in(1,2,3,5,10,20)},'лонг/шорт',(z.sd>0).sum(),(z.sd<0).sum(),'добрих лонг',int(z.y[z.sd>0].sum()),'шорт',int(z.y[z.sd<0].sum()),'сума піків без -5%',round(z.pk[z.pk>=1].sum()),'днів',z.now.dt.date.nunique())
    if n.startswith('А+Б, В'): 
        print(z.sort_values('pk',ascending=False)[['s','f','now','sd','pk']].head(9).round(1).to_string(index=False));mi=q[~q.mv.isin(set(q.mv[m]))&(q.pk>=1)].sort_values('pk',ascending=False).drop_duplicates('mv');print('пропущено рухів',len(mi),'сума',round(.95*mi.pk.sum()));print(mi[['s','f','now','sd','pk','yday_dir','trend_d20','stop_atr','try_n','hour']].head(12).round(2).to_string(index=False));z.to_csv('dec_dyn.csv',columns=['s','f','now','sd','e','sl','pk'],index=False)
        r=z[['r1x','r3x','r5x','r10x']] if 'r1x' in z else None
s=pd.read_pickle('dec_str.pkl');d=ded(A|Bm)
for c in('r1x','r3x','r5x','r10x'):
    x=s.loc[q.index[d],c]-s.loc[q.index[d],'cs'];print(c,round(x.sum(),1),'PF',round(x[x>0].sum()/-x[x<0].sum(),2))
