from fin import *
q,DC=pickle.load(open('fin.pkl','rb'));q=q[(q.mo==5)&(q.g!='com')];W0={'idx':.039,'cry':.037};L=pd.Timestamp('2022-01-01').timestamp();S0=pd.Timestamp('2014-06-01').timestamp()
old=q[(q.t0>=S0)&(q.t1<L)];new=q[q.t0>=L]
def mk(W): return {k:v for k,v in W.items()}
print('СТАРЕ (на чому будували)');
for g in('idx','cry'): stat(old[old.g==g],DC,W0,'  '+g)
stat(old,DC,W0,'  разом')
print('ЗАКРИТЕ 2022–2026, один раз')
for g in('idx','cry'): stat(new[new.g==g],DC,W0,'  '+g)
e=stat(new,DC,W0,'  разом');print('найгірші місяці',e.resample('ME').last().diff().nsmallest(4).round(1).to_dict())
for s in('BTC','ETH'): stat(new[new.s==s],DC,{'cry':.037},'  '+s)
def T(x): y=x.r.values;w=pd.Series(y).groupby(x.t0.values//604800).sum();return y.sum()/np.sqrt((w**2).sum())
for g in('idx','cry'): x=new[new.g==g];print(g,'сер R',round(x.r.mean(),3),'t',round(T(x),2),'без 3 найкр. тижнів',round((x.r.sum()-x.r.groupby(x.t0//604800).sum().nlargest(3).sum())/len(x),3),x.groupby('s').r.agg(['size','mean']).round(2).T.to_dict())
g=new[new.g=='cry'];r=(g.r<=0).values;import itertools;print('серія стопів крипта',max(len(list(v)) for k,v in itertools.groupby(r) if k),'сер тривалість, дн, плюсових',((g.t1-g.t0)[g.r>0]/86400).median(),'угод крипти разом',len(g),'медіана стопу %',(g.R/g.e).median()*100)
