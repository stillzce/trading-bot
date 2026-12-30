# Які ПЕРШІ угоди брати: стан інших угод у момент входу (тільки минуле)
from msf import *
TT=pickle.load(open('ms_TT.pkl','rb'));USD={'EURUSD':-1,'GBPUSD':-1,'AUDUSD':-1,'NZDUSD':-1,'USDCAD':1,'XAUUSD':-1}
grp=lambda s:'idx' if s in IDX else 'usd'
def side(s,g): return g if s in IDX else g*USD[s]
def table(T):
    out=[];live=[]
    for r in T:
        u=r['u'];live=[x for x in live if u-x['u']<72*3600]
        if K(r):
            f=dict(ow=0,ol=0,sw=0,sl=0,opw=0,st=0,wn=0,own=0)
            for x in live:
                dt=u-x['u']
                if dt<=0: continue
                k=np.searchsorted(x['tt'],dt)-1
                if k<0 or k>=len(x['c']): continue
                al=k<x['k0'];c=x['c'][k];same=x['s']==r['s']
                if grp(x['s'])==grp(r['s']):
                    a=side(x['s'],x['sd'])==side(r['s'],r['sd'])
                    if x['core'] or x['lp']>=0:
                        if al and not same and dt<86400: f['ow' if a and c>0 else 'ol' if a else 'opw' if c>0 else 'own']+=1
                if same and dt<86400:
                    if x['sd']==r['sd']:
                        if al and c>0: f['sw']+=1
                        elif al: f['sl']+=1
                        else: f['st']+=1
                    elif not al: f['wn']+=1
            y=hold(r,2,72,r['kb'])[0];z=hold2(r,ex=r['x900k'])[0]
            out.append(dict(m=pd.Timestamp(u,unit='s').strftime('%m'),day=u//86400,s=r['s'],g=grp(r['s']),sd=r['sd'],f=r['f'],base=r['base'],cost=r['spr']+r['co'],h=(u//3600)%24,y=y,z=z,e60=r['e60'],e300=r['e300'],e900=r['e900'],e3600=r['e3600'],x900=r['x900'],x3600=r['x3600'],peak=r['peak'],**f))
        live.append(r)
    return pd.DataFrame(out)
D={m:table(T) for m,T in TT.items()};pickle.dump(D,open('first.pkl','wb'))
def s(q,c='y'):
    y=q[c].values
    if len(y)<12: return f'n{len(y):4d}                    '
    w=pd.Series(y).groupby(q.day.values).sum();return f'n{len(y):4d} {y.mean():+.2f} PF{pf(y):.2f} t{y.sum()/np.sqrt((w**2).sum()):+.1f}'
R={'усі':lambda q:q.y==q.y,
'інші ринки за нас: є плюсова':lambda q:q.ow>0,'немає плюсової':lambda q:q.ow==0,'2+ плюсових':lambda q:q.ow>=2,'є мінусова за нас':lambda q:q.ol>0,'плюсових більше за протилежні':lambda q:q.ow>q.opw,'протилежні в плюсі':lambda q:q.opw>0,'протилежних у плюсі немає':lambda q:q.opw==0,'протил. у плюсі більше':lambda q:q.opw>q.ow,
'свій ринок: жива плюсова':lambda q:q.sw>0,'жива мінусова':lambda q:q.sl>0,'жодної живої':lambda q:(q.sw==0)&(q.sl==0),'за добу вже 1+ стоп у цей бік':lambda q:q.st>0,'3+ стопи':lambda q:q.st>=3,'стопів у цей бік не було':lambda q:q.st==0,'протилежний бік стопнуло 1+':lambda q:q.wn>0,'протилежний стопнуло 3+':lambda q:q.wn>=3,
'індекси':lambda q:q.g=='idx','валюти+золото':lambda q:q.g=='usd','золото':lambda q:q.s=='XAUUSD','індекси лонг':lambda q:(q.g=='idx')&(q.sd>0),'індекси шорт':lambda q:(q.g=='idx')&(q.sd<0),
'дно M1–M3':lambda q:q.base<=180,'дно M5–M15':lambda q:q.base.between(300,900),'дно M30+':lambda q:q.base>=1800,'H1 WT за нас':lambda q:q.e3600>0,'H1 WT проти':lambda q:q.e3600<=0,'M15 WT за нас':lambda q:q.e900>0,'M15 WT проти':lambda q:q.e900<=0,'H1 був на дні':lambda q:q.x3600>=60,'M15 був на дні':lambda q:q.x900>=60,'M15 не був на дні':lambda q:q.x900<60,
'витрати ≤0.05':lambda q:q.cost<=.05,'0.05–0.1':lambda q:q.cost.between(.05,.1),'>0.1':lambda q:q.cost>.1,'Азія':lambda q:q.h<9,'Європа':lambda q:q.h.between(9,15),'США':lambda q:q.h>=16}
for n,f in R.items(): print(f'{n:34s}','груд',s(D['dec'][f(D['dec'])]),'| осінь',s(D['aut'][f(D['aut'])]),'|| тримати:',s(D['dec'][f(D['dec'])],'z')[6:22],'/',s(D['aut'][f(D['aut'])],'z')[6:22])
