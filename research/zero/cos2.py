from cos import *
SS=['US500','NAS100','US30','US2000','GER40','EU50','FRA40','UK100','JP225','HK50','AUS200','XAUUSD','XAG','OIL','BRENT','COPPER','BTC','ETH']
def feat(s):
    B=pickle.load(open('b15.pkl','rb'));d=B[s];t=d.index.values.astype('datetime64[s]').astype('int64');out=[];dayi=np.minimum(np.searchsorted(FL.index.values,d.index.values),len(FL)-1)
    # ширина: частка інших ринків групи, що вище своєї 5-денної середньої
    br=[]
    for q in SS:
        if q!=s and G[q]==G[s]: c=B[q].c;br.append((c>c.ewm(span=480).mean()).astype('f4').reindex(d.index,method='ffill'))
    br=np.nanmean(np.array(br),axis=0) if br else np.full(len(d),.5);del B
    for sd in(1,-1):
        X=prep(d,sd);c,h,l,o,a=X['c'],X['h'],X['l'],X['o'],X['atr'];pc=np.r_[c[0],c[:-1]];fin=((FL if sd>0 else FS)[s].values)[dayi]
        lvl={'16г':X['hi64'],'2д':X['hi192'],'5д':X['hi480']};k0={n:(c>v)&(pc<=v) for n,v in lvl.items()};any_=k0['16г']|k0['2д']|k0['5д'];K=np.flatnonzero(any_);K=K[(K>9600)&(K<len(d)-3)]
        for sw,ww in(('вузький',4),('середній',16),('широкий',64)):
            SL=np.minimum(X[f'lo{ww}'][K],c[K]-a[K]*{4:1,16:2,64:3}[ww])-.1*a[K];en=o[K+1];R=en-SL;co=RT[s]*np.abs(en)/R;ok=(R>0)&(co<=.15);k,sl,e,r0,cc=K[ok],SL[ok],en[ok],R[ok],co[ok]
            D={'s':s,'sd':sd,'sw':sw,'t0':t[k+1],'cost':cc,'big':np.where(k0['5д'][k],3,np.where(k0['2д'][k],2,1)),'ny':d.ny.dt.hour.values[k],'br':br[k] if sd>0 else 1-br[k],
             'x480':(c[k]-X['e480'][k])/X['day'][k],'x1920':(c[k]-X['e1920'][k])/X['day'][k],'x9600':(c[k]-X['e9600'][k])/X['day'][k],'sq':(X['hi64'][k]-X['lo64'][k])/X['day'][k],'sq5':(X['hi480'][k]-X['lo480'][k])/X['day'][k],'bar':(c[k]-o[k])/a[k],'va':(ema(a,96)/ema(a,1920))[k],'dow':d.ny.dt.dayofweek.values[k]}
            for xn,(tr,ta,be) in {'x16':('lo64',2,0),'x2':('lo192',3,2),'x5':('lo480',3,2)}.items():
                ex,xi,pk=sim(X,k,sl,ta,be,96*20,0,0,X[tr]);D[xn]=((ex-e)/r0-cc-(t[xi]-t[k])/86400/365*fin[k]*np.abs(e)/r0).astype('f4');D[xn+'t']=t[xi]
                if xn=='x5': D['pk']=pk
            q=pd.DataFrame(D);X5=q.x5t.values
            # жива плюсова угода того ж боку: остання відкрита, ще жива, ціна вище її входу на 1R+
            lv=np.zeros(len(q));num=np.zeros(len(q));op=[]
            for i in range(len(q)):
                op=[z for z in op if z[0]>q.t0.values[i]];g=[(c[k[i]]-z[1])/z[2] for z in op];lv[i]=max(g) if g else -9;num[i]=len(g)
                op.append((X5[i],e[i],r0[i]))
                if len(op)>40: op=op[-40:]
            q['live']=lv;q['num']=num;out.append(q)
    return pd.concat(out)
if __name__=='__main__':
    with Pool(2,maxtasksperchild=1) as p: d=pd.concat(p.map(feat,SS,chunksize=1),ignore_index=True)
    d['g']=d.s.map(G);d.to_pickle('cos2.pkl');print(len(d))
