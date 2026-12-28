import sys,time,types,pandas as pd
import bot,fractal as X,lead
src=X.DukaSource();bot.SYMBOLS=['EURUSD','NAS100','XAUUSD'];bot.SRC_FOR_LABEL=src
for m in X.CHECK:
    if m not in bot.TF_MIN.values(): bot.TF_MIN[f"{m}m"]=m
bot.FIRST_FETCH_DAYS.update({"1m":6.3,"5m":14,"15m":20,"30m":25,"1H":180})
c=X.make_cache(bot,src);sec=lead.Seconds(src);log=[]
bot.tg=lambda m,d,files=None:(log.append(d.get('text')),{'message_id':1})[1]
now=pd.Timestamp.now(tz='UTC')
for s in bot.SYMBOLS:
    B=X.frames(c,s,1);F=lead.base_frames(B,c,s);t0=time.time();one=sec.get(s);t1=time.time();n1=len(one);sec.get(s);t2=time.time()
    o=one.set_axis(X.to_ny(one.index));n=X.to_ny(pd.DatetimeIndex([pd.Timestamp.now(tz='UTC')]))[0];G=lead.sec_frames(o,n);r=lead.against({**G,**F},n-pd.Timedelta(hours=1));t3=time.time()
    print('CHK',s,'ТФ',[lead.nm(k) for k in F],'секунд',n1,'перше',round(t1-t0,1),'докачка',round(t2-t1,1),'рахунок',round(t3-t2,2),{lead.nm(k):len(v) for k,v in G.items()},'відставання',pd.Timestamp.now(tz='UTC')-sec.d[s].index[-1])
    print(r[r.f<60][['f','now','sd','e','sl','base','blk']].tail(12).to_string())
    p=float(B[1].c.iloc[-1]);a=float((B[1].h-B[1].l).mean())
    S=dict(trades=[]) if s==bot.SYMBOLS[0] else S
    for sd in(1,-1): S['trades'].append(dict(id=len(S['trades'])+1,sym=s,f=5,sd=sd,e=p,sl=p-sd*8*a,near=99.,t=str(B[1].index[-1]),last=str(B[1].index[-1]+pd.Timedelta(minutes=1)),mfe=0.,mae=0.,zone_on=None,dec='y',R=None,mid=1,r3=1.))
end=time.time()+420
while time.time()<end:
    for s in bot.SYMBOLS: lead.minute(bot,c,S,s,X.frames(c,s,1))
    u=time.time()+55
    while time.time()<u:
        q=time.time();lead.fast(bot,c,S,sec);print('прохід',round(time.time()-q,1),flush=True);time.sleep(8)
print('ПОВІДОМЛЕННЯ');[print('MSG',x) for x in log]
