"""Дослідження: останні секунди й хвилини XAUUSD для розбору сигналу #147. До бота не під'єднано."""
import json,time,sys,requests,pandas as pd
S=requests.Session();S.headers.update({"User-Agent":"Mozilla/5.0","Referer":"https://freeserv.dukascopy.com/2.0/?path=chart/index"})
sym,ins=sys.argv[1],sys.argv[2]
for iv,n in(("10SEC",4),("1MIN",8)):
    for side in("B","A"):
        out={};t=int(time.time()*1000)
        for _ in range(n if side=="B" else 2):
            for k in range(6):
                try:
                    r=S.get("https://freeserv.dukascopy.com/2.0/index.php",timeout=25,params={"path":"chart/json3","splits":"true","stocks":"true","time_direction":"P","jsonp":"_c","last_update":t,"offer_side":side,"interval":iv,"instrument":ins,"limit":1000});x=r.text;j=json.loads(x[x.index("["):x.rindex("]")+1]);break
                except Exception as e: print(iv,e);j=[];time.sleep(2*k+2)
            if not j: break
            for y in j: out[y[0]]=y[1:5]
            t=min(out);time.sleep(1.2)
        d=pd.DataFrame.from_dict(out,orient="index",columns=list("ohlc")).sort_index();d.to_csv(f"data/now_{sym}_{iv}_{side}.csv",index_label="t");print(iv,side,len(d),pd.to_datetime(d.index[[0,-1]],unit="ms"))
