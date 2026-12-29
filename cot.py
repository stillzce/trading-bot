import requests,pandas as pd,time,json,io,zipfile
S=requests.Session();S.headers['User-Agent']='Mozilla/5.0'
C={'EUR':'099741','GBP':'096742','AUD':'232741','NZD':'112741','CAD':'090741','JPY':'097741','CHF':'092741','XAU':'088691','XAG':'084691','CL':'067651','NAS':'209742','SPX':'13874A'}
R=[]
for k,c in C.items():   # legacy futures only
    try:
        r=S.get('https://publicreporting.cftc.gov/resource/6dca-aqww.json',params={'$limit':5000,'$where':f"cftc_contract_market_code='{c}' and report_date_as_yyyy_mm_dd>'2006-01-01'",'$order':'report_date_as_yyyy_mm_dd'},timeout=90);d=pd.DataFrame(r.json())
        q=pd.DataFrame({'d':d.report_date_as_yyyy_mm_dd.str[:10],'oi':d.open_interest_all,'nl':d.noncomm_positions_long_all,'ns':d.noncomm_positions_short_all,'cl':d.comm_positions_long_all,'cs':d.comm_positions_short_all,'rl':d.nonrept_positions_long_all,'rs':d.nonrept_positions_short_all});q.insert(0,'s',k);R.append(q);print('COT',k,len(q),q.d.iloc[0],q.d.iloc[-1],flush=True)
    except Exception as e: print('COT',k,r.status_code,type(e).__name__,r.text[:150])
import os;os.makedirs('data',exist_ok=True);pd.concat(R).to_csv('data/cot.csv',index=False)
for u in ('https://freeserv.dukascopy.com/2.0/?path=sentiment_index/index','https://www.dukascopy.com/swiss/english/marketwatch/sentiment/','https://freeserv.dukascopy.com/2.0/index.php?path=sentiment_index/data','https://freeserv.dukascopy.com/2.0/index.php?path=chart/json3&instrument=EUR/USD&interval=SENTIMENT'):
    try:
        r=S.get(u,timeout=40,headers={'Referer':'https://freeserv.dukascopy.com/2.0/'});t=r.text;print('DUKA',r.status_code,len(t),u);import re
        print('   ',sorted(set(re.findall(r'[\w./?=&:-]*(?:sentiment|swfx|realtime)[\w./?=&:-]*',t,re.I)))[:25])
    except Exception as e: print('DUKA',u,e)
