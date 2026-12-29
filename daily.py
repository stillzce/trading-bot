import yfinance as yf,pandas as pd,numpy as np,time,os
G={'акції США':'AAPL MSFT IBM GE KO PEP PG JNJ MRK PFE ABT LLY UNH CVX XOM COP SLB HAL OXY JPM BAC C WFC GS MS AXP USB PNC BK MMM CAT DE HON BA LMT RTX NOC GD UPS FDX UNP CSX NSC WMT TGT COST HD LOW MCD SBUX NKE DIS CMCSA T VZ INTC AMD TXN QCOM AMAT MU ORCL CSCO ADBE CRM NVDA AMZN GOOGL META NFLX TSLA F GM AAL DAL LUV CCL M KSS GPS X CLF AA FCX NEM NUE DOW DD IP WY SO DUK NEE AEP EXC D MO PM CL KMB GIS K CPB HSY SYY KR WBA CVS MCK BMY AMGN GILD BIIB MDT SYK BSX TMO DHR EBAY EA HPQ XRX KODK GME BB NOK'.split(),
'фонди':'EEM EWZ EWW EWA EWC EWG EWU EWJ EWY EWT EWH EWS FXI INDA EZA TUR XLE XLF XLK XLV XLU XLP XLY XLI XLB XBI SMH KRE XHB XRT XME GDX ITB IYR TLT IEF SHY LQD HYG AGG TIP UNG DBA DBC USO VNQ IBB'.split(),
'валютні кроси':[x+'=X' for x in 'EURGBP EURJPY GBPJPY AUDJPY NZDJPY CADJPY CHFJPY EURCHF GBPCHF EURAUD EURCAD EURNZD GBPAUD GBPCAD GBPNZD AUDCAD AUDNZD AUDCHF USDCAD USDCHF USDSEK USDNOK USDMXN USDZAR USDTRY USDPLN USDSGD'.split()],
'товари':[x+'=F' for x in 'ZC ZW ZS ZL ZM KC SB CC CT OJ LE HE GF NG RB HO PL PA ZN ZB ZF 6S 6M'.split()],
'крипта':[x+'-USD' for x in 'LTC XRP ADA DOGE BNB LINK DOT TRX XLM BCH ETC XMR DASH NEO ZEC EOS ATOM SOL AVAX UNI'.split()]}
R=[]
for g,L in G.items():
    for i in range(0,len(L),20):
        for a in range(4):
            try: d=yf.download(L[i:i+20],start='1990-01-01',end='2026-12-29',auto_adjust=True,group_by='ticker',progress=False,threads=True);break
            except Exception as e: print(e);time.sleep(15)
        for s in L[i:i+20]:
            try: x=d[s][['Open','High','Low','Close']].dropna()
            except Exception: continue
            if len(x)<700: print('мало',s,len(x));continue
            x=x.set_axis(list('ohlc'),axis=1).astype('float32').reset_index(names='t');x.insert(0,'s',s);x.insert(0,'g',g);R.append(x)
        time.sleep(3)
q=pd.concat(R);os.makedirs('data',exist_ok=True);q.to_parquet('data/daily.parquet',compression='zstd');print('ГОТОВО',q.groupby('g').s.nunique().to_dict(),len(q),q.t.min(),q.t.max())
