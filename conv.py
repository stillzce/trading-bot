import pandas as pd,numpy as np
q=pd.read_parquet('data/daily.parquet');s,u=pd.factorize(q.s);g=q.groupby('s').g.first().reindex(u)
np.savez_compressed('data/daily.npz',i=s.astype('int16'),n=np.array(list(u),dtype='U12'),g=np.array(list(g),dtype='U16'),t=q.t.values.astype('datetime64[D]').astype('int32'),**{c:q[c].values.astype('float32') for c in 'ohlc'});print('ГОТОВО',len(q))
