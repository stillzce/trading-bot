import sys,os;sys.path.insert(0,'/home/claude/w');os.chdir('/home/claude/w')
import numpy as np,pandas as pd
s,y=sys.argv[1],int(sys.argv[2])
if sys.argv[3]=='his':
    import his;q=his.load(('flow',s));q=q[(q.now>=f'{y}-01-03')&(q.now<f'{y+1}-01-01')].reset_index(drop=True);q.to_pickle('his.pkl');print('сетапів',len(q))
else:
    import fp;r=fp.one(s);os.makedirs('/home/claude/rf2/fpc',exist_ok=True);c=r.select_dtypes('float64').columns.difference(['e','sl','R']);r[c]=r[c].astype('float32');np.savez_compressed(f'/home/claude/rf2/fpc/{s}_{y}.npz',cols=np.array(list(r.columns)),now=r.now.values.astype('datetime64[s]').astype('int64'),x=r.drop(columns=['now','s']).astype(float).values,xc=np.array([c for c in r.columns if c not in('now','s')]))
    print('ГОТОВО',s,y,len(r))
