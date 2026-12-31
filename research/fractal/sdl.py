import pandas as pd,sdz
from multiprocessing import Pool
if __name__=='__main__':
    L=pd.read_pickle('sdz_part.pkl')
    with Pool(2,maxtasksperchild=1) as p:
        for m,s,o,t in p.imap_unordered(sdz.one,[('long',s) for s in sdz.LONG]): L+=o;print(m,s,len(o),t,end=' · ',flush=True)
    pd.DataFrame(L).to_pickle('sdz.pkl')
