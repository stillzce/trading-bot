
import pandas as pd,sdz2
from multiprocessing import Pool
def f(a): sdz2.PER=a[1];r=sdz2.one(('long',a[0]));return [dict(x,per=a[2]) for x in r[2]]
if __name__=='__main__':
    O=('2014-01-01','2022-01-01');N=('2021-09-01','2027');J=[(s,O,'old') for s in('US30','UK100','US2000','FRA40','EU50','AUS200','US500','NAS100','GER40','JP225')]+[(s,N,'new') for s in('US2000','FRA40','EU50','AUS200')]
    with Pool(2,maxtasksperchild=1) as p: L=[x for r in p.imap_unordered(f,J) for x in r]
    pd.DataFrame(L).to_pickle('sd3.pkl')
