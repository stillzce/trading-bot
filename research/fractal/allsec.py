# КОЖНА секунда від S5 до S120: коли кожен ТФ показав розворот; вихід за ЧАСТКОЮ ТФ, що підтвердили
import sys,pickle,numpy as np,pandas as pd
import lad as LD
from lad import load,Q
from multiprocessing import Pool
TF=[5,7,10,12,15,17]+list(range(20,61,1))+list(range(63,121,3))+[150,180,240,300]
LD.SEC=TF
def one(s):
    r,o=LD.one((s,'s1'));return [(x[0],x[1],x[2],x[3],x[4],x[5],{k:v for k,v in x[6].items() if k[0]=='F'},x[7]) for x in o]
if __name__=='__main__':
    with Pool(2) as p: r=p.map(one,Q.s.unique(),chunksize=1)
    pickle.dump([x for o in r for x in o],open('allsec.pkl','wb'),protocol=4)
