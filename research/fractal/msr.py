import pickle,numpy as np,pandas as pd
pf=lambda x:x[x>0].sum()/max(-x[x<0].sum(),1e-9)
D={m:pickle.load(open(f'msev_{m}.pkl','rb')) for m in('dec','aut')};C=[c for c in D['dec'][1] if isinstance(c,str)]
def grp(M): return {'перші':(M.core==1)&~M.knife,'добори':(M.core==0)&(M.lp>=0),'сироти':(M.core==0)&(M.lp<0)}
def t(y,M):
    d=(M.u//86400).values;g=pd.Series(y).groupby(d).sum();return y.sum()/np.sqrt((g**2).sum())
if __name__=='__main__':
    for g in('перші','добори','сироти'):
        R=[]
        for c in C:
            r=[c]
            for m in('dec','aut'): M,Y=D[m];cc=c if c in Y else c.replace("розворот S30","розворот M1");a=grp(M)[g].values;y=Y[cc].values[a];r+=[len(y),y.mean(),pf(y),(y>0).mean(),t(y,M[a])]
            R.append(r)
        R=pd.DataFrame(R,columns='план n R PF WR t n2 R2 PF2 WR2 t2'.split());print('\n#####',g,R.n[0],R.n2[0]);pd.set_option('display.width',250,'display.max_colwidth',80)
        print('кращі грудень\n',R.sort_values('R',ascending=False).head(14).round(2).to_string(index=False));print('кращі осінь\n',R.sort_values('R2',ascending=False).head(10).round(2).to_string(index=False));print('кореляція планів грудень-осінь',round(R.R.corr(R.R2),2));print(R[R['план'].str.startswith('База: S30')].round(2).to_string(index=False))
