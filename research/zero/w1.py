from wtb import *
cf=[]
nm={4:'H4',12:'H12',24:'D1',168:'W1',1:'H1'}
for q in(1,4,12,24,168):
    for kd in('exit','fvg'):
        for sd in(1,-1): cf.append(dict(n=f"{nm[q]} {'дно' if sd>0 else 'вершина'} {'вихід із зони' if kd=='exit' else 'закриття за FVG'}",tf=q,kind=kd,side=(sd,),H=24*250))
d=run(cf);d=d[d.y<2022];table(d)
