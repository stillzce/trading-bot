from cos import *
d=pd.read_pickle('cos2.pkl');d=d[d.t0<pd.Timestamp('2022-01-01').timestamp()];cut=pd.Timestamp('2018-01-01').timestamp();old=d.t0<cut
def s1(x,c):
    v=x[c].values
    if len(v)<40: return f'n{len(v):5d} —                 '
    w=pd.Series(v).groupby(x.t0.values//604800).sum();return f"n{len(v):5d} {v.mean():+.2f} PF{v[v>0].sum()/-v[v<0].sum():.2f} t{v.sum()/np.sqrt((w**2).sum()):+.1f}"
def line(n,m,c='x5'): print(f'{n:34s}',' | '.join(f"{g}{'↑' if sd>0 else '↓'} {s1(d[m&(d.g==g)&(d.sd==sd)&old],c)} / {s1(d[m&(d.g==g)&(d.sd==sd)&~old],c)}" for g,sd in(('idx',1),('com',1),('com',-1),('cry',1))))
a=d.sw=='вузький';T=pd.Series(True,d.index)
for sw in d.sw.unique():
    for x in('x16','x2','x5'): line(f'{sw} стоп, вихід {x}',d.sw==sw,x)
print();sw='вузький'
for nm,m in {'пробій 16г':d.big==1,'пробій 2д':d.big==2,'пробій 5д':d.big==3,'немає живої':d.num==0,'жива в мінусі':(d.num>0)&(d.live<=0),'жива 0–2R':(d.live>0)&(d.live<2),'жива 2–5R':(d.live>=2)&(d.live<5),'жива 5R+':d.live>=5,'ширина <0.4':d.br<.4,'ширина 0.4–0.8':d.br.between(.4,.8),'ширина >0.8':d.br>.8,'діапазон 16г вузький':d.sq<.7,'діапазон 16г широкий':d.sq>1.3,'діапазон 5д вузький':d.sq5<2,'діапазон 5д широкий':d.sq5>3.5,'волат. падає':d.va<.9,'волат. росте':d.va>1.1,'дохідна свічка велика':d.bar>2,'мала':d.bar<1,'вище 100д далеко':d.x9600>5,'нижче 100д':d.x9600<0,'розтягнуто від 5д':d.x480>1.5,'не розтягнуто':d.x480<.7,'Азія 0–8':d.ny<8,'Європа 9–15':d.ny.between(9,15),'США 16–22':d.ny.between(16,22),'витрати<.05':d.cost<.05,'витрати>.08':d.cost>.08}.items(): line(nm,a&m)
