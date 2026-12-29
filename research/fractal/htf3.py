import re;exec(open('htf2.py').read().split("print('1)")[0])
q['g5']=q.r5
for m in(60,240):
    for tr in(True,False):
        z=q[(q.tr==tr)&(q.f<m)];A,B=z[z[f'n{m}_0']<=1],z[z[f'n{m}_0']>5];print(m,'пошук' if tr else 'ПЕРЕВ','без спреду: зона ≤1R %+.3f, чисто %+.3f'%(A.g5.mean(),B.g5.mean()),'різниця(зона−чисто) %+.3f t%.1f'%T(A,B,'g5'),'спред',round(A.cs.median(),3),round(B.cs.median(),3))
        z=z[z.cs<=.1];A,B=z[z[f'n{m}_0']<=1],z[z[f'n{m}_0']>5];print('   спред≤0.1: зона',len(A),'%+.3f'%A.n5.mean(),'чисто',len(B),'%+.3f'%B.n5.mean(),'різн %+.3f t%.1f'%T(A,B,'n5'))
print('товщина старшої зони попереду ≤1R (у R)')
z=q[(q.d0<=1)].copy();z['th']=z.e0-z.d0
for a,b in((0,.3),(.3,1),(1,2),(2,99)):
    print(a,b,[(('пошук' if tr else 'ПЕРЕВ'),len(x),f'≥1R {x.w1.mean():.1%} ≥5R {(x.peak>=5).mean():.1%} без спр {x.g5.mean():+.3f}') for tr in(True,False) for x in[z[(z.tr==tr)&(z.th>a)&(z.th<=b)]]])
print('свіжа / торкнута / половина / заповнена зона')
u=np.stack([np.where(q.f<m,q[f'u{m}_0'],-1) for m in TF],1)[np.arange(len(q)),q.k0];
for v,n in((0,'не торкана'),(1,'торкнута'),(2,'за половину'),(3,'повний фулфіл без закриття')): print(n,[(len(x),f'≥1R {x.w1.mean():.1%} 5R без спр {x.g5.mean():+.3f}') for tr in(True,False) for x in[q[(q.d0<=1)&(u==v)&(q.tr==tr)]]])
