import json,glob,numpy as np,pandas as pd,sys
td,rnd,bh=[],[],[]
for f in glob.glob('/home/claude/logs7/*.txt'):
    for l in open(f,encoding='utf8',errors='ignore'):
        for tag,lst in (('TD {',td),('RND {',rnd),('BH {',bh)):
            i=l.find(tag)
            if i>=0: lst.append(json.loads(l[i+len(tag)-1:]))
td=pd.DataFrame(td).drop_duplicates(); rnd=pd.DataFrame(rnd).drop_duplicates(); bh=pd.DataFrame(bh).drop_duplicates()
pd.set_option('display.width',200)
print(rnd.to_string(index=False)); print(bh.to_string(index=False))
OKX=sys.argv[1].split(',')
cfg=sys.argv[2] if len(sys.argv)>2 else 'd1.5|s5|h50'
t=td[(td.cfg==cfg)&td.sym.isin(OKX)]
yrs=(pd.to_datetime(t.t).max()-pd.to_datetime(t.t).min()).days/365.25
per_year=len(t)/yrs; K=len(OKX)
r=t.ret.to_numpy()
rr=rnd[(rnd.cfg==cfg)&rnd.sym.isin(OKX)]
edge=((rr.sig_avg-rr.rnd_avg)*rr.n).sum()/rr.n.sum()/100
print(f'\ntrades {len(t)} over {yrs:.1f}y = {per_year:.1f}/y; avg {r.mean()*100:.2f}%; edge over random {edge*100:.2f}% per trade')
rng=np.random.default_rng(1)
def mc(shift,years=10,S=10000):
    nt=int(round(per_year*years))
    out=[];dds=[];y1=[];lossyr=[]
    for _ in range(S):
        x=rng.choice(r,nt)-shift
        eq=np.cumprod(1+x/K)
        pk=np.maximum.accumulate(np.r_[1,eq]); dd=(np.r_[1,eq]/pk-1).min()
        out.append(eq[-1]); dds.append(dd)
        k=int(round(per_year))
        yy=[np.prod(1+x[i*k:(i+1)*k]/K)-1 for i in range(years)]
        y1.append(np.median(yy)); lossyr.append(np.mean(np.array(yy)<0))
    out=np.array(out);dds=np.array(dds)
    return dict(y_med=np.median(y1)*100,tenx=np.median(out),ten_p5=np.percentile(out,5),dd_med=np.median(dds)*100,dd_p5=np.percentile(dds,5)*100,loss_years=np.mean(lossyr)*100)
for name,s in (('backtest',0),('edge half',edge/2),('no edge (random)',edge)):
    print(name,{k:round(v,2) for k,v in mc(s).items()})
