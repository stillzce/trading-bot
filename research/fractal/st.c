// структура на закритих свічках: свінг = фрактал n; злам — закриття тілом за останнім підтвердженим свінгом
void st(long N,int n,const double*h,const double*l,const double*c,double*dir,double*kind,double*seq,double*SH,double*SL,double*PH,double*PL,double*age,double*org){
 double sh=0,sl=0,ph=0,pl=0,d=0,k=0,q=0,o=0;int uh=0,ul=0;long a=0;
 for(long i=0;i<N;i++){long j=i-n;if(j>=n){int H=1,L=1;for(long x=j-n;x<=i;x++){if(x==j)continue;if(h[x]>h[j]||(h[x]==h[j]&&x<j))H=0;if(l[x]<l[j]||(l[x]==l[j]&&x<j))L=0;}
   if(H){ph=sh;sh=h[j];uh=1;}if(L){pl=sl;sl=l[j];ul=1;}}
  if(uh&&sh>0&&c[i]>sh){k=d<0?2:1;q=d>0?q+1:1;d=1;uh=0;a=i;o=sl;}else if(ul&&sl>0&&c[i]<sl){k=d>0?2:1;q=d<0?q+1:1;d=-1;ul=0;a=i;o=sh;}
  dir[i]=d;kind[i]=k;seq[i]=q;SH[i]=sh;SL[i]=sl;PH[i]=ph;PL[i]=pl;age[i]=i-a;org[i]=o;}}
