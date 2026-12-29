// zones: b born idx, e death idx (M1), lo near edge, hi far edge (signed price). Для кожного сетапу: скільки живих із lo у [p,p+w), відстань до найближчої
void death(long nz,long n,const long*kb,const double*hi,const double*c,long H,long*kd){for(long i=0;i<nz;i++){long j=kb[i]+1,m=j+H<n?j+H:n;for(;j<m;j++)if(c[j]>hi[i])break;kd[i]=j;}}
void cnt(long ns,long nz,const long*t,const double*p,const double*w,const long*b,const long*e,const double*lo,const double*hi,long back,double*num,double*nr){
 long k=0;for(long s=0;s<ns;s++){while(k<nz&&b[k]<=t[s])k++;num[s]=0;nr[s]=20*w[s];for(long i=k-1;i>=0&&b[i]>t[s]-back;i--){if(e[i]<=t[s]||hi[i]<=p[s])continue;double d=lo[i]-p[s];if(d<0)d=0;if(d<w[s])num[s]++;if(d<nr[s])nr[s]=d;}nr[s]/=w[s];}}
