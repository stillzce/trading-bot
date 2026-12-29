#include <stdlib.h>
// зони проти лонга (ціни вже зі знаком): lo=ближній край, hi=дальній. h5: максимуми M5. Повертає час (індекс M5) дотику, половини, повного заповнення
void ev(long nz,long n,const long*b,const long*e,const double*lo,const double*hi,const double*h,long*t1,long*t2,long*t3){
 for(long i=0;i<nz;i++){double m=(lo[i]+hi[i])/2;t1[i]=t2[i]=t3[i]=n+1;for(long j=b[i];j<e[i]&&j<n;j++){if(h[j]>=lo[i]&&t1[i]>n)t1[i]=j+1;if(h[j]>=m&&t2[i]>n)t2[i]=j+1;if(h[j]>=hi[i]){t3[i]=j+1;break;}}}}
// для сетапу: найближча жива зона з ближнім краєм не нижче входу або вхід усередині. mode 0: до закриття тілом, 1: до повного фулфілу, 2: до половини, 3: до дотику
void near(long ns,long nz,const long*t,const double*p,const long*b,const long*e,const double*lo,const double*hi,const long*t1,const long*t2,const long*t3,int mode,long back,double*dn,double*df,double*st){
 long k=0;for(long s=0;s<ns;s++){while(k<nz&&b[k]<=t[s])k++;dn[s]=df[s]=1e18;st[s]=-1;
  for(long i=k-1;i>=0&&b[i]>t[s]-back;i--){if(e[i]<=t[s]||hi[i]<=p[s])continue;if(mode==1&&t3[i]<=t[s])continue;if(mode==2&&t2[i]<=t[s])continue;if(mode==3&&t1[i]<=t[s])continue;
   double d=lo[i]-p[s];if(d<0)d=0;if(d<dn[s]||(d==dn[s]&&hi[i]-p[s]>df[s])){dn[s]=d;df[s]=hi[i]-p[s];st[s]=t3[i]<=t[s]?3:t2[i]<=t[s]?2:t1[i]<=t[s]?1:0;}}}}
