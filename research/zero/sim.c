// бар за баром: вхід на відкритті бару k+1, стоп, трейл ATR старшого ТФ, без цілі
#include <math.h>
#include <stdlib.h>
// sd: 1/-1; масиви вже помножені на sd. tr[k]= рівень трейлу для бару k (закриті дані). mode: ta — з якого R вмикати трейл; be — з якого R стоп у 0
int sim(int n,const double*o,const double*h,const double*l,const double*c,const double*tr,int m,const int*K,const double*SL,double ta,double be,int maxb,double T,int maxopen,double*ex,int*xi,double*pk){
  int*op=(int*)malloc(sizeof(int)*(maxopen>0?maxopen:1));int no=0;
  for(int i=0;i<maxopen;i++)op[i]=-1;
  for(int q=0;q<m;q++){int k=K[q]+1;ex[q]=NAN;xi[q]=-1;pk[q]=0;if(k>=n-1)continue;
    if(maxopen>0){int s=-1;for(int i=0;i<maxopen;i++)if(op[i]<k){s=i;break;}if(s<0)continue;no=s;}
    double e=o[k],R=e-SL[q];if(R<=0)continue;double S=SL[q],p=e;int j=k,end=k+maxb<n-1?k+maxb:n-1;double x=c[end];int xj=end;
    for(;j<=end;j++){
      if(l[j]<=S){x=o[j]<S&&j>k?o[j]:S;xj=j;break;}
      if(T>0&&h[j]>=e+T*R){x=e+T*R;xj=j;if(h[j]>p)p=h[j];break;}
      if(h[j]>p)p=h[j];
      double g=(p-e)/R;if(be>0&&g>=be&&S<e)S=e;
      if(ta>=0&&g>=ta&&tr[j]>S&&tr[j]<c[j])S=tr[j];
      else if(ta>=0&&g>=ta&&tr[j]>S&&tr[j]>=c[j]){x=c[j];xj=j;break;}
    }
    ex[q]=x;xi[q]=xj;pk[q]=(p-e)/R;if(maxopen>0)op[no]=xj;}
  free(op);return 0;}
