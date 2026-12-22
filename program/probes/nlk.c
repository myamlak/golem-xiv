// E(b) = -3/4 sum_ij wn_i wn_j / (g g' (g+g')), g = w0 R^2 + b*kap
void nl(int n,const double*x,const double*y,const double*z,const double*w0,const double*k,const double*wn,int nb,const double*b,double*E){
 for(int q=0;q<nb;q++)E[q]=0;
 for(int i=0;i<n;i++) for(int q=0;q<nb;q++){ double s=0,bi=b[q]*k[i],bq=b[q],xi=x[i],yi=y[i],zi=z[i],wi=w0[i];
  #pragma omp simd reduction(+:s)
  for(int j=0;j<i;j++){double dx=xi-x[j],dy=yi-y[j],dz=zi-z[j],R=dx*dx+dy*dy+dz*dz,g=wi*R+bi,h=w0[j]*R+bq*k[j]; s+=wn[j]/(g*h*(g+h));}
  E[q]+=-1.5*wn[i]*s-0.75*wn[i]*wn[i]/(2*bi*bi*bi);}}
