
/*
 * CUDAPROTO
 * Copyright 2026 German Peña (germanpet)
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mycuda.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
static void show(const char *name,mcRoute r,mcError_t e,const mcProfile*p) {
 printf("%-10s route=%d status=%d backend=%s H2D=%.3f kernel=%.3f D2H=%.3f total=%.3f ms\n",
 name,(int)r,(int)e,p->used_gpu?"GPU":"CPU",p->h2d_ms,p->kernel_ms,p->d2h_ms,p->total_ms);
}
int main(int argc,char**argv) {
 int n=argc>1?atoi(argv[1]):1024, i, r, bad=0;
 size_t count,bytes; float *a,*b,*c,*ref; mcProfile p; mcError_t e;
 mcDeviceInfo info;
 if(n<1||n>4096) {fprintf(stderr,"N must be 1..4096\n");return 1;}
 count=(size_t)n*n; bytes=count*sizeof(float);
 a=malloc(bytes); b=malloc(bytes); c=malloc(bytes); ref=malloc(bytes);
 if(!a||!b||!c||!ref) {free(a);free(b);free(c);free(ref);return 1;}
 for(i=0;i<(int)count;i++){a[i]=(i%11)*0.1f;b[i]=(i%13)*0.1f;}
 mcInit(); mcGetDeviceInfo(&info);
 printf("%s\n%s\n%s\n",mcGetBackendName(),mcGetInitMessage(),mcGetKernelReport());
 if(info.gpu_active &&
    (mcGetAutoRoute(MC_OP_VEC_ADD,0)!=MC_ROUTE_CPU ||
     mcGetAutoRoute(MC_OP_VEC_ADD,1)!=MC_ROUTE_GPU ||
     mcGetAutoRoute(MC_OP_MATMUL,0)!=MC_ROUTE_GPU)) bad++;
 for(r=0;r<=2;r++){
   memset(&p,0,sizeof(p));
   e=mcHostVecAddF32(a,b,c,(int)count,(mcRoute)r,&p);show("vec_add",(mcRoute)r,e,&p);
   if(!e) for(i=0;i<(int)count;i++) if(fabsf(c[i]-(a[i]+b[i]))>1e-5f){bad++;break;}
   memcpy(c,b,bytes);
   e=mcHostSaxpyF32((int)count,2.5f,a,c,(mcRoute)r,&p);show("saxpy",(mcRoute)r,e,&p);
   if(!e) for(i=0;i<(int)count;i++) if(fabsf(c[i]-(2.5f*a[i]+b[i]))>1e-4f){bad++;break;}
   e=mcHostReduceSumF32(a,(int)count,c,(mcRoute)r,&p);show("reduce",(mcRoute)r,e,&p);
   if(!e && !isfinite(c[0])) bad++;
   e=mcHostMatMulF32(a,b,c,n,(mcRoute)r,&p);show("matmul",(mcRoute)r,e,&p);
   if(!e && r==MC_ROUTE_CPU) memcpy(ref,c,bytes);
   if(!e && r==MC_ROUTE_GPU) for(i=0;i<(int)count;i++)
      if(fabsf(c[i]-ref[i])>0.001f*(1+fabsf(ref[i]))){bad++;break;}
 }
 /* AUTO uses GPU only after vec_add inputs were uploaded by a forced GPU call. */
 memset(&p,0,sizeof(p));
 e=mcHostVecAddF32(a,b,c,(int)count,MC_ROUTE_AUTO,&p);
 if(info.gpu_active) {
   if(e || !p.used_gpu || !p.resident_inputs || p.h2d_ms>0.001) bad++;
   printf("residency  auto=%s resident=%d h2d=%.3f ms\n",
          p.used_gpu?"GPU":"CPU",p.resident_inputs,p.h2d_ms);
   mcInvalidateHostResidency(a);
   memset(&p,0,sizeof(p));
   e=mcHostVecAddF32(a,b,c,(int)count,MC_ROUTE_AUTO,&p);
   if(e || p.used_gpu || p.resident_inputs) bad++;
   printf("residency invalidated=%s resident=%d\n",
          p.used_gpu?"GPU":"CPU",p.resident_inputs);
 } else {
   if(e || p.used_gpu || p.resident_inputs) bad++;
   printf("residency  CPU fallback\n");
 }
 mcShutdown();free(a);free(b);free(c);free(ref);return bad?2:0;
}
