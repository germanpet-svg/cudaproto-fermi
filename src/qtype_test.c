/*
 * CUDAPROTO
 * Copyright 2026 German Peña (germanpet)
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mycuda.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned short f2h(float f) {
    unsigned b; int e; memcpy(&b, &f, 4);
    e = (int)((b >> 23) & 255) - 127 + 15;
    if (e <= 0) return 0;
    if (e >= 31) return 0x7bff;
    return (unsigned short)(((b >> 31) << 15) | (e << 10) | ((b >> 13) & 1023));
}

static float h2f(unsigned short h) {
    unsigned e=(h>>10)&31,m=h&1023,bits; float v;
    if(!e) return 0;
    bits=((unsigned)(h>>15)<<31)|((e+112u)<<23)|(m<<13);
    memcpy(&v,&bits,4); return v;
}

static int check_q4_1(void) {
    int rows=576,cols=1536,nb=cols/32,r,b,j,bad=0;
    size_t n=(size_t)rows*nb;
    unsigned char* src=(unsigned char*)malloc(n*20);
    unsigned char* d=(unsigned char*)malloc(n*2),*m=(unsigned char*)malloc(n*2),*q=(unsigned char*)malloc(n*16);
    float* x=(float*)malloc((size_t)cols*4),*y=(float*)malloc((size_t)rows*4);
    void *dd=NULL,*dm=NULL,*dq=NULL,*dx=NULL,*dy=NULL;
    mcError_t e;
    for(j=0;j<cols;j++) x[j]=(float)(j%17)/19;
    for(b=0;(size_t)b<n;b++) {
        unsigned short dh=f2h(0.01f+(float)(b%13)*0.001f),mh=f2h(-0.02f+(float)(b%7)*0.002f);
        src[20*b]=dh&255;src[20*b+1]=dh>>8;src[20*b+2]=mh&255;src[20*b+3]=mh>>8;
        for(j=0;j<16;j++) src[20*b+4+j]=(unsigned char)((j*7+b)%16)|(((j*11+b)%16)<<4);
    }
    mcRepackQ4_1(src,n,d,m,q);
    e=mcMalloc(&dd,n*2); if(!e)e=mcMalloc(&dm,n*2); if(!e)e=mcMalloc(&dq,n*16);
    if(!e)e=mcMalloc(&dx,(size_t)cols*4);
    if(!e)e=mcMalloc(&dy,(size_t)rows*4);
    if(!e)e=mcMemcpyHostToDevice(dd,d,n*2);
    if(!e)e=mcMemcpyHostToDevice(dm,m,n*2);
    if(!e)e=mcMemcpyHostToDevice(dq,q,n*16);
    if(!e)e=mcMemcpyHostToDevice(dx,x,(size_t)cols*4);
    if(!e)e=mcGemvQ4_1F32(dq,dd,dm,dx,dy,rows,cols);
    if(!e)e=mcSynchronize();
    if(!e)e=mcMemcpyDeviceToHost(y,dy,(size_t)rows*4);
    if(e) { fprintf(stderr,"q4_1 error %d\n",(int)e); return 1; }
    for(r=0;r<rows;r++) {
        double ref=0;
        for(b=0;b<nb;b++) {
            unsigned char* p=src+(size_t)r*nb*20+b*20;
            float scale=h2f((unsigned short)(p[0]|p[1]<<8)),mn=h2f((unsigned short)(p[2]|p[3]<<8));
            double s=0,xsum=0;
            for(j=0;j<16;j++) {
                s+=(double)(p[4+j]&15)*x[b*32+j];
                s+=(double)(p[4+j]>>4)*x[b*32+16+j];
            }
            for(j=0;j<32;j++) xsum+=x[b*32+j];
            ref+=scale*s+mn*xsum;
        }
        if(fabs(ref-y[r])/(fabs(ref)+1)>1e-3) { bad++; break; }
    }
    mcFree(dd);mcFree(dm);mcFree(dq);mcFree(dx);mcFree(dy);
    free(src);free(d);free(m);free(q);free(x);free(y);
    printf("q4_1 %s\n",bad?"FAIL":"OK");
    return bad;
}

static int check_q8_0(void) {
    int rows=512,cols=576,nb=cols/32,r,b,j,bad=0;
    size_t n=(size_t)rows*nb;
    unsigned char* src=(unsigned char*)malloc(n*34);
    unsigned char* d=(unsigned char*)malloc(n*2),*q=(unsigned char*)malloc(n*32);
    float* x=(float*)malloc((size_t)cols*4),*y=(float*)malloc((size_t)rows*4);
    void *dd=NULL,*dq=NULL,*dx=NULL,*dy=NULL;
    mcError_t e;
    for(j=0;j<cols;j++) x[j]=(float)(j%19)/23;
    for(b=0;(size_t)b<n;b++) {
        unsigned short dh=f2h(0.01f+(float)(b%11)*0.001f);
        src[34*b]=dh&255;src[34*b+1]=dh>>8;
        for(j=0;j<32;j++) src[34*b+2+j]=(unsigned char)((int)(j*5+b)%127-63);
    }
    mcRepackQ8_0(src,n,d,q);
    e=mcMalloc(&dd,n*2);if(!e)e=mcMalloc(&dq,n*32);if(!e)e=mcMalloc(&dx,(size_t)cols*4);
    if(!e)e=mcMalloc(&dy,(size_t)rows*4);
    if(!e)e=mcMemcpyHostToDevice(dd,d,n*2);
    if(!e)e=mcMemcpyHostToDevice(dq,q,n*32);
    if(!e)e=mcMemcpyHostToDevice(dx,x,(size_t)cols*4);
    if(!e)e=mcGemvQ8_0F32(dq,dd,dx,dy,rows,cols);
    if(!e)e=mcSynchronize();
    if(!e)e=mcMemcpyDeviceToHost(y,dy,(size_t)rows*4);
    if(e) { fprintf(stderr,"q8_0 error %d\n",(int)e); return 1; }
    for(r=0;r<rows;r++) {
        double ref=0;
        for(b=0;b<nb;b++) {
            unsigned char* p=src+(size_t)r*nb*34+b*34;
            float scale=h2f((unsigned short)(p[0]|p[1]<<8));
            double s=0;
            for(j=0;j<32;j++) s+=(double)(int8_t)p[2+j]*x[b*32+j];
            ref+=scale*s;
        }
        if(fabs(ref-y[r])/(fabs(ref)+1)>1e-3) { bad++; break; }
    }
    mcFree(dd);mcFree(dq);mcFree(dx);mcFree(dy);
    free(src);free(d);free(q);free(x);free(y);
    printf("q8_0 %s\n",bad?"FAIL":"OK");
    return bad;
}

int main(void) {
    mcInit();
    return check_q4_1()||check_q8_0();
}
