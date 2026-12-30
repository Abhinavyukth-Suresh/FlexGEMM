#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "flexgemm.h"
#include <cblas.h>
#ifdef _WIN32
#include <windows.h>
static double now(void){
    LARGE_INTEGER t,f;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart/f.QuadPart;
}
#else
#include <time.h>
static double now(void){
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+t.tv_nsec*1e-9;
}
#endif
static double *matrix(size_t rows,size_t cols){
    static uint32_t seed=17;
    double *x=malloc((rows*cols+1)*sizeof(double));
    if(!x) exit(2);
    /* Signed dyadic fractions give exact sums for these test sizes. */
    for(size_t i=0;i<rows*cols;i++){
        seed=1664525u*seed+1013904223u;
        x[i]=((int)(seed>>22)-512)/512.;
    }
    return x;
}
static void check(double *c,double *d,size_t count){
    for(size_t i=0;i<count;i++) if(c[i]!=d[i]){
        fprintf(stderr,"Mismatch at %zu: %.17g vs %.17g\n",i,c[i],d[i]);
        exit(1);
    }
}
static void trial(int m,int k,int n,int pad,int reps){
    int la=k+pad,lb=n+2*pad,lc=n+3*pad;
    double *a=matrix(m,la),*b=matrix(k,lb),*c=matrix(m,lc),*d=matrix(m,lc);
    size_t count=(size_t)m*lc;
    memcpy(d,c,count*sizeof(double));
    double times[2][31];
    for(int r=0;r<=reps;r++){
        for(int s=0;s<2;s++){
            int which=s^(r&1);
            double start=now();
            if(which) cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,
                                  m,n,k,1.,a,la,b,lb,0.,d,lc);
            else if(fg_dgemm(m,k,n,a,b,c,la,lb,lc,0)) exit(3);
            double dt=now()-start;
            if(r){
                int pos=r-1;
                while(pos && times[which][pos-1]>dt){
                    times[which][pos]=times[which][pos-1];
                    --pos;
                }
                times[which][pos]=dt;
            }
        }
        check(c,d,count);
    }
    double x=times[0][reps/2],y=times[1][reps/2],g=2e-9*m*n*k;
    printf("%d,%d,%d,%.6f,%.6f,%.2f,%.2f,%.3f\n",m,k,n,x*1e3,y*1e3,g/x,g/y,y/x);
    free(a); free(b); free(c); free(d);
}
int main(void){
    openblas_set_num_threads(1);
    fprintf(stderr,"%s vs %s %s threads=%d\n",fg_backend(),openblas_get_config(),
            openblas_get_corename(),openblas_get_num_threads());
    if(openblas_get_num_threads()!=1) return 4;
    puts("m,k,n,flex_ms,openblas_ms,flex_gflops,openblas_gflops,speedup");
    trial(48,48,48,0,31);
    trial(73,115,91,0,31);
    trial(127,255,63,0,31);
    trial(257,513,509,0,11);
    trial(2049,257,129,0,11);
    trial(129,257,2049,0,11);
    trial(1000,777,513,0,11);
    trial(2048,2048,2048,0,11);
    return 0;
}
