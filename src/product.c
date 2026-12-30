/* Compile this translation unit once per ISA. Only dispatch.c exposes the ABI. */
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#if defined(FG_AVX512)
#include <immintrin.h>
#define PRODUCT fg_avx512
#define MR 12
#define NR 16
#define W 8
#define MC 2052
#define KC 256
#define NC 256
typedef __m512d vec;
#define LOAD _mm512_loadu_pd
#define STORE _mm512_storeu_pd
#define SPLAT _mm512_set1_pd
#define FMA _mm512_fmadd_pd
#elif defined(FG_AVX2)
#include <immintrin.h>
#define PRODUCT fg_avx2
#define MR 6
#define NR 8
#define W 4
#define MC 768
#define KC 192
#define NC 128
typedef __m256d vec;
#define LOAD _mm256_loadu_pd
#define STORE _mm256_storeu_pd
#define SPLAT _mm256_set1_pd
#define FMA _mm256_fmadd_pd
#elif defined(FG_NEON)
#include <arm_neon.h>
#define PRODUCT fg_neon
#define MR 8
#define NR 6
#define W 2
#define MC 768
#define KC 192
#define NC 126
typedef float64x2_t vec;
#define LOAD vld1q_f64
#define STORE vst1q_f64
#define SPLAT vdupq_n_f64
#define FMA(x,y,z) vfmaq_f64(z,x,y)
#else
#define PRODUCT fg_portable
#define MR 4
#define NR 4
#define W 1
#define MC 256
#define KC 128
#define NC 128
typedef double vec;
#define LOAD(p) (*(p))
#define STORE(p,x) (*(p)=(x))
#define SPLAT(x) (x)
#define FMA(x,y,z) ((x)*(y)+(z))
#endif
_Static_assert(NR%W==0 && MC%MR==0 && NC%NR==0,"invalid tile");
static inline size_t smaller(size_t a,size_t b){ return a<b?a:b; }
static inline size_t up(size_t a,size_t b){ return (a+b-1)/b*b; }

/* A packed as [row tile][depth][row], B as [column tile][depth][column]. */
static inline __attribute__((always_inline)) void kernel(size_t k,const double *restrict a,
                          const double *restrict b,double *restrict c,size_t ld,
                          size_t ar,size_t ap,size_t bp){
    vec sum[MR][NR/W];
    for(int i=0;i<MR;i++)
        for(int j=0;j<NR/W;j++) sum[i][j]=LOAD(c+i*ld+W*j);
    #pragma GCC unroll 2
    for(size_t p=0;p<k;p++){
        vec v[NR/W];
        for(int j=0;j<NR/W;j++) v[j]=LOAD(b+p*bp+W*j);
        #pragma GCC unroll 16
        for(int i=0;i<MR;i++){
            vec x=SPLAT(a[p*ap+i*ar]);
            for(int j=0;j<NR/W;j++) sum[i][j]=FMA(x,v[j],sum[i][j]);
        }
    }
    for(int i=0;i<MR;i++)
        for(int j=0;j<NR/W;j++) STORE(c+i*ld+W*j,sum[i][j]);
}

static void pack_a(size_t m,size_t k,const double *restrict a,size_t ld,double *restrict out){
    for(size_t i=0;i<m;i+=MR){
        size_t h=smaller(MR,m-i);
        if(h==MR){
            for(size_t p=0;p<k;p++,out+=MR)
                for(int r=0;r<MR;r++) out[r]=a[(i+r)*ld+p];
        }else{
            for(size_t p=0;p<k;p++,out+=MR){
                for(size_t r=0;r<h;r++) out[r]=a[(i+r)*ld+p];
                for(size_t r=h;r<MR;r++) out[r]=0;
            }
        }
    }
}

static void pack_b(size_t k,size_t n,const double *restrict b,size_t ld,double *restrict out){
    for(size_t t=0;t<k;t+=8)
        for(size_t j=0;j<n;j+=NR){
            size_t w=smaller(NR,n-j);
            for(size_t p=t;p<smaller(k,t+8);p++){
                double *dst=out+j*k+p*NR;
                if(w==NR) memcpy(dst,b+p*ld+j,NR*sizeof(double));
                else{
                    memcpy(dst,b+p*ld+j,w*sizeof(double));
                    memset(dst+w,0,(NR-w)*sizeof(double));
                }
            }
        }
}


static void direct(size_t m,size_t k,size_t n,const double *A,const double *B,
                   double *restrict C,size_t lda,size_t ldb,size_t ldc){
    for(size_t i=0;i<m;i++)
        for(size_t p=0;p<k;p++){
            double x=A[i*lda+p];
            for(size_t j=0;j<n;j++) C[i*ldc+j]+=x*B[p*ldb+j];
        }
}

void PRODUCT(size_t M,size_t K,size_t N,const double *A,const double *B,
             double *restrict C,size_t lda,size_t ldb,size_t ldc){
    if(M<MR || N<NR || K<8){
        direct(M,K,N,A,B,C,lda,ldb,ldc);
        return;
    }
    /* Bypass packing for small problems and finish both fringes directly. */
    if(M<=96 && N<=96 && K<=128){
        size_t rows=M-M%MR, cols=N-N%NR;
        for(size_t i=0;i<rows;i+=MR)
            for(size_t j=0;j<cols;j+=NR)
                kernel(K,A+i*lda,B+j,C+i*ldc+j,ldc,lda,1,ldb);
        if(cols<N) direct(rows,K,N-cols,A,B+cols,C+cols,lda,ldb,ldc);
        if(rows<M) direct(M-rows,K,N,A+rows*lda,B,C+rows*ldc,lda,ldb,ldc);
        return;
    }
    /* Absorb a short final depth panel instead of streaming C an extra time. */
    size_t blocks=K/KC;
    size_t cap=smaller(K,KC);
    if(blocks && K%KC && K%KC<=KC/8)
        cap=KC+up((K%KC+blocks-1)/blocks,8);
    /* Preserve 64-byte alignment without relying on platform-specific free(). */
    void *raw_a=malloc(up(smaller(M,MC),MR)*cap*sizeof(double)+63);
    void *raw_b=malloc(up(smaller(N,NC),NR)*cap*sizeof(double)+63);
    if(!raw_a || !raw_b){
        free(raw_a);
        free(raw_b);
        direct(M,K,N,A,B,C,lda,ldb,ldc);
        return;
    }
    double *a=(double*)(((uintptr_t)raw_a+63)&~(uintptr_t)63);
    double *b=(double*)(((uintptr_t)raw_b+63)&~(uintptr_t)63);
    for(size_t I=0;I<M;I+=MC){
        size_t mb=smaller(MC,M-I);
        for(size_t P=0;P<K;P+=cap){
            size_t kb=smaller(cap,K-P);
            pack_a(mb,kb,A+I*lda+P,lda,a);
            for(size_t J=0;J<N;J+=NC){
                size_t nb=smaller(NC,N-J);
                pack_b(kb,nb,B+P*ldb+J,ldb,b);
                for(size_t i=0;i<mb;i+=MR)
                    for(size_t j=0;j<nb;j+=NR){
                        double *c=C+(I+i)*ldc+J+j;
                        if(i+MR<=mb && j+NR<=nb)
                            kernel(kb,a+i*kb,b+j*kb,c,ldc,1,MR,NR);
                        else{
                            /* Only copy valid rows and columns at the boundaries. */
                            double tmp[MR*NR]={0};
                            size_t h=smaller(MR,mb-i),bytes=smaller(NR,nb-j)*sizeof(double);
                            for(size_t r=0;r<h;r++) memcpy(tmp+r*NR,c+r*ldc,bytes);
                            kernel(kb,a+i*kb,b+j*kb,tmp,NR,1,MR,NR);
                            for(size_t r=0;r<h;r++) memcpy(c+r*ldc,tmp+r*NR,bytes);
                        }
                    }
            }
        }
    }
    free(raw_b);
    free(raw_a);
}
