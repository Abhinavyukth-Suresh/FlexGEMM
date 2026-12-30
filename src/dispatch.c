#include "flexgemm.h"
#include <stdint.h>
#include <string.h>
typedef void product(size_t,size_t,size_t,const double *,const double *,
                     double *,size_t,size_t,size_t);
extern product fg_portable;
#ifdef FG_X86
extern product fg_avx2,fg_avx512;
#elif defined(FG_ARM)
extern product fg_neon;
#endif

static product *choose(const char **name){
#ifdef FG_X86
#ifndef FG_NO512
    if(__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2") &&
       __builtin_cpu_supports("fma")){
        *name="avx512"; return fg_avx512;
    }
#endif
    if(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")){
        *name="avx2"; return fg_avx2;
    }
#elif defined(FG_ARM)
    *name="neon"; return fg_neon;
#endif
    *name="portable"; return fg_portable;
}
const char *fg_backend(void){
    const char *name;
    choose(&name);
    return name;
}
static int valid(size_t rows,size_t cols,size_t stride){
    size_t max=PTRDIFF_MAX/sizeof(double);
    return stride>=cols && cols<=max && rows-1<=(max-cols)/stride;
}
int fg_dgemm(size_t m,size_t k,size_t n,const double *a,const double *b,
             double *c,size_t lda,size_t ldb,size_t ldc,int accumulate){
    if(accumulate!=0 && accumulate!=1) return -1;
    if(!m || !n) return 0;
    if(!c || !valid(m,n,ldc)) return -1;
    if(k && (!a || !b || !valid(m,k,lda) || !valid(k,n,ldb))) return -1;
    if(!accumulate)
        for(size_t i=0;i<m;i++) memset(c+i*ldc,0,n*sizeof(double));
    if(k){
        const char *name;
        choose(&name)(m,k,n,a,b,c,lda,ldb,ldc);
    }
    return 0;
}
