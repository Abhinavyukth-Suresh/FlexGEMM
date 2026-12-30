#ifndef FLEXGEMM_H
#define FLEXGEMM_H
#include <stddef.h>
#ifdef _WIN32
#ifdef FG_BUILD
#define FG_API __declspec(dllexport)
#else
#define FG_API __declspec(dllimport)
#endif
#else
#define FG_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
/* Row major A[m,k], B[k,n], C[m,n]. Strides are in doubles.
   C must not overlap either input. accumulate=0 overwrites, 1 adds.
   Returns 0 on success, -1 on invalid dimensions/pointers/flag.
   The caller is responsible for backing storage. */
FG_API int fg_dgemm(size_t m,size_t k,size_t n,const double *a,const double *b,
                    double *c,size_t lda,size_t ldb,size_t ldc,int accumulate);
FG_API const char *fg_backend(void);
#ifdef __cplusplus
}
#endif
#endif
