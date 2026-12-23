// A stand-in for Apple's <Accelerate/Accelerate.h>, for a build without it
// (make PORTABLE=1; the default on Linux). It declares exactly what sel2metal
// calls: two CBLAS routines, seven LAPACK drivers by their Fortran names, and
// five vDSP vector routines, written out here as plain loops. The BLAS and
// LAPACK symbols come from whatever is linked: OpenBLAS and LAPACK on Linux,
// Accelerate itself on a Mac.
#pragma once
#include <cstddef>

typedef int __LAPACK_int;
typedef unsigned long vDSP_Length;
typedef long vDSP_Stride;

extern "C" {

enum CBLAS_ORDER { CblasRowMajor = 101, CblasColMajor = 102 };
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112, CblasConjTrans = 113 };

void cblas_dcopy(int n, const double* x, int incx, double* y, int incy);
void cblas_dgemm(enum CBLAS_ORDER order, enum CBLAS_TRANSPOSE ta, enum CBLAS_TRANSPOSE tb, int m,
                 int n, int k, double alpha, const double* a, int lda, const double* b, int ldb,
                 double beta, double* c, int ldc);

void dpotrf_(const char* uplo, const __LAPACK_int* n, double* a, const __LAPACK_int* lda,
             __LAPACK_int* info);
void dpotrs_(const char* uplo, const __LAPACK_int* n, const __LAPACK_int* nrhs, const double* a,
             const __LAPACK_int* lda, double* b, const __LAPACK_int* ldb, __LAPACK_int* info);
void dgesv_(const __LAPACK_int* n, const __LAPACK_int* nrhs, double* a, const __LAPACK_int* lda,
            __LAPACK_int* ipiv, double* b, const __LAPACK_int* ldb, __LAPACK_int* info);
void dsyev_(const char* jobz, const char* uplo, const __LAPACK_int* n, double* a,
            const __LAPACK_int* lda, double* w, double* work, const __LAPACK_int* lwork,
            __LAPACK_int* info);
void dgels_(const char* trans, const __LAPACK_int* m, const __LAPACK_int* n,
            const __LAPACK_int* nrhs, double* a, const __LAPACK_int* lda, double* b,
            const __LAPACK_int* ldb, double* work, const __LAPACK_int* lwork, __LAPACK_int* info);
void dgesvd_(const char* jobu, const char* jobvt, const __LAPACK_int* m, const __LAPACK_int* n,
             double* a, const __LAPACK_int* lda, double* s, double* u, const __LAPACK_int* ldu,
             double* vt, const __LAPACK_int* ldvt, double* work, const __LAPACK_int* lwork,
             __LAPACK_int* info);
void dgelsd_(const __LAPACK_int* m, const __LAPACK_int* n, const __LAPACK_int* nrhs, double* a,
             const __LAPACK_int* lda, double* b, const __LAPACK_int* ldb, double* s,
             const double* rcond, __LAPACK_int* rank, double* work, const __LAPACK_int* lwork,
             __LAPACK_int* iwork, __LAPACK_int* info);

}  // extern "C"

// vDSP, as Apple defines it. Note the operand order of the two that are not
// symmetric: the FIRST vector is the one subtracted (vsubD) and the divisor
// (vdivD); the second is what it is taken from.
inline void vDSP_vaddD(const double* a, vDSP_Stride ia, const double* b, vDSP_Stride ib, double* c,
                       vDSP_Stride ic, vDSP_Length n) {
  for (vDSP_Length i = 0; i < n; ++i) c[i * ic] = a[i * ia] + b[i * ib];
}
inline void vDSP_vsubD(const double* b, vDSP_Stride ib, const double* a, vDSP_Stride ia, double* c,
                       vDSP_Stride ic, vDSP_Length n) {
  for (vDSP_Length i = 0; i < n; ++i) c[i * ic] = a[i * ia] - b[i * ib];
}
inline void vDSP_vmulD(const double* a, vDSP_Stride ia, const double* b, vDSP_Stride ib, double* c,
                       vDSP_Stride ic, vDSP_Length n) {
  for (vDSP_Length i = 0; i < n; ++i) c[i * ic] = a[i * ia] * b[i * ib];
}
inline void vDSP_vdivD(const double* b, vDSP_Stride ib, const double* a, vDSP_Stride ia, double* c,
                       vDSP_Stride ic, vDSP_Length n) {
  for (vDSP_Length i = 0; i < n; ++i) c[i * ic] = a[i * ia] / b[i * ib];
}
inline void vDSP_sveD(const double* a, vDSP_Stride ia, double* sum, vDSP_Length n) {
  double s = 0.0;
  for (vDSP_Length i = 0; i < n; ++i) s += a[i * ia];
  *sum = s;
}
