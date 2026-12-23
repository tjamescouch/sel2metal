#pragma once
#include <cstddef>

// Portable BLAS / LAPACK / vector-op declarations: Apple Accelerate on macOS,
// standard CBLAS + Fortran LAPACK (OpenBLAS / reference LAPACK) on Linux.
#if defined(__APPLE__) && !defined(SEL2METAL_NO_APPLE_FRAMEWORKS)
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>

using __LAPACK_int = int;
using vDSP_Length = std::size_t;

extern "C" {
void dpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info);
void dpotrs_(const char* uplo, const int* n, const int* nrhs, const double* a, const int* lda,
             double* b, const int* ldb, int* info);
void dgesv_(const int* n, const int* nrhs, double* a, const int* lda, int* ipiv, double* b,
            const int* ldb, int* info);
void dposv_(const char* uplo, const int* n, const int* nrhs, double* a, const int* lda,
            double* b, const int* ldb, int* info);
void dsyev_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda,
            double* w, double* work, const int* lwork, int* info);
void dgesvd_(const char* jobu, const char* jobvt, const int* m, const int* n, double* a,
             const int* lda, double* s, double* u, const int* ldu, double* vt, const int* ldvt,
             double* work, const int* lwork, int* info);
void dgels_(const char* trans, const int* m, const int* n, const int* nrhs, double* a,
            const int* lda, double* b, const int* ldb, double* work, const int* lwork, int* info);
void dgelsd_(const int* m, const int* n, const int* nrhs, double* a, const int* lda, double* b,
             const int* ldb, double* s, const double* rcond, int* rank, double* work,
             const int* lwork, int* iwork, int* info);
}

// Portable equivalents of Apple vDSP vector helpers used in exec_cpu.cpp.
// Note Apple vDSP's operand order for vsubD / vdivD: C[i] = A[i] - B[i] when called as (B, ..., A, ..., C).
inline void vDSP_vaddD(const double* a, std::ptrdiff_t ia, const double* b, std::ptrdiff_t ib,
                       double* c, std::ptrdiff_t ic, vDSP_Length n) {
  for (vDSP_Length i = 0; i < n; ++i) {
    c[i * ic] = a[i * ia] + b[i * ib];
  }
}

inline void vDSP_vsubD(const double* b, std::ptrdiff_t ib, const double* a, std::ptrdiff_t ia,
                       double* c, std::ptrdiff_t ic, vDSP_Length n) {
  for (vDSP_Length i = 0; i < n; ++i) {
    c[i * ic] = a[i * ia] - b[i * ib];
  }
}

inline void vDSP_vmulD(const double* a, std::ptrdiff_t ia, const double* b, std::ptrdiff_t ib,
                       double* c, std::ptrdiff_t ic, vDSP_Length n) {
  for (vDSP_Length i = 0; i < n; ++i) {
    c[i * ic] = a[i * ia] * b[i * ib];
  }
}

inline void vDSP_vdivD(const double* b, std::ptrdiff_t ib, const double* a, std::ptrdiff_t ia,
                       double* c, std::ptrdiff_t ic, vDSP_Length n) {
  for (vDSP_Length i = 0; i < n; ++i) {
    c[i * ic] = a[i * ia] / b[i * ib];
  }
}

inline void vDSP_sveD(const double* a, std::ptrdiff_t ia, double* out, vDSP_Length n) {
  double s = 0.0;
  for (vDSP_Length i = 0; i < n; ++i) s += a[i * ia];
  *out = s;
}
#endif
