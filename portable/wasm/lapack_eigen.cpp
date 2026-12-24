// The nine BLAS and LAPACK routines the CPU reference calls, for the
// WebAssembly build, where there is no Fortran compiler and so no LAPACK.
//
// OpenBLAS built without Fortran was tried first (v0.3.30, NOFORTRAN=1): it
// builds once two RISC-V flags are taken out of its makefiles, but the module
// does not load. Its f2c-converted dgels_ calls dgeqrf_ with one result type
// and dgeqrf_ is defined with another, which a native linker lets pass and
// WebAssembly refuses ("expected 0 elements on the stack"). Mending that is
// patching converted Fortran routine by routine.
//
// So the factorisations here are Eigen's (header-only, built with the same
// compiler as everything else), behind LAPACK's own names and conventions:
// column-major arrays, results written in place, `info` as LAPACK sets it, and
// a workspace query (lwork = -1) answered with 1 because none is needed. Only
// the options the call sites use are implemented; any other is refused with
// info = -1, never guessed at. Results agree with LAPACK to rounding, not bit
// for bit.
#include "Accelerate/Accelerate.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

using ColMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ColMap = Eigen::Map<ColMat, 0, Eigen::OuterStride<>>;
using ConstColMap = Eigen::Map<const ColMat, 0, Eigen::OuterStride<>>;
using ConstRowMap = Eigen::Map<const RowMat, 0, Eigen::OuterStride<>>;
using RowMap = Eigen::Map<RowMat, 0, Eigen::OuterStride<>>;

bool is(const char* p, char upper) { return p && (*p == upper || *p == upper + ('a' - 'A')); }

}  // namespace

extern "C" {

void cblas_dcopy(int n, const double* x, int incx, double* y, int incy) {
  for (int i = 0; i < n; ++i) y[i * incy] = x[i * incx];
}

void cblas_dgemm(enum CBLAS_ORDER order, enum CBLAS_TRANSPOSE ta, enum CBLAS_TRANSPOSE tb, int m,
                 int n, int k, double alpha, const double* a, int lda, const double* b, int ldb,
                 double beta, double* c, int ldc) {
  if (m <= 0 || n <= 0) return;
  const bool at = ta != CblasNoTrans, bt = tb != CblasNoTrans;
  // op(A) is m by k and op(B) is k by n; the stored A and B are their transposes when asked
  const int ar = at ? k : m, ac = at ? m : k, br = bt ? n : k, bc = bt ? k : n;
  ColMat A, B;
  if (order == CblasRowMajor) {
    A = ConstRowMap(a, ar, ac, Eigen::OuterStride<>(lda));
    B = ConstRowMap(b, br, bc, Eigen::OuterStride<>(ldb));
  } else {
    A = ConstColMap(a, ar, ac, Eigen::OuterStride<>(lda));
    B = ConstColMap(b, br, bc, Eigen::OuterStride<>(ldb));
  }
  ColMat P(m, n);
  if (k <= 0) {
    P.setZero();
  } else if (at && bt) {
    P.noalias() = A.transpose() * B.transpose();
  } else if (at) {
    P.noalias() = A.transpose() * B;
  } else if (bt) {
    P.noalias() = A * B.transpose();
  } else {
    P.noalias() = A * B;
  }
#ifdef SEL2METAL_PLANT_FAULT
  // a planted fault, for CI to show that the suites catch one: every matrix
  // product comes back a thousandth too large
  P *= 1.001;
#endif
  if (order == CblasRowMajor) {
    RowMap C(c, m, n, Eigen::OuterStride<>(ldc));
    if (beta == 0.0) C = alpha * P; else C = alpha * P + beta * C;
  } else {
    ColMap C(c, m, n, Eigen::OuterStride<>(ldc));
    if (beta == 0.0) C = alpha * P; else C = alpha * P + beta * C;
  }
}

// Cholesky, in the triangle named: A = U^T U or A = L L^T. info = j when the
// leading minor of order j is not positive definite, as LAPACK reports it.
void dpotrf_(const char* uplo, const __LAPACK_int* n_, double* a, const __LAPACK_int* lda_,
             __LAPACK_int* info) {
  const __LAPACK_int n = *n_, lda = *lda_;
  *info = 0;
  const bool upper = is(uplo, 'U');
  if (!upper && !is(uplo, 'L')) { *info = -1; return; }
  auto at = [&](__LAPACK_int i, __LAPACK_int j) -> double& { return a[j * lda + i]; };
  for (__LAPACK_int j = 0; j < n; ++j) {
    double d = at(j, j);
    for (__LAPACK_int k = 0; k < j; ++k) {
      const double v = upper ? at(k, j) : at(j, k);
      d -= v * v;
    }
    if (!(d > 0.0)) { *info = j + 1; return; }
    d = std::sqrt(d);
    at(j, j) = d;
    for (__LAPACK_int i = j + 1; i < n; ++i) {
      double s = upper ? at(j, i) : at(i, j);
      for (__LAPACK_int k = 0; k < j; ++k) {
        s -= upper ? at(k, j) * at(k, i) : at(j, k) * at(i, k);
      }
      (upper ? at(j, i) : at(i, j)) = s / d;
    }
  }
}

void dpotrs_(const char* uplo, const __LAPACK_int* n_, const __LAPACK_int* nrhs_, const double* a,
             const __LAPACK_int* lda_, double* b, const __LAPACK_int* ldb_, __LAPACK_int* info) {
  const __LAPACK_int n = *n_, nrhs = *nrhs_, lda = *lda_, ldb = *ldb_;
  *info = 0;
  const bool upper = is(uplo, 'U');
  if (!upper && !is(uplo, 'L')) { *info = -1; return; }
  // the lower factor L, wherever it is stored: L(i, k) = U(k, i)
  auto L = [&](__LAPACK_int i, __LAPACK_int k) { return upper ? a[i * lda + k] : a[k * lda + i]; };
  for (__LAPACK_int r = 0; r < nrhs; ++r) {
    double* x = b + r * ldb;
    for (__LAPACK_int i = 0; i < n; ++i) {          // L y = b
      double s = x[i];
      for (__LAPACK_int k = 0; k < i; ++k) s -= L(i, k) * x[k];
      x[i] = s / L(i, i);
    }
    for (__LAPACK_int i = n - 1; i >= 0; --i) {     // L^T x = y
      double s = x[i];
      for (__LAPACK_int k = i + 1; k < n; ++k) s -= L(k, i) * x[k];
      x[i] = s / L(i, i);
    }
  }
}

// LU with row exchanges, then the solve. ipiv is 1-based; info = k when
// U(k, k) is exactly zero, and then nothing is solved.
void dgesv_(const __LAPACK_int* n_, const __LAPACK_int* nrhs_, double* a, const __LAPACK_int* lda_,
            __LAPACK_int* ipiv, double* b, const __LAPACK_int* ldb_, __LAPACK_int* info) {
  const __LAPACK_int n = *n_, nrhs = *nrhs_, lda = *lda_, ldb = *ldb_;
  *info = 0;
  auto at = [&](__LAPACK_int i, __LAPACK_int j) -> double& { return a[j * lda + i]; };
  for (__LAPACK_int k = 0; k < n; ++k) {
    __LAPACK_int p = k;
    for (__LAPACK_int i = k + 1; i < n; ++i) {
      if (std::abs(at(i, k)) > std::abs(at(p, k))) p = i;
    }
    ipiv[k] = p + 1;
    if (at(p, k) == 0.0) {
      if (*info == 0) *info = k + 1;
      continue;
    }
    if (p != k) {
      for (__LAPACK_int j = 0; j < n; ++j) std::swap(at(k, j), at(p, j));
    }
    for (__LAPACK_int i = k + 1; i < n; ++i) {
      const double l = at(i, k) / at(k, k);
      at(i, k) = l;
      for (__LAPACK_int j = k + 1; j < n; ++j) at(i, j) -= l * at(k, j);
    }
  }
  if (*info != 0) return;
  for (__LAPACK_int r = 0; r < nrhs; ++r) {
    double* x = b + r * ldb;
    for (__LAPACK_int k = 0; k < n; ++k) {
      if (ipiv[k] - 1 != k) std::swap(x[k], x[ipiv[k] - 1]);
    }
    for (__LAPACK_int i = 0; i < n; ++i) {
      for (__LAPACK_int k = 0; k < i; ++k) x[i] -= at(i, k) * x[k];
    }
    for (__LAPACK_int i = n - 1; i >= 0; --i) {
      for (__LAPACK_int k = i + 1; k < n; ++k) x[i] -= at(i, k) * x[k];
      x[i] /= at(i, i);
    }
  }
}

// Eigenvalues of a symmetric matrix, ascending, and with jobz = 'V' its
// eigenvectors as the columns left in a.
void dsyev_(const char* jobz, const char* uplo, const __LAPACK_int* n_, double* a,
            const __LAPACK_int* lda_, double* w, double* work, const __LAPACK_int* lwork,
            __LAPACK_int* info) {
  const __LAPACK_int n = *n_, lda = *lda_;
  *info = 0;
  const bool vectors = is(jobz, 'V');
  if (!vectors && !is(jobz, 'N')) { *info = -1; return; }
  const bool upper = is(uplo, 'U');
  if (!upper && !is(uplo, 'L')) { *info = -2; return; }
  if (*lwork == -1) { work[0] = 1.0; return; }
  if (n == 0) return;
  ColMap A(a, n, n, Eigen::OuterStride<>(lda));
  ColMat S = upper ? ColMat(A.selfadjointView<Eigen::Upper>())
                   : ColMat(A.selfadjointView<Eigen::Lower>());
  Eigen::SelfAdjointEigenSolver<ColMat> es(S, vectors ? Eigen::ComputeEigenvectors
                                                      : Eigen::EigenvaluesOnly);
  if (es.info() != Eigen::Success) { *info = 1; return; }
  for (__LAPACK_int i = 0; i < n; ++i) w[i] = es.eigenvalues()[i];
  if (vectors) A = es.eigenvectors();
}

// Least squares for a full-rank m by n system with m >= n (trans = 'N'), by
// Householder QR. The solution is left in the first n entries of each column
// of b. info = i when the i-th diagonal entry of R is exactly zero.
void dgels_(const char* trans, const __LAPACK_int* m_, const __LAPACK_int* n_,
            const __LAPACK_int* nrhs_, double* a, const __LAPACK_int* lda_, double* b,
            const __LAPACK_int* ldb_, double* work, const __LAPACK_int* lwork, __LAPACK_int* info) {
  const __LAPACK_int m = *m_, n = *n_, nrhs = *nrhs_, lda = *lda_, ldb = *ldb_;
  *info = 0;
  if (!is(trans, 'N')) { *info = -1; return; }
  if (m < n) { *info = -2; return; }
  if (*lwork == -1) { work[0] = 1.0; return; }
  if (n == 0) return;
  ConstColMap A(a, m, n, Eigen::OuterStride<>(lda));
  Eigen::HouseholderQR<ColMat> qr(A);
  for (__LAPACK_int i = 0; i < n; ++i) {
    if (qr.matrixQR()(i, i) == 0.0) { *info = i + 1; return; }
  }
  ColMap B(b, ldb, nrhs, Eigen::OuterStride<>(ldb));
  ColMat X = qr.solve(B.topRows(m));
  B.topRows(n) = X;
}

// Singular values, descending, and all of V^T (jobu = 'N', jobvt = 'A').
void dgesvd_(const char* jobu, const char* jobvt, const __LAPACK_int* m_, const __LAPACK_int* n_,
             double* a, const __LAPACK_int* lda_, double* s, double* u, const __LAPACK_int* ldu,
             double* vt, const __LAPACK_int* ldvt_, double* work, const __LAPACK_int* lwork,
             __LAPACK_int* info) {
  const __LAPACK_int m = *m_, n = *n_, lda = *lda_, ldvt = *ldvt_;
  *info = 0;
  if (!is(jobu, 'N')) { *info = -1; return; }
  if (!is(jobvt, 'A')) { *info = -2; return; }
  if (*lwork == -1) { work[0] = 1.0; return; }
  if (m == 0 || n == 0) return;
  ConstColMap A(a, m, n, Eigen::OuterStride<>(lda));
  Eigen::JacobiSVD<ColMat> svd(A, Eigen::ComputeFullV);
  const __LAPACK_int mn = std::min(m, n);
  for (__LAPACK_int i = 0; i < mn; ++i) s[i] = svd.singularValues()[i];
  ColMap VT(vt, n, n, Eigen::OuterStride<>(ldvt));
  VT = svd.matrixV().transpose();
}

// The minimum-norm least-squares solution through the singular values.
// Those below rcond times the largest count as zero (machine precision when
// rcond is negative); rank is how many are left.
void dgelsd_(const __LAPACK_int* m_, const __LAPACK_int* n_, const __LAPACK_int* nrhs_, double* a,
             const __LAPACK_int* lda_, double* b, const __LAPACK_int* ldb_, double* s,
             const double* rcond, __LAPACK_int* rank, double* work, const __LAPACK_int* lwork,
             __LAPACK_int* iwork, __LAPACK_int* info) {
  const __LAPACK_int m = *m_, n = *n_, nrhs = *nrhs_, lda = *lda_, ldb = *ldb_;
  *info = 0;
  if (*lwork == -1) { work[0] = 1.0; iwork[0] = 1; return; }
  *rank = 0;
  if (m == 0 || n == 0) return;
  ConstColMap A(a, m, n, Eigen::OuterStride<>(lda));
  Eigen::JacobiSVD<ColMat> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
  const __LAPACK_int mn = std::min(m, n);
  const auto& sv = svd.singularValues();
  for (__LAPACK_int i = 0; i < mn; ++i) s[i] = sv[i];
  const double rc = (*rcond < 0.0) ? std::numeric_limits<double>::epsilon() : *rcond;
  const double cut = rc * (mn > 0 ? sv[0] : 0.0);
  for (__LAPACK_int i = 0; i < mn; ++i) {
    if (sv[i] > cut) ++*rank;
  }
  ColMap B(b, ldb, nrhs, Eigen::OuterStride<>(ldb));
  ColMat C = svd.matrixU().transpose() * B.topRows(m);     // mn by nrhs
  for (__LAPACK_int i = 0; i < mn; ++i) {
    if (sv[i] > cut) C.row(i) /= sv[i]; else C.row(i).setZero();
  }
  B.topRows(n) = svd.matrixV() * C;
}

}  // extern "C"
