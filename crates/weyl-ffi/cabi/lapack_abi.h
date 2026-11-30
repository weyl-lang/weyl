/* The part of LAPACK's Fortran ABI that weyl-ffi calls. LAPACK ships no C header for
 * it; these are the reference prototypes (gfortran convention: every argument by
 * pointer, the lengths of CHARACTER arguments appended by value). */
#ifndef WEYL_LAPACK_ABI_H
#define WEYL_LAPACK_ABI_H

#include <stddef.h>

/* Eigenvalues and optionally eigenvectors of a real symmetric matrix. */
void dsyev_(const char *jobz, const char *uplo, const int *n, double *a, const int *lda,
            double *w, double *work, const int *lwork, int *info,
            size_t jobz_len, size_t uplo_len);

#endif
