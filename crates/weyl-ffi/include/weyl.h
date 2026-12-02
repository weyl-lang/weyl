/* C interface of weyl-ffi (libweyl_ffi): compiled numerical kernels of the Weyl
 * compiler, as written by `weylc dump-ir --emit tir-json`.
 *
 * Every value returned here is a double-precision number computed from a kernel. It is
 * numerical data, never an exact result of the compiler.
 *
 * Conventions: functions returning `int` return 0 on success and a negative WEYL_E_*
 * code otherwise; a `char *` returned by the library is owned by the caller and
 * released with weyl_string_free; no function unwinds into the caller. */
#ifndef WEYL_H
#define WEYL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Hosts must refuse a library whose weyl_abi_version() differs from this value.
 * Version 2: weyl_kernel_apply takes separate input and output lengths. */
#define WEYL_ABI_VERSION 2u

#define WEYL_E_NULL (-1)      /* a required pointer is null */
#define WEYL_E_KIND (-2)      /* the kernel is of another kind */
#define WEYL_E_LENGTH (-3)    /* a buffer has the wrong length */
#define WEYL_E_PRECISION (-4) /* the kernel needs more than double precision */
#define WEYL_E_INDEX (-5)     /* no kernel of that index */
#define WEYL_E_PANIC (-6)     /* an internal error was caught at the boundary */

#define WEYL_KIND_MATVEC 0
#define WEYL_KIND_SERIES 1
#define WEYL_KIND_MULTI_SERIES 2
#define WEYL_KIND_AFFINE_MAP 3
#define WEYL_KIND_TENSOR 4

/* An opaque list of kernels. */
typedef struct weyl_kernels weyl_kernels;
typedef struct weyl_neural_runtime weyl_neural_runtime;

/* Neural inputs and outputs are JSON; evaluations retain their epistemic error
 * tag, uncertainty, and evaluator provenance. Free returned strings with
 * weyl_string_free. NULL signals failure, with a message in non-NULL error. */
weyl_neural_runtime *weyl_neural_from_json(const char *json, char **error);
char *weyl_neural_evaluate_json(const weyl_neural_runtime *runtime, const char *configuration, char **error);
void weyl_neural_free(weyl_neural_runtime *runtime);

uint32_t weyl_abi_version(void);

/* Parse the JSON of one kernel or of an array of kernels. On failure returns NULL and,
 * if `error` is not NULL, stores a message there. */
weyl_kernels *weyl_kernels_from_json(const char *json, char **error);
void weyl_kernels_free(weyl_kernels *kernels);
void weyl_string_free(char *text);

size_t weyl_kernels_len(const weyl_kernels *kernels);
/* WEYL_KIND_* or a negative error. */
int weyl_kernel_kind(const weyl_kernels *kernels, size_t index);
/* The dimension of a matvec kernel, the number of coefficients of a series, the number
 * of variables of a multivariate series, or outputs of an affine map; 0 on error. */
size_t weyl_kernel_size(const weyl_kernels *kernels, size_t index);
/* A description of the kernel including its error grade; NULL on error. */
char *weyl_kernel_describe(const weyl_kernels *kernels, size_t index);

/* A univariate series at x. */
int weyl_kernel_eval(const weyl_kernels *kernels, size_t index, double x, double *value);
/* A multivariate series at a point with one coordinate per variable. */
int weyl_kernel_eval_at(const weyl_kernels *kernels, size_t index, const double *point, size_t len, double *value);
/* Apply a matvec or affine map. Output has weyl_kernel_size entries;
 * input and output lengths must match the kernel's coordinate dimensions. */
int weyl_kernel_apply(const weyl_kernels *kernels, size_t index, const double *input, size_t input_len, double *output, size_t output_len);

#ifdef __cplusplus
}
#endif

#endif
