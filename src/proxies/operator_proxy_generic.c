/**
 * @file
 * Proxy of the operator data structures: CPU part and, with CUDA_OPT, GPU part.
 */
#include "operator_PRECISION.h"
#ifdef CUDA_OPT
#include "gpu/cuda_operator_PRECISION.h"
#include "gpu/cuda_coarse_oddeven_PRECISION.h"
#endif

/**
 * Initializes an operator structure (pointers to NULL), GPU part included with CUDA_OPT.
 *
 * @param op operator
 */
void operator_PRECISION_init( operator_PRECISION_struct *op ) {
  cpu_operator_PRECISION_init( op );
#ifdef CUDA_OPT
  cuda_operator_PRECISION_init( op );
#endif
}

/**
 * Allocates an operator structure on the CPU and (with CUDA_OPT) on the GPU.
 *
 * @param op operator
 * @param type _ORDINARY or _SCHWARZ
 * @param l level
 */
void operator_PRECISION_alloc( operator_PRECISION_struct *op, const int type, level_struct *l ) {
  cpu_operator_PRECISION_alloc( op, type, l );
#ifdef CUDA_OPT
  cuda_operator_PRECISION_alloc( op, type, l );
#endif
}

/**
 * Frees an operator structure: GPU copy of a coarse operator if any (see
 * cuda_coarse_operator_PRECISION_alloc), CPU part, GPU part.
 *
 * @param op operator
 * @param type _ORDINARY or _SCHWARZ
 * @param l level
 */
void operator_PRECISION_free( operator_PRECISION_struct *op, const int type, level_struct *l ) {
#ifdef CUDA_OPT
  // GPU copy of a coarse operator (see cuda_coarse_operator_PRECISION_alloc), if any
  cuda_coarse_operator_PRECISION_free( op, l );
#endif
  cpu_operator_PRECISION_free( op, type, l );
#ifdef CUDA_OPT
  cuda_operator_PRECISION_free( op, type, l );
#endif
}
