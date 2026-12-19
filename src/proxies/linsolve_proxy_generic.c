/**
 * @file
 * Proxy of the FGMRES data structures and of the Richardson smoother (CPU and GPU).
 */
#include "linsolve_PRECISION.h"
#include "linsolve_proxy_PRECISION.h"
#include "alloc_control.h"
#include "linalg_PRECISION.h"

#ifdef CUDA_OPT
#include "gpu/cuda_linsolve_PRECISION.h"
#endif

#ifdef RICHARDSON_SMOOTHER
#include "linsolve_PRECISION.h"
#endif

/**
 * Initializes the FGMRES structure (pointers to NULL), GPU part included with CUDA_OPT.
 *
 * @param p solver structure
 */
void fgmres_PRECISION_struct_init( gmres_PRECISION_struct *p ) {
#ifdef CUDA_OPT
  cuda_fgmres_PRECISION_struct_init( p );
#endif
  cpu_fgmres_PRECISION_struct_init( p );
}

/**
 * Allocates the FGMRES structure (GPU part first with CUDA_OPT).
 *
 * @param m restart length
 * @param n maximal number of restarts
 * @param vl vector length
 * @param tol relative tolerance
 * @param type _GLOBAL_FGMRES, _K_CYCLE, _COARSE_GMRES, _SMOOTHER, ...
 * @param prec_kind kind of preconditioning (_RIGHT, _LEFT, _NOTHING)
 * @param precond preconditioner
 * @param eval_op operator
 * @param p solver structure
 * @param l level
 */
void fgmres_PRECISION_struct_alloc( int m, int n, int vl, PRECISION tol, const int type, const int prec_kind,
                                    void ( *precond )(), void ( *eval_op )(), gmres_PRECISION_struct *p,
                                    level_struct *l ) {
#ifdef CUDA_OPT
  cuda_fgmres_PRECISION_struct_alloc( m, n, vl, tol, type, prec_kind, precond, eval_op, p, l );
#endif
  cpu_fgmres_PRECISION_struct_alloc( m, n, vl, tol, type, prec_kind, precond, eval_op, p, l );
}

/**
 * Frees the FGMRES structure (GPU part first with CUDA_OPT).
 *
 * @param p solver structure
 * @param l level
 */
void fgmres_PRECISION_struct_free( gmres_PRECISION_struct *p, level_struct *l ) {
#ifdef CUDA_OPT
  cuda_fgmres_PRECISION_struct_free( p, l );
#endif
  cpu_fgmres_PRECISION_struct_free( p, l );
}

#ifdef RICHARDSON_SMOOTHER
/**
 * Richardson smoother (-DRICHARDSON_SMOOTHER): on the GPU at depth 0 with CUDA_OPT, on the CPU otherwise.
 *
 * @param p solver structure
 * @param l level
 * @param threading thread information
 * @return number of iterations
 */
int richardson_PRECISION( gmres_PRECISION_struct *p, level_struct *l, struct Thread *threading ) {
#ifdef CUDA_OPT
  if ( l->depth == 0 ) {
    return cuda_richardson_PRECISION_vectorwrapper( p, l, threading );
  } else {
    return richardson_PRECISION_cpu( p, l, threading );
  }
#else
  return richardson_PRECISION_cpu( p, l, threading );
#endif
}
#endif
