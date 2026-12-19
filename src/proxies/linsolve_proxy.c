/**
 * @file
 * Proxy of the mixed-precision outer FGMRES: data structures on the CPU and GPU, and choice of the CPU or
 * GPU outer solver.
 */
#include "linsolve_proxy.h"

#include "linsolve.h"
#include "linsolve_double.h"

#ifdef CUDA_OPT
#include "gpu/cuda_linsolve.h"
#include "gpu/cuda_outer_fgmres.h"
#endif

/**
 * Initializes the mixed-precision FGMRES structure (pointers to NULL), GPU part included with CUDA_OPT.
 *
 * @param p solver structure
 */
void fgmres_MP_struct_init( gmres_MP_struct *p ) {
#ifdef CUDA_OPT
  cuda_fgmres_MP_struct_init( p );
#endif
  cpu_fgmres_MP_struct_init( p );
}

/**
 * Allocates the mixed-precision FGMRES structure (GPU part first with CUDA_OPT).
 *
 * @param m restart length
 * @param n maximal number of restarts
 * @param vl vector length
 * @param tol relative tolerance
 * @param prec_kind kind of preconditioning (_RIGHT, _LEFT, _NOTHING)
 * @param precond preconditioner
 * @param p solver structure
 * @param l level
 */
void fgmres_MP_struct_alloc( int m, int n, int vl, double tol, const int prec_kind, void ( *precond )(),
                             gmres_MP_struct *p, level_struct *l ) {
#ifdef CUDA_OPT
  cuda_fgmres_MP_struct_alloc( m, n, vl, tol, prec_kind, precond, p, l );
#endif
  cpu_fgmres_MP_struct_alloc( m, n, vl, tol, prec_kind, precond, p, l );
}

/**
 * Frees the mixed-precision FGMRES structure (GPU part first with CUDA_OPT).
 *
 * @param p solver structure
 */
void fgmres_MP_struct_free( gmres_MP_struct *p ) {
#ifdef CUDA_OPT
  cuda_fgmres_MP_struct_free( p );
#endif
  cpu_fgmres_MP_struct_free( p );
}

/**
 * Outer FGMRES of the solve.
 *
 * On the GPU when cuda_outer_fgmres_applicable (the fine vectors then stay on the GPU for the whole solve;
 * -DOUTER_FGMRES_ON_CPU switches it off), otherwise fgmres_double.
 * @param p solver structure of the outer FGMRES
 * @param l finest level
 * @param threading thread information
 * @return number of iterations
 */
int outer_fgmres_double( gmres_double_struct *p, level_struct *l, struct Thread *threading ) {
#ifdef CUDA_OPT
  if ( cuda_outer_fgmres_applicable( p, l ) ) return cuda_outer_fgmres_double( p, l, threading );
#endif
  return fgmres_double( p, l, threading );
}
