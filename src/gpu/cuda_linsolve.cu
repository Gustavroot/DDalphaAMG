/**
 * @file
 * GPU part of the mixed-precision FGMRES structure.
 */
#include "alloc_control.h"
#include "cuda_linsolve.h"
#include "cuda_linsolve_double.h"
#include "cuda_linsolve_float.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Initializes the GPU parts of the float and double sections of the mixed-precision FGMRES structure.
 *
 * @param p solver structure
 */
void cuda_fgmres_MP_struct_init( gmres_MP_struct *p ) {
  cuda_fgmres_float_struct_init( &( p->float_section ) );
  cuda_fgmres_double_struct_init( &( p->double_section ) );
}

/**
 * GPU part of fgmres_MP_struct_alloc: nothing to allocate.
 *
 * @param m restart length
 * @param n number of restarts
 * @param vl vector length
 * @param tol relative tolerance
 * @param prec_kind kind of preconditioning (_RIGHT, _LEFT or _NOTHING)
 * @param precond preconditioner
 * @param p solver structure
 * @param l level
 */
void cuda_fgmres_MP_struct_alloc( int m, int n, int vl, double tol, const int prec_kind, void ( *precond )(),
                                  gmres_MP_struct *p, level_struct *l ) {}

/**
 * GPU part of fgmres_MP_struct_free: nothing to free.
 *
 * @param p solver structure
 */
void cuda_fgmres_MP_struct_free( gmres_MP_struct *p ) {}

#ifdef __cplusplus
}
#endif
