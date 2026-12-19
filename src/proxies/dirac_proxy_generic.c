/**
 * @file
 * Proxy of the application of the Wilson-Dirac operator: GPU implementation with CUDA_OPT, CPU
 * implementation otherwise.
 */
#include "dirac_proxy_PRECISION.h"

#ifdef CUDA_OPT
#include "gpu/cuda_dirac_PRECISION.h"
#include "gpu/cuda_oddeven_PRECISION.h"
#endif

#include <complex.h>
#include "dirac_PRECISION.h"
#include "console_out.h"
#include "linalg_PRECISION.h"
#include "operator.h"
#include "oddeven_PRECISION.h"


void d_plus_clover_PRECISION(vector_PRECISION eta, vector_PRECISION phi,
                             operator_PRECISION_struct *op, level_struct *l,
                             struct Thread *threading)
{
#ifdef CUDA_OPT
  cuda_d_plus_clover_PRECISION_vectorwrapper(eta, phi, op, l, threading);
#else
  d_plus_clover_PRECISION_cpu(eta, phi, op, l, threading);
#endif
}

/**
 * Applies the odd-even Schur complement of the finest-level Wilson-Dirac operator, out = (D_ee - D_eo
 * D_oo^-1 D_oe) in, on the GPU with CUDA_OPT (host vectors copied through the vectorwrapper) or on the CPU.
 *
 * @param out output vector
 * @param in input vector
 * @param op operator
 * @param l level
 * @param threading thread information
 */
void apply_schur_complement_PRECISION(vector_PRECISION out, vector_PRECISION in,
                                      operator_PRECISION_struct *op, level_struct *l,
                                      struct Thread *threading)
{
#ifdef CUDA_OPT
  cuda_apply_schur_complement_PRECISION_vectorwrapper(out, in, op, l, threading);
#else
  apply_schur_complement_PRECISION_cpu(out, in, op, l, threading);
#endif
}
