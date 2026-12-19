/**
 * @file
 * Setup of the GPU copy of the finest-level Wilson-Dirac operator.
 */
#include "cuda_componentwise.h"
#include "cuda_dirac.h"
#include "cuda_linalg_double.h"
#include "cuda_miscellaneous.h"
#include "miscellaneous.h"
extern "C" {
#include "operator.h"
}
#include <cuda.h>

#include "global_struct.h"

/**
 * Copies the clover term and the links of the finest-level operator g.op_double to the GPU, reordered from
 * the lexicographic layout of the host into the componentwise layout of the kernels (through a temporary GPU
 * buffer). Only g.op_double has a GPU copy (see cuda_operator_PRECISION_alloc).
 *
 * @param hopp hopping terms (not read: the links are taken from g.op_double.D)
 * @param clover clover term (not read: taken from g.op_double.clover)
 * @param l level
 */
void cuda_dirac_setup(config_double hopp, config_double clover, level_struct* l) {
  const size_t css = clover_site_size(l->num_lattice_site_var, l->depth);
  // Only g.op_double has a GPU copy (see cuda_operator_PRECISION_alloc). The host data (lexicographic
  // layout) is copied into a temporary buffer and reordered into the componentwise layout of the kernels.
  const size_t n = l->num_inner_lattice_sites;
  cu_cmplx_double *staging = NULL;
  cuda_safe_call(cudaMalloc((void**)&staging, (css > 36 ? css : 36) * n * sizeof(cu_cmplx_double)));
  cuda_safe_call(cudaMemcpy(staging, g.op_double.clover, css * n * sizeof(cu_cmplx_double), cudaMemcpyHostToDevice));
  constexpr uint blockSize = 128;
  uint gridSize = minGridSizeForN(n, blockSize);
  reorderArrayByComponent<<<gridSize, 128>>>(g.op_double.clover_componentwise_gpu, staging, css, n);
  cuda_safe_call(cudaDeviceSynchronize());
  cuda_safe_call(cudaMemcpy(staging, g.op_double.D, 36 * n * sizeof(cu_cmplx_double), cudaMemcpyHostToDevice));
  gridSize = minGridSizeForN(9 * n, blockSize);
  for (int mu = 0; mu < 4; mu++) {
    reorderArrayWithGapsByComponent<<<gridSize, blockSize>>>(g.op_double.Ds_componentwise_gpu[mu],
                                                              staging + (9 * mu), 9, 3 * 9, n);
  };
  cuda_safe_call(cudaDeviceSynchronize());
  cuda_safe_call(cudaFree(staging));
}
