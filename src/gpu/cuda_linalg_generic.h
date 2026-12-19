/**
 * @file
 * Declarations of the vector operations and global inner products on GPU vectors
 * (gpu/cuda_linalg_generic.cu).
 */
#ifndef LINALG_PRECISION_HEADER_CUDA
#define LINALG_PRECISION_HEADER_CUDA

#include <cuda_runtime.h>

#include "global_enums.h"
#include "level_struct.h"
#ifdef __cplusplus
extern "C" {
#endif

void cuda_vector_PRECISION_copy( void *out, void const *in, int start, int size_of_copy, level_struct *l,
                                 const int memcpy_kind, const int cuda_async_type, const int stream_id,
                                 cudaStream_t *streams );

void cuda_vector_PRECISION_minus( cuda_vector_PRECISION z, cuda_vector_PRECISION x, cuda_vector_PRECISION y, int start,
                                  int length, level_struct *l, int sync_type, int stream_id, cudaStream_t *streams );

void cuda_vector_PRECISION_saxpy( cuda_vector_PRECISION z, cuda_vector_PRECISION x, cuda_vector_PRECISION y,
                                  cu_cmplx_PRECISION alpha, int start, int length, level_struct *l, int sync_type,
                                  int stream_id, cudaStream_t *streams );

// number of vectors combined by one call of the kernel of cuda_vector_PRECISION_multi_saxpy
#define CUDA_MULTI_SAXPY_MAX 16

#ifdef CUDA_HALF_OPERATORS
// half-precision Arnoldi basis of the depth-0 GPU smoother (gpu/cuda_linalg_generic.cu)
float cuda_half_krylov_scale_PRECISION( int local_length );
int cuda_half_krylov_PRECISION( gmres_PRECISION_struct *p, level_struct *l );
void *cuda_half_krylov_vector_PRECISION( gmres_PRECISION_struct *p, int i );
void cuda_vector_PRECISION_scale_to_half( cuda_vector_PRECISION v, void *vh, cuda_vector_PRECISION w, PRECISION alpha,
                                          float s, int start, int length, level_struct *l );
void cuda_vector_PRECISION_multi_saxpy_half( cuda_vector_PRECISION z, void **Vh, cu_cmplx_PRECISION *alpha, int n,
                                             int overwrite, float inv_s, int start, int length, level_struct *l );
void cuda_global_inner_product_half_PRECISION( void **Vh, cuda_vector_PRECISION psi, complex_PRECISION *result, int n,
                                               int start, int end, float s, gmres_PRECISION_struct *p, level_struct *l,
                                               struct Thread *threading );
#endif

void cuda_vector_PRECISION_multi_saxpy( cuda_vector_PRECISION z, cuda_vector_PRECISION *V, cu_cmplx_PRECISION *alpha,
                                        int n, int start, int length, level_struct *l, int sync_type, int stream_id,
                                        cudaStream_t *streams );

void cuda_global_inner_product_PRECISION_vectorwrapper( vector_PRECISION *V, vector_PRECISION psi,
                                                        complex_PRECISION *result, int n, int start, int end,
                                                        gmres_PRECISION_struct *p, level_struct *l,
                                                        struct Thread *threading );

void cuda_global_inner_product_PRECISION( cuda_vector_PRECISION *V, cuda_vector_PRECISION psi,
                                          complex_PRECISION *result, int n, int start, int end,
                                          gmres_PRECISION_struct *p, level_struct *l, struct Thread *threading );

#ifdef __cplusplus
}
#endif

#endif
