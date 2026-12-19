/**
 * @file
 * Declarations of the interpolation and restriction on the GPU (gpu/cuda_interpolation_generic.cu).
 */
#ifndef CUDA_INTERPOLATION_PRECISION_HEADER
#define CUDA_INTERPOLATION_PRECISION_HEADER

#ifdef CUDA_OPT
// data of the interpolation on the GPU (called by the proxies in proxies/interpolation_proxy_generic.c)
void cuda_interpolation_PRECISION_alloc( level_struct *l );
void cuda_interpolation_PRECISION_op_to_gpu( level_struct *l );
void cuda_interpolation_PRECISION_free( level_struct *l );

// on GPU vectors (one thread, default stream, not synchronised)
void cuda_restrict_PRECISION( cuda_vector_PRECISION phi_c_gpu, cuda_vector_PRECISION phi_gpu, level_struct *l );
void cuda_interpolate_PRECISION( cuda_vector_PRECISION phi_gpu, cuda_vector_PRECISION phi_c_gpu, level_struct *l,
                                 int add );

// on host vectors (called by all threads, through the proxies)
void cuda_restrict_PRECISION_vectorwrapper( vector_PRECISION phi_c, vector_PRECISION phi, level_struct *l,
                                            struct Thread *threading );
void cuda_interpolate_PRECISION_vectorwrapper( vector_PRECISION phi, vector_PRECISION phi_c, level_struct *l,
                                               struct Thread *threading );
void cuda_interpolate3_PRECISION_vectorwrapper( vector_PRECISION phi, vector_PRECISION phi_c, level_struct *l,
                                                struct Thread *threading );

#ifdef CUDA_INTERP_BENCHMARK
// times of the GPU parts of one call (see proxies/interpolation_proxy_generic.c)
void cuda_interpolation_PRECISION_bench( level_struct *l, int op, int reps, double *t );
#endif
#endif

#endif
