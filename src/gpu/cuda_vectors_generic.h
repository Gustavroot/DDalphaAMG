/**
 * @file
 * Vector and configuration types of the GPU code: arrays of cu_cmplx_PRECISION in GPU memory.
 */
#ifndef CUDA_VECTORS_PRECISION_H
#define CUDA_VECTORS_PRECISION_H

#include "gpu/cuda_complex.h"

typedef cu_cmplx_PRECISION *cuda_vector_PRECISION;
typedef cu_cmplx_PRECISION *cuda_config_PRECISION;

#endif // CUDA_VECTORS_PRECISION_H
