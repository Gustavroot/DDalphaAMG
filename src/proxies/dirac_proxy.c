/**
 * @file
 * Proxy of the setup of the Wilson-Dirac operator (CPU and, with CUDA_OPT, GPU).
 */
#include "dirac_proxy.h"

#include "dirac.h"
#ifdef CUDA_OPT
#include "gpu/cuda_dirac.h"
#endif

/**
 * Sets up the Wilson-Dirac operator with clover term of the finest level from the gauge configuration, on
 * the CPU and (with CUDA_OPT) on the GPU.
 *
 * @param hopp hopping terms (gauge links) of the configuration
 * @param clover clover term
 * @param l finest level
 */
void dirac_setup( config_double hopp, config_double clover, level_struct *l ) {
  cpu_dirac_setup( hopp, clover, l );
#ifdef CUDA_OPT
  cuda_dirac_setup( hopp, clover, l );
#endif
}
