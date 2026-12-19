/**
 * @file
 * Vector operations on GPU vectors: elementwise operations on whole vectors and, for the Schwarz smoother of
 * method 2, on the domain-decomposition blocks (block-local layout: the 12 entries of the even sites of a
 * block, then those of its odd sites; 6 or 12 threads per site).
 */
#include <mpi.h>

extern "C" {

#define IMPORT_FROM_EXTERN_C
#include "main.h"
#undef IMPORT_FROM_EXTERN_C
}

#ifdef CUDA_OPT

/**
 * out = in on the sites (even, odd or all) of each block, 6 threads per site.
 *
 * @param out output vector (GPU)
 * @param in input vector (GPU)
 * @param s Schwarz structure
 * @param thread_id thread id
 * @param csw clover coefficient
 * @param nr_threads_per_DD_block number of threads per domain-decomposition block
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param num_latt_site_var number of variables per lattice site
 * @param block block structure
 * @param sites_to_copy _EVEN_SITES, _ODD_SITES or _FULL_SYSTEM
 */
__global__ void cuda_block_oe_vector_PRECISION_copy_6threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                                  schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                  double csw, int nr_threads_per_DD_block,
                                                                  int *DD_blocks_to_compute, int num_latt_site_var,
                                                                  block_struct *block, int sites_to_copy ) {

  int i, idx, DD_block_id, block_id, cublocks_per_DD_block, cu_block_ID, start;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  cublocks_per_DD_block = nr_threads_per_DD_block / blockDim.x;

  // This serves as a substitute of blockIdx.x, to have a more
  // local and DD-block treatment more independent of the other DD blocks
  cu_block_ID = blockIdx.x % cublocks_per_DD_block;

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in += start;

  int nr_block_even_sites, nr_block_odd_sites;
  nr_block_even_sites = s->num_block_even_sites;
  nr_block_odd_sites = s->num_block_odd_sites;

  if ( sites_to_copy == _EVEN_SITES ) {
    // even
    if ( idx < 6 * nr_block_even_sites ) {
      for ( i = 0; i < 2; i++ ) {
        ( out + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            ( in + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0];
      }
    }
  } else if ( sites_to_copy == _ODD_SITES ) {
    // odd
    if ( idx < 6 * nr_block_odd_sites ) {
      for ( i = 0; i < 2; i++ ) {
        ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            ( in + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0];
      }
    }
  } else if ( sites_to_copy == _FULL_SYSTEM ) {
    // even
    if ( idx < 6 * nr_block_even_sites ) {
      for ( i = 0; i < 2; i++ ) {
        ( out + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            ( in + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0];
      }
    }
    // odd
    if ( idx < 6 * nr_block_odd_sites ) {
      for ( i = 0; i < 2; i++ ) {
        ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            ( in + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0];
      }
    }
  }
}


/**
 * out = in on the sites (even, odd or all) of each block, 12 threads per site.
 *
 * @param out output vector (GPU)
 * @param in input vector (GPU)
 * @param s Schwarz structure
 * @param thread_id thread id
 * @param csw clover coefficient
 * @param nr_threads_per_DD_block number of threads per domain-decomposition block
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param num_latt_site_var number of variables per lattice site
 * @param block block structure
 * @param sites_to_copy _EVEN_SITES, _ODD_SITES or _FULL_SYSTEM
 */
__global__ void cuda_block_oe_vector_PRECISION_copy_12threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                                   schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                   double csw, int nr_threads_per_DD_block,
                                                                   int *DD_blocks_to_compute, int num_latt_site_var,
                                                                   block_struct *block, int sites_to_copy ) {

  int idx, DD_block_id, block_id, cublocks_per_DD_block, cu_block_ID, start;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  cublocks_per_DD_block = nr_threads_per_DD_block / blockDim.x;

  // This serves as a substitute of blockIdx.x, to have a more
  // local and DD-block treatment more independent of the other DD blocks
  cu_block_ID = blockIdx.x % cublocks_per_DD_block;

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in += start;

  int nr_block_even_sites, nr_block_odd_sites;
  nr_block_even_sites = s->num_block_even_sites;
  nr_block_odd_sites = s->num_block_odd_sites;

  if ( sites_to_copy == _EVEN_SITES ) {
    // even
    if ( idx < 12 * nr_block_even_sites ) {
      ( out + cu_block_ID * blockDim.x + threadIdx.x )[0] = ( in + cu_block_ID * blockDim.x + threadIdx.x )[0];
    }
  } else if ( sites_to_copy == _ODD_SITES ) {
    // odd
    if ( idx < 12 * nr_block_odd_sites ) {
      ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] =
          ( in + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0];
    }
  } else if ( sites_to_copy == _FULL_SYSTEM ) {
    // even
    if ( idx < 12 * nr_block_even_sites ) {
      ( out + cu_block_ID * blockDim.x + threadIdx.x )[0] = ( in + cu_block_ID * blockDim.x + threadIdx.x )[0];
    }
    // odd
    if ( idx < 12 * nr_block_odd_sites ) {
      ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] =
          ( in + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0];
    }
  }
}


/**
 * spinor = val_to_assign on the sites of each block, 12 threads per site.
 *
 * @param spinor vector (GPU)
 * @param s Schwarz structure
 * @param thread_id thread id
 * @param csw clover coefficient
 * @param nr_threads_per_DD_block number of threads per domain-decomposition block
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param num_latt_site_var number of variables per lattice site
 * @param block block structure
 * @param sites_to_define _EVEN_SITES, _ODD_SITES or _FULL_SYSTEM
 * @param val_to_assign value
 */
__global__ void cuda_block_oe_vector_PRECISION_define_12threads_opt( cu_cmplx_PRECISION *spinor,
                                                                     schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                     double csw, int nr_threads_per_DD_block,
                                                                     int *DD_blocks_to_compute, int num_latt_site_var,
                                                                     block_struct *block, int sites_to_define,
                                                                     cu_cmplx_PRECISION val_to_assign ) {

  int idx, DD_block_id, block_id, cublocks_per_DD_block, cu_block_ID, start;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  cublocks_per_DD_block = nr_threads_per_DD_block / blockDim.x;

  // This serves as a substitute of blockIdx.x, to have a more
  // local and DD-block treatment more independent of the other DD blocks
  cu_block_ID = blockIdx.x % cublocks_per_DD_block;

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  spinor += start;

  int nr_block_even_sites, nr_block_odd_sites;
  nr_block_even_sites = s->num_block_even_sites;
  nr_block_odd_sites = s->num_block_odd_sites;

  if ( sites_to_define == _EVEN_SITES ) {
    // even
    if ( idx < 12 * nr_block_even_sites ) {
      //for(i=0; i<2; i++){
      ( spinor + cu_block_ID * blockDim.x + threadIdx.x )[0] = val_to_assign;
      //}
    }
  } else if ( sites_to_define == _ODD_SITES ) {
    // odd
    if ( idx < 12 * nr_block_odd_sites ) {
      //for(i=0; i<2; i++){
      ( spinor + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] = val_to_assign;
      //}
    }
  } else if ( sites_to_define == _FULL_SYSTEM ) {
    // even
    if ( idx < 12 * nr_block_even_sites ) {
      //for(i=0; i<2; i++){
      ( spinor + cu_block_ID * blockDim.x + threadIdx.x )[0] = val_to_assign;
      //}
    }
    // odd
    if ( idx < 12 * nr_block_odd_sites ) {
      //for(i=0; i<2; i++){
      ( spinor + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] = val_to_assign;
      //}
    }
  }
}


/**
 * spinor = val_to_assign on the sites of each block, 6 threads per site.
 *
 * @param spinor vector (GPU)
 * @param s Schwarz structure
 * @param thread_id thread id
 * @param csw clover coefficient
 * @param nr_threads_per_DD_block number of threads per domain-decomposition block
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param num_latt_site_var number of variables per lattice site
 * @param block block structure
 * @param sites_to_define _EVEN_SITES, _ODD_SITES or _FULL_SYSTEM
 * @param val_to_assign value
 */
__global__ void cuda_block_oe_vector_PRECISION_define_6threads_opt( cu_cmplx_PRECISION *spinor,
                                                                    schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                    double csw, int nr_threads_per_DD_block,
                                                                    int *DD_blocks_to_compute, int num_latt_site_var,
                                                                    block_struct *block, int sites_to_define,
                                                                    cu_cmplx_PRECISION val_to_assign ) {

  int i, idx, DD_block_id, block_id, cublocks_per_DD_block, cu_block_ID, start;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  cublocks_per_DD_block = nr_threads_per_DD_block / blockDim.x;

  // This serves as a substitute of blockIdx.x, to have a more
  // local and DD-block treatment more independent of the other DD blocks
  cu_block_ID = blockIdx.x % cublocks_per_DD_block;

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  spinor += start;

  int nr_block_even_sites, nr_block_odd_sites;
  nr_block_even_sites = s->num_block_even_sites;
  nr_block_odd_sites = s->num_block_odd_sites;

  if ( sites_to_define == _EVEN_SITES ) {
    // even
    if ( idx < 6 * nr_block_even_sites ) {
      for ( i = 0; i < 2; i++ ) {
        ( spinor + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] = val_to_assign;
      }
    }
  } else if ( sites_to_define == _ODD_SITES ) {
    // odd
    if ( idx < 6 * nr_block_odd_sites ) {
      for ( i = 0; i < 2; i++ ) {
        ( spinor + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            val_to_assign;
      }
    }
  } else if ( sites_to_define == _FULL_SYSTEM ) {
    // even
    if ( idx < 6 * nr_block_even_sites ) {
      for ( i = 0; i < 2; i++ ) {
        ( spinor + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] = val_to_assign;
      }
    }
    // odd
    if ( idx < 6 * nr_block_odd_sites ) {
      for ( i = 0; i < 2; i++ ) {
        ( spinor + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            val_to_assign;
      }
    }
  }
}


/**
 * out = in1 + in2 on the sites of each block, 12 threads per site.
 *
 * @param out output vector (GPU)
 * @param in1 first input vector (GPU)
 * @param in2 second input vector (GPU)
 * @param s Schwarz structure
 * @param thread_id thread id
 * @param csw clover coefficient
 * @param nr_threads_per_DD_block number of threads per domain-decomposition block
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param num_latt_site_var number of variables per lattice site
 * @param block block structure
 * @param sites_to_add _EVEN_SITES, _ODD_SITES or _FULL_SYSTEM
 */
__global__ void cuda_block_oe_vector_PRECISION_plus_12threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in1,
                                                                   cu_cmplx_PRECISION *in2,
                                                                   schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                   double csw, int nr_threads_per_DD_block,
                                                                   int *DD_blocks_to_compute, int num_latt_site_var,
                                                                   block_struct *block, int sites_to_add ) {

  int idx, DD_block_id, block_id, cublocks_per_DD_block, cu_block_ID, start;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  cublocks_per_DD_block = nr_threads_per_DD_block / blockDim.x;

  // This serves as a substitute of blockIdx.x, to have a more
  // local and DD-block treatment more independent of the other DD blocks
  cu_block_ID = blockIdx.x % cublocks_per_DD_block;

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in1 += start;
  in2 += start;

  int nr_block_even_sites, nr_block_odd_sites;
  nr_block_even_sites = s->num_block_even_sites;
  nr_block_odd_sites = s->num_block_odd_sites;

  if ( sites_to_add == _EVEN_SITES ) {
    // even
    if ( idx < 12 * nr_block_even_sites ) {

      ( out + cu_block_ID * blockDim.x + threadIdx.x )[0] = cu_cadd_PRECISION(
          ( in1 + cu_block_ID * blockDim.x + threadIdx.x )[0], ( in2 + cu_block_ID * blockDim.x + threadIdx.x )[0] );
    }
  } else if ( sites_to_add == _ODD_SITES ) {
    // odd
    if ( idx < 12 * nr_block_odd_sites ) {

      ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] =
          cu_cadd_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0],
                             ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] );
    }
  } else if ( sites_to_add == _FULL_SYSTEM ) {
    // even
    if ( idx < 12 * nr_block_even_sites ) {

      ( out + cu_block_ID * blockDim.x + threadIdx.x )[0] = cu_cadd_PRECISION(
          ( in1 + cu_block_ID * blockDim.x + threadIdx.x )[0], ( in2 + cu_block_ID * blockDim.x + threadIdx.x )[0] );
    }
    // odd
    if ( idx < 12 * nr_block_odd_sites ) {

      ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] =
          cu_cadd_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0],
                             ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] );
    }
  }
}


/**
 * out = in1 + in2 on the sites of each block, 6 threads per site.
 *
 * @param out output vector (GPU)
 * @param in1 first input vector (GPU)
 * @param in2 second input vector (GPU)
 * @param s Schwarz structure
 * @param thread_id thread id
 * @param csw clover coefficient
 * @param nr_threads_per_DD_block number of threads per domain-decomposition block
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param num_latt_site_var number of variables per lattice site
 * @param block block structure
 * @param sites_to_add _EVEN_SITES, _ODD_SITES or _FULL_SYSTEM
 */
__global__ void cuda_block_oe_vector_PRECISION_plus_6threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in1,
                                                                  cu_cmplx_PRECISION *in2,
                                                                  schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                  double csw, int nr_threads_per_DD_block,
                                                                  int *DD_blocks_to_compute, int num_latt_site_var,
                                                                  block_struct *block, int sites_to_add ) {

  int i, idx, DD_block_id, block_id, cublocks_per_DD_block, cu_block_ID, start;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  cublocks_per_DD_block = nr_threads_per_DD_block / blockDim.x;

  // This serves as a substitute of blockIdx.x, to have a more
  // local and DD-block treatment more independent of the other DD blocks
  cu_block_ID = blockIdx.x % cublocks_per_DD_block;

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in1 += start;
  in2 += start;

  int nr_block_even_sites, nr_block_odd_sites;
  nr_block_even_sites = s->num_block_even_sites;
  nr_block_odd_sites = s->num_block_odd_sites;

  // TODO: change the following additions to use cu_cadd_PRECISION(...)

  if ( sites_to_add == _EVEN_SITES ) {
    // even
    if ( idx < 6 * nr_block_even_sites ) {
      for ( i = 0; i < 2; i++ ) {
        ( out + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] = make_cu_cmplx_PRECISION(
            cu_creal_PRECISION( ( in1 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) +
                cu_creal_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ),
            cu_cimag_PRECISION( ( in1 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) +
                cu_cimag_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) );
      }
    }
  } else if ( sites_to_add == _ODD_SITES ) {
    // odd
    if ( idx < 6 * nr_block_odd_sites ) {
      for ( i = 0; i < 2; i++ ) {
        ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            make_cu_cmplx_PRECISION(
                cu_creal_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] ) +
                    cu_creal_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 +
                                          blockDim.x * i + threadIdx.x )[0] ),
                cu_cimag_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] ) +
                    cu_cimag_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 +
                                          blockDim.x * i + threadIdx.x )[0] ) );
      }
    }
  } else if ( sites_to_add == _FULL_SYSTEM ) {
    // even
    if ( idx < 6 * nr_block_even_sites ) {
      for ( i = 0; i < 2; i++ ) {
        ( out + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] = make_cu_cmplx_PRECISION(
            cu_creal_PRECISION( ( in1 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) +
                cu_creal_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ),
            cu_cimag_PRECISION( ( in1 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) +
                cu_cimag_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) );
      }
    }
    // odd
    if ( idx < 6 * nr_block_odd_sites ) {
      for ( i = 0; i < 2; i++ ) {
        ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            make_cu_cmplx_PRECISION(
                cu_creal_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] ) +
                    cu_creal_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 +
                                          blockDim.x * i + threadIdx.x )[0] ),
                cu_cimag_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] ) +
                    cu_cimag_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 +
                                          blockDim.x * i + threadIdx.x )[0] ) );
      }
    }
  }
}


/**
 * out = in1 - in2 on the sites of each block, 6 threads per site.
 *
 * @param out output vector (GPU)
 * @param in1 first input vector (GPU)
 * @param in2 second input vector (GPU)
 * @param s Schwarz structure
 * @param thread_id thread id
 * @param csw clover coefficient
 * @param nr_threads_per_DD_block number of threads per domain-decomposition block
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param num_latt_site_var number of variables per lattice site
 * @param block block structure
 * @param sites_to_add _EVEN_SITES, _ODD_SITES or _FULL_SYSTEM
 */
__global__ void cuda_block_oe_vector_PRECISION_minus_6threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in1,
                                                                   cu_cmplx_PRECISION *in2,
                                                                   schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                   double csw, int nr_threads_per_DD_block,
                                                                   int *DD_blocks_to_compute, int num_latt_site_var,
                                                                   block_struct *block, int sites_to_add ) {

  int i, idx, DD_block_id, block_id, cublocks_per_DD_block, cu_block_ID, start;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  cublocks_per_DD_block = nr_threads_per_DD_block / blockDim.x;

  // This serves as a substitute of blockIdx.x, to have a more
  // local and DD-block treatment more independent of the other DD blocks
  cu_block_ID = blockIdx.x % cublocks_per_DD_block;

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in1 += start;
  in2 += start;

  int nr_block_even_sites, nr_block_odd_sites;
  nr_block_even_sites = s->num_block_even_sites;
  nr_block_odd_sites = s->num_block_odd_sites;

  // TODO: change the following additions to use cu_csub_PRECISION(...)

  if ( sites_to_add == _EVEN_SITES ) {
    // even
    if ( idx < 6 * nr_block_even_sites ) {
      for ( i = 0; i < 2; i++ ) {
        ( out + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] = make_cu_cmplx_PRECISION(
            cu_creal_PRECISION( ( in1 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) -
                cu_creal_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ),
            cu_cimag_PRECISION( ( in1 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) -
                cu_cimag_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) );
      }
    }
  } else if ( sites_to_add == _ODD_SITES ) {
    // odd
    if ( idx < 6 * nr_block_odd_sites ) {
      for ( i = 0; i < 2; i++ ) {
        ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            make_cu_cmplx_PRECISION(
                cu_creal_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] ) -
                    cu_creal_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 +
                                          blockDim.x * i + threadIdx.x )[0] ),
                cu_cimag_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] ) -
                    cu_cimag_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 +
                                          blockDim.x * i + threadIdx.x )[0] ) );
      }
    }
  } else if ( sites_to_add == _FULL_SYSTEM ) {
    // even
    if ( idx < 6 * nr_block_even_sites ) {
      for ( i = 0; i < 2; i++ ) {
        ( out + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] = make_cu_cmplx_PRECISION(
            cu_creal_PRECISION( ( in1 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) -
                cu_creal_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ),
            cu_cimag_PRECISION( ( in1 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) -
                cu_cimag_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) );
      }
    }
    // odd
    if ( idx < 6 * nr_block_odd_sites ) {
      for ( i = 0; i < 2; i++ ) {
        ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            make_cu_cmplx_PRECISION(
                cu_creal_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] ) -
                    cu_creal_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 +
                                          blockDim.x * i + threadIdx.x )[0] ),
                cu_cimag_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] ) -
                    cu_cimag_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 +
                                          blockDim.x * i + threadIdx.x )[0] ) );
      }
    }
  }
}


/**
 * For each block (one CUDA block per domain-decomposition block): s->alphas[block] = <x, y> / <x, x> over
 * its sites (minimal-residual step of the block solver).
 *
 * @param vec1 vector x (GPU)
 * @param vec2 vector y (GPU)
 * @param s Schwarz structure
 * @param thread_id thread id
 * @param csw clover coefficient
 * @param nr_threads_per_DD_block number of threads per domain-decomposition block
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param num_latt_site_var number of variables per lattice site
 * @param block block structure
 * @param sites_to_dot _EVEN_SITES, _ODD_SITES or _FULL_SYSTEM
 */
__global__ void cuda_local_xy_over_xx_PRECISION( cu_cmplx_PRECISION *vec1, cu_cmplx_PRECISION *vec2,
                                                 schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
                                                 int nr_threads_per_DD_block, int *DD_blocks_to_compute,
                                                 int num_latt_site_var, block_struct *block, int sites_to_dot ) {

  //int i, idx, DD_block_id, block_id, cublocks_per_DD_block, cu_block_ID, start;
  int i, idx, DD_block_id, block_id, start;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  // in the case of computing the dot product, it'll be only 1
  // NOTE: cublocks_per_DD_block = nr_threads_per_DD_block/blockDim.x;

  // This serves as a substitute of blockIdx.x, to have a more
  // local and DD-block treatment more independent of the other DD blocks
  // NOTE (from NOTE): there is a 1-to-1 correspondence between CUDA blocks and DD blocks, for
  //                   this computation of the dot product
  //cu_block_ID = blockIdx.x%cublocks_per_DD_block;
  //cu_block_ID = blockIdx.x;

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  vec1 += start;
  vec2 += start;

  int nr_block_even_sites, nr_block_odd_sites;
  nr_block_even_sites = s->num_block_even_sites;
  nr_block_odd_sites = s->num_block_odd_sites;

  // length of the vectors to <dot>
  int N;
  if ( sites_to_dot == _EVEN_SITES ) {
    N = nr_block_even_sites;
  } else if ( sites_to_dot == _ODD_SITES ) {
    N = nr_block_odd_sites;
  } else if ( sites_to_dot == _FULL_SYSTEM ) {
    N = nr_block_even_sites + nr_block_odd_sites;
  }
  N = N * 12;

  // IMPORTANT: for this kernel, from here-on it was taken from:
  //            https://github.com/jiekebo/CUDA-By-Example/blob/master/5-dotproduct.cu

  // buffer in shared memory to store the partial sums of the dot product
  extern __shared__ cu_cmplx_PRECISION cache[];
  cu_cmplx_PRECISION *cache1 = (cu_cmplx_PRECISION *)cache;
  cu_cmplx_PRECISION *cache2 = cache1 + blockDim.x;

  //int tid = threadIdx.x + blockIdx.x * blockDim.x;
  int tid = threadIdx.x;
  int cache_index = idx;

  //float temp = 0;
  cu_cmplx_PRECISION temp1 = make_cu_cmplx_PRECISION( 0.0, 0.0 );
  cu_cmplx_PRECISION temp2 = make_cu_cmplx_PRECISION( 0.0, 0.0 );

  while ( tid < N ) {
    //temp += vec1[tid] * vec2[tid];
    temp1 = cu_cadd_PRECISION( temp1, cu_cmul_PRECISION( cu_conj_PRECISION( vec1[tid] ), vec2[tid] ) );
    temp2 = cu_cadd_PRECISION( temp2, cu_cmul_PRECISION( cu_conj_PRECISION( vec1[tid] ), vec1[tid] ) );
    //tid += blockDim.x * gridDim.x;
    tid += blockDim.x;
  }

  // set the cache values
  cache1[cache_index] = temp1;
  cache2[cache_index] = temp2;

  // synchronize threads in this block
  __syncthreads();

  // for reductions, threadsPerBlock must be a power of 2
  // because of the following code
  i = blockDim.x / 2;
  while ( i != 0 ) {
    if ( cache_index < i ) {
      //cache[cache_index] += cache[cache_index + i];
      cache1[cache_index] = cu_cadd_PRECISION( cache1[cache_index], cache1[cache_index + i] );
      cache2[cache_index] = cu_cadd_PRECISION( cache2[cache_index], cache2[cache_index + i] );
    }
    __syncthreads();
    i /= 2;
  }

  cu_cmplx_PRECISION alpha = cu_cdiv_PRECISION( cache1[0], cache2[0] );

  if ( idx == 0 ) { s->alphas[block_id] = alpha; }
}


/**
 * out = in1 + alpha in2 on the sites of each block, 6 threads per site.
 *
 * @param out output vector (GPU)
 * @param in1 first input vector (GPU)
 * @param in2 second input vector (GPU)
 * @param alpha factor
 * @param s Schwarz structure
 * @param thread_id thread id
 * @param csw clover coefficient
 * @param nr_threads_per_DD_block number of threads per domain-decomposition block
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param num_latt_site_var number of variables per lattice site
 * @param block block structure
 * @param sites_to_add _EVEN_SITES, _ODD_SITES or _FULL_SYSTEM
 */
__global__ void cuda_block_oe_vector_PRECISION_saxpy_6threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in1,
                                                                   cu_cmplx_PRECISION *in2, cu_cmplx_PRECISION alpha,
                                                                   schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                   double csw, int nr_threads_per_DD_block,
                                                                   int *DD_blocks_to_compute, int num_latt_site_var,
                                                                   block_struct *block, int sites_to_add ) {

  int i, idx, DD_block_id, block_id, cublocks_per_DD_block, cu_block_ID, start;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  cublocks_per_DD_block = nr_threads_per_DD_block / blockDim.x;

  // This serves as a substitute of blockIdx.x, to have a more
  // local and DD-block treatment more independent of the other DD blocks
  cu_block_ID = blockIdx.x % cublocks_per_DD_block;

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in1 += start;
  in2 += start;

  int nr_block_even_sites, nr_block_odd_sites;
  nr_block_even_sites = s->num_block_even_sites;
  nr_block_odd_sites = s->num_block_odd_sites;

  PRECISION buf_real, buf_imag;

  if ( sites_to_add == _EVEN_SITES ) {
    // even
    if ( idx < 6 * nr_block_even_sites ) {
      for ( i = 0; i < 2; i++ ) {

        buf_real = cu_creal_PRECISION( ( in1 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) +
            cu_creal_PRECISION( alpha ) *
                cu_creal_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) -
            cu_cimag_PRECISION( alpha ) *
                cu_cimag_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] );
        buf_imag = cu_cimag_PRECISION( ( in1 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) +
            cu_creal_PRECISION( alpha ) *
                cu_cimag_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) +
            cu_cimag_PRECISION( alpha ) *
                cu_creal_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] );

        ( out + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            make_cu_cmplx_PRECISION( buf_real, buf_imag );
      }
    }
  } else if ( sites_to_add == _ODD_SITES ) {
    // odd
    if ( idx < 6 * nr_block_odd_sites ) {
      for ( i = 0; i < 2; i++ ) {

        buf_real = cu_creal_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 +
                                         blockDim.x * i + threadIdx.x )[0] ) +
            cu_creal_PRECISION( alpha ) *
                cu_creal_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] ) -
            cu_cimag_PRECISION( alpha ) *
                cu_cimag_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] );
        buf_imag = cu_cimag_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 +
                                         blockDim.x * i + threadIdx.x )[0] ) +
            cu_creal_PRECISION( alpha ) *
                cu_cimag_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] ) +
            cu_cimag_PRECISION( alpha ) *
                cu_creal_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] );

        ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            make_cu_cmplx_PRECISION( buf_real, buf_imag );
      }
    }
  } else if ( sites_to_add == _FULL_SYSTEM ) {
    // even
    if ( idx < 6 * nr_block_even_sites ) {
      for ( i = 0; i < 2; i++ ) {

        buf_real = cu_creal_PRECISION( ( in1 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) +
            cu_creal_PRECISION( alpha ) *
                cu_creal_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) -
            cu_cimag_PRECISION( alpha ) *
                cu_cimag_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] );
        buf_imag = cu_cimag_PRECISION( ( in1 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) +
            cu_creal_PRECISION( alpha ) *
                cu_cimag_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) +
            cu_cimag_PRECISION( alpha ) *
                cu_creal_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] );

        ( out + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            make_cu_cmplx_PRECISION( buf_real, buf_imag );
      }
    }
    // odd
    if ( idx < 6 * nr_block_odd_sites ) {
      for ( i = 0; i < 2; i++ ) {

        buf_real = cu_creal_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 +
                                         blockDim.x * i + threadIdx.x )[0] ) +
            cu_creal_PRECISION( alpha ) *
                cu_creal_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] ) -
            cu_cimag_PRECISION( alpha ) *
                cu_cimag_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] );
        buf_imag = cu_cimag_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 +
                                         blockDim.x * i + threadIdx.x )[0] ) +
            cu_creal_PRECISION( alpha ) *
                cu_cimag_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] ) +
            cu_cimag_PRECISION( alpha ) *
                cu_creal_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] );

        ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            make_cu_cmplx_PRECISION( buf_real, buf_imag );
      }
    }
  }
}


/**
 * out = in1 + alpha in2 on the sites of each block with alpha = prefctr_alpha * alphas[block] read on the
 * GPU, 12 threads per site.
 *
 * @param out output vector (GPU)
 * @param in1 first input vector (GPU)
 * @param in2 second input vector (GPU)
 * @param prefctr_alpha real prefactor of the factors
 * @param alphas one factor per block (GPU)
 * @param s Schwarz structure
 * @param thread_id thread id
 * @param csw clover coefficient
 * @param nr_threads_per_DD_block number of threads per domain-decomposition block
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param num_latt_site_var number of variables per lattice site
 * @param block block structure
 * @param sites_to_add _EVEN_SITES, _ODD_SITES or _FULL_SYSTEM
 */
__global__ void cuda_block_oe_vector_PRECISION_saxpy_12threads_opt_onchip(
    cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in1, cu_cmplx_PRECISION *in2, PRECISION prefctr_alpha,
    cu_cmplx_PRECISION *alphas, schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
    int nr_threads_per_DD_block, int *DD_blocks_to_compute, int num_latt_site_var, block_struct *block,
    int sites_to_add ) {

  int idx, DD_block_id, block_id, cublocks_per_DD_block, cu_block_ID, start;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  cublocks_per_DD_block = nr_threads_per_DD_block / blockDim.x;

  // This serves as a substitute of blockIdx.x, to have a more
  // local and DD-block treatment more independent of the other DD blocks
  cu_block_ID = blockIdx.x % cublocks_per_DD_block;

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in1 += start;
  in2 += start;

  int nr_block_even_sites, nr_block_odd_sites;
  nr_block_even_sites = s->num_block_even_sites;
  nr_block_odd_sites = s->num_block_odd_sites;

  PRECISION buf_real, buf_imag;

  cu_cmplx_PRECISION alpha = alphas[block_id];
  // add pre-factor multiplication
  alpha.x *= prefctr_alpha;
  alpha.y *= prefctr_alpha;
  if ( sites_to_add == _EVEN_SITES ) {
    // even
    if ( idx < 12 * nr_block_even_sites ) {

      buf_real = cu_creal_PRECISION( ( in1 + cu_block_ID * blockDim.x + threadIdx.x )[0] ) +
          cu_creal_PRECISION( alpha ) * cu_creal_PRECISION( ( in2 + cu_block_ID * blockDim.x + threadIdx.x )[0] ) -
          cu_cimag_PRECISION( alpha ) * cu_cimag_PRECISION( ( in2 + cu_block_ID * blockDim.x + threadIdx.x )[0] );
      buf_imag = cu_cimag_PRECISION( ( in1 + cu_block_ID * blockDim.x + threadIdx.x )[0] ) +
          cu_creal_PRECISION( alpha ) * cu_cimag_PRECISION( ( in2 + cu_block_ID * blockDim.x + threadIdx.x )[0] ) +
          cu_cimag_PRECISION( alpha ) * cu_creal_PRECISION( ( in2 + cu_block_ID * blockDim.x + threadIdx.x )[0] );
      ( out + cu_block_ID * blockDim.x + threadIdx.x )[0] = make_cu_cmplx_PRECISION( buf_real, buf_imag );
    }
  } else if ( sites_to_add == _ODD_SITES ) {
    // odd
    if ( idx < 12 * nr_block_odd_sites ) {

      buf_real = cu_creal_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] ) +
          cu_creal_PRECISION( alpha ) *
              cu_creal_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] ) -
          cu_cimag_PRECISION( alpha ) *
              cu_cimag_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] );
      buf_imag = cu_cimag_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] ) +
          cu_creal_PRECISION( alpha ) *
              cu_cimag_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] ) +
          cu_cimag_PRECISION( alpha ) *
              cu_creal_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] );

      ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] =
          make_cu_cmplx_PRECISION( buf_real, buf_imag );
    }
  } else if ( sites_to_add == _FULL_SYSTEM ) {
    // even
    if ( idx < 12 * nr_block_even_sites ) {

      buf_real = cu_creal_PRECISION( ( in1 + cu_block_ID * blockDim.x + threadIdx.x )[0] ) +
          cu_creal_PRECISION( alpha ) * cu_creal_PRECISION( ( in2 + cu_block_ID * blockDim.x + threadIdx.x )[0] ) -
          cu_cimag_PRECISION( alpha ) * cu_cimag_PRECISION( ( in2 + cu_block_ID * blockDim.x + threadIdx.x )[0] );
      buf_imag = cu_cimag_PRECISION( ( in1 + cu_block_ID * blockDim.x + threadIdx.x )[0] ) +
          cu_creal_PRECISION( alpha ) * cu_cimag_PRECISION( ( in2 + cu_block_ID * blockDim.x + threadIdx.x )[0] ) +
          cu_cimag_PRECISION( alpha ) * cu_creal_PRECISION( ( in2 + cu_block_ID * blockDim.x + threadIdx.x )[0] );

      ( out + cu_block_ID * blockDim.x + threadIdx.x )[0] = make_cu_cmplx_PRECISION( buf_real, buf_imag );
    }
    // odd
    if ( idx < 12 * nr_block_odd_sites ) {

      buf_real = cu_creal_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] ) +
          cu_creal_PRECISION( alpha ) *
              cu_creal_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] ) -
          cu_cimag_PRECISION( alpha ) *
              cu_cimag_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] );
      buf_imag = cu_cimag_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] ) +
          cu_creal_PRECISION( alpha ) *
              cu_cimag_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] ) +
          cu_cimag_PRECISION( alpha ) *
              cu_creal_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] );

      ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] =
          make_cu_cmplx_PRECISION( buf_real, buf_imag );
    }
  }
}


/**
 * out = in1 + alpha in2 on the sites of each block with alpha = prefctr_alpha * alphas[block] read on the
 * GPU, 6 threads per site.
 *
 * @param out output vector (GPU)
 * @param in1 first input vector (GPU)
 * @param in2 second input vector (GPU)
 * @param prefctr_alpha real prefactor of the factors
 * @param alphas one factor per block (GPU)
 * @param s Schwarz structure
 * @param thread_id thread id
 * @param csw clover coefficient
 * @param nr_threads_per_DD_block number of threads per domain-decomposition block
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param num_latt_site_var number of variables per lattice site
 * @param block block structure
 * @param sites_to_add _EVEN_SITES, _ODD_SITES or _FULL_SYSTEM
 */
__global__ void cuda_block_oe_vector_PRECISION_saxpy_6threads_opt_onchip(
    cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in1, cu_cmplx_PRECISION *in2, PRECISION prefctr_alpha,
    cu_cmplx_PRECISION *alphas, schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
    int nr_threads_per_DD_block, int *DD_blocks_to_compute, int num_latt_site_var, block_struct *block,
    int sites_to_add ) {

  int i, idx, DD_block_id, block_id, cublocks_per_DD_block, cu_block_ID, start;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  cublocks_per_DD_block = nr_threads_per_DD_block / blockDim.x;

  // This serves as a substitute of blockIdx.x, to have a more
  // local and DD-block treatment more independent of the other DD blocks
  cu_block_ID = blockIdx.x % cublocks_per_DD_block;

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in1 += start;
  in2 += start;

  int nr_block_even_sites, nr_block_odd_sites;
  nr_block_even_sites = s->num_block_even_sites;
  nr_block_odd_sites = s->num_block_odd_sites;

  PRECISION buf_real, buf_imag;

  cu_cmplx_PRECISION alpha = alphas[block_id];
  // add pre-factor multiplication
  alpha.x *= prefctr_alpha;
  alpha.y *= prefctr_alpha;

  if ( sites_to_add == _EVEN_SITES ) {
    // even
    if ( idx < 6 * nr_block_even_sites ) {
      for ( i = 0; i < 2; i++ ) {

        buf_real = cu_creal_PRECISION( ( in1 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) +
            cu_creal_PRECISION( alpha ) *
                cu_creal_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) -
            cu_cimag_PRECISION( alpha ) *
                cu_cimag_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] );
        buf_imag = cu_cimag_PRECISION( ( in1 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) +
            cu_creal_PRECISION( alpha ) *
                cu_cimag_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) +
            cu_cimag_PRECISION( alpha ) *
                cu_creal_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] );

        ( out + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            make_cu_cmplx_PRECISION( buf_real, buf_imag );
      }
    }
  } else if ( sites_to_add == _ODD_SITES ) {
    // odd
    if ( idx < 6 * nr_block_odd_sites ) {
      for ( i = 0; i < 2; i++ ) {

        buf_real = cu_creal_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 +
                                         blockDim.x * i + threadIdx.x )[0] ) +
            cu_creal_PRECISION( alpha ) *
                cu_creal_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] ) -
            cu_cimag_PRECISION( alpha ) *
                cu_cimag_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] );
        buf_imag = cu_cimag_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 +
                                         blockDim.x * i + threadIdx.x )[0] ) +
            cu_creal_PRECISION( alpha ) *
                cu_cimag_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] ) +
            cu_cimag_PRECISION( alpha ) *
                cu_creal_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] );

        ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            make_cu_cmplx_PRECISION( buf_real, buf_imag );
      }
    }
  } else if ( sites_to_add == _FULL_SYSTEM ) {
    // even
    if ( idx < 6 * nr_block_even_sites ) {
      for ( i = 0; i < 2; i++ ) {

        buf_real = cu_creal_PRECISION( ( in1 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) +
            cu_creal_PRECISION( alpha ) *
                cu_creal_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) -
            cu_cimag_PRECISION( alpha ) *
                cu_cimag_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] );
        buf_imag = cu_cimag_PRECISION( ( in1 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) +
            cu_creal_PRECISION( alpha ) *
                cu_cimag_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) +
            cu_cimag_PRECISION( alpha ) *
                cu_creal_PRECISION( ( in2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] );

        ( out + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            make_cu_cmplx_PRECISION( buf_real, buf_imag );
      }
    }
    // odd
    if ( idx < 6 * nr_block_odd_sites ) {
      for ( i = 0; i < 2; i++ ) {

        buf_real = cu_creal_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 +
                                         blockDim.x * i + threadIdx.x )[0] ) +
            cu_creal_PRECISION( alpha ) *
                cu_creal_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] ) -
            cu_cimag_PRECISION( alpha ) *
                cu_cimag_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] );
        buf_imag = cu_cimag_PRECISION( ( in1 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 +
                                         blockDim.x * i + threadIdx.x )[0] ) +
            cu_creal_PRECISION( alpha ) *
                cu_cimag_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] ) +
            cu_cimag_PRECISION( alpha ) *
                cu_creal_PRECISION( ( in2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                      threadIdx.x )[0] );

        ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            make_cu_cmplx_PRECISION( buf_real, buf_imag );
      }
    }
  }
}


/**
 * out = in1 - in2 on all the sites of the given blocks (launches
 * cuda_block_oe_vector_PRECISION_minus_6threads_opt on a stream).
 *
 * @param out output vector (GPU)
 * @param in1 first input vector (GPU)
 * @param in2 second input vector (GPU)
 * @param nr_DD_blocks_to_compute number of blocks to compute
 * @param s Schwarz structure
 * @param l level
 * @param threading thread information
 * @param stream_id index of the CUDA stream in streams
 * @param streams CUDA streams
 * @param color color of the blocks (not used)
 * @param DD_blocks_to_compute_gpu indices of the blocks to compute (GPU)
 * @param DD_blocks_to_compute_cpu indices of the blocks to compute (host, not used)
 */
extern "C" void cuda_block_vector_PRECISION_minus( cuda_vector_PRECISION out, cuda_vector_PRECISION in1,
                                                   cuda_vector_PRECISION in2, int nr_DD_blocks_to_compute,
                                                   schwarz_PRECISION_struct *s, level_struct *l,
                                                   struct Thread *threading, int stream_id, cudaStream_t *streams,
                                                   int color, int *DD_blocks_to_compute_gpu,
                                                   int *DD_blocks_to_compute_cpu ) {

  if ( nr_DD_blocks_to_compute == 0 ) { return; }

  int nr_threads, nr_threads_per_DD_block, threads_per_cublock;

  nr_threads = ( s->num_block_odd_sites > s->num_block_even_sites ) ? s->num_block_odd_sites
                                                                    : s->num_block_even_sites; // nr sites per DD block
  nr_threads = nr_threads * ( 12 / 2 ); // threads per site
  nr_threads = nr_threads * nr_DD_blocks_to_compute; // nr of DD blocks to compute
  nr_threads_per_DD_block = nr_threads / nr_DD_blocks_to_compute;

  threads_per_cublock = 96;

  cuda_block_oe_vector_PRECISION_minus_6threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock, 0,
                                                      streams[stream_id]>>>(
      out, in1, in2, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
      l->num_lattice_site_var, ( s->cu_s ).block, _FULL_SYSTEM );
}


// TODO: generalize to receive a CUDA stream as parameter

// launch configuration of the elementwise vector kernels: 256 threads per block and a grid-stride
// loop over at most 1024 blocks (one element per thread with 32-thread blocks left the GPU limited
// by the block scheduling: 5-30% of the DRAM bandwidth for define, scale, saxpy and minus)
static constexpr int cuda_vector_block_size = 256;
/**
 * Launch configuration of the elementwise vector kernels: 256 threads per block, grid-stride loop over at
 * most 1024 blocks.
 *
 * @param length number of entries
 * @return number of blocks
 */
static inline int cuda_vector_grid_size( int length ) {
  int nr_blocks = ( length + cuda_vector_block_size - 1 ) / cuda_vector_block_size;
  return nr_blocks < 1 ? 1 : ( nr_blocks > 1024 ? 1024 : nr_blocks );
}

/**
 * phi = scalar (grid-stride loop).
 *
 * @param phi vector (GPU)
 * @param scalar factor
 * @param length number of entries
 */
__global__ void _cuda_vector_PRECISION_define( cuda_vector_PRECISION phi, cu_cmplx_PRECISION scalar, int length ) {
  for ( int idx = threadIdx.x + blockDim.x * blockIdx.x; idx < length; idx += blockDim.x * gridDim.x )
    phi[idx] = scalar;
}


/**
 * phi = scalar on the entries start..start+length-1 of a GPU vector.
 *
 * @param phi vector (GPU)
 * @param scalar factor
 * @param start first entry
 * @param length number of entries
 * @param l level
 * @param sync_type _CUDA_SYNC (synchronize the device afterwards) or _CUDA_ASYNC
 * @param stream_id index of the CUDA stream in streams
 * @param streams CUDA streams
 */
extern "C" void cuda_vector_PRECISION_define( cuda_vector_PRECISION phi, cu_cmplx_PRECISION scalar, int start,
                                              int length, level_struct *l, int sync_type, int stream_id,
                                              cudaStream_t *streams ) {

  if ( length <= 0 ) return;
  _cuda_vector_PRECISION_define<<<cuda_vector_grid_size( length ), cuda_vector_block_size, 0, streams[stream_id]>>>(
      phi + start, scalar, length );

  if ( sync_type == _CUDA_SYNC ) { cuda_safe_call( cudaDeviceSynchronize() ); }
}


/**
 * phi1 = scalar phi2 (grid-stride loop; the stream is chosen by the launcher).
 *
 * @param phi1 output vector (GPU)
 * @param phi2 input vector (GPU)
 * @param scalar factor
 * @param length number of entries
 */
__global__ void _cuda_vector_PRECISION_scale( cuda_vector_PRECISION phi1, cuda_vector_PRECISION phi2,
                                              cu_cmplx_PRECISION scalar, int length ) {
  for ( int idx = threadIdx.x + blockDim.x * blockIdx.x; idx < length; idx += blockDim.x * gridDim.x )
    phi1[idx] = cu_cmul_PRECISION( phi2[idx], scalar );
}


/**
 * phi1 = scalar phi2 on the entries start..start+length-1 of GPU vectors.
 *
 * @param phi1 output vector (GPU)
 * @param phi2 input vector (GPU)
 * @param scalar factor
 * @param start first entry
 * @param length number of entries
 * @param l level
 * @param sync_type _CUDA_SYNC (synchronize the device afterwards) or _CUDA_ASYNC
 * @param stream_id index of the CUDA stream in streams
 * @param streams CUDA streams
 */
extern "C" void cuda_vector_PRECISION_scale( cuda_vector_PRECISION phi1, cuda_vector_PRECISION phi2,
                                             cu_cmplx_PRECISION scalar, int start, int length, level_struct *l,
                                             int sync_type, int stream_id, cudaStream_t *streams ) {

  if ( length <= 0 ) return;
  _cuda_vector_PRECISION_scale<<<cuda_vector_grid_size( length ), cuda_vector_block_size, 0, streams[stream_id]>>>(
      phi1 + start, phi2 + start, scalar, length );

  if ( sync_type == _CUDA_SYNC ) { cuda_safe_call( cudaDeviceSynchronize() ); }
}


/**
 * out = scalar in on the sites of each block, 6 threads per site.
 *
 * @param out output vector (GPU)
 * @param in input vector (GPU)
 * @param scalar factor
 * @param s Schwarz structure
 * @param thread_id thread id
 * @param csw clover coefficient
 * @param nr_threads_per_DD_block number of threads per domain-decomposition block
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param num_latt_site_var number of variables per lattice site
 * @param block block structure
 * @param sites_to_add _EVEN_SITES, _ODD_SITES or _FULL_SYSTEM
 */
__global__ void cuda_block_oe_vector_PRECISION_scale_6threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                                   cu_cmplx_PRECISION scalar,
                                                                   schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                   double csw, int nr_threads_per_DD_block,
                                                                   int *DD_blocks_to_compute, int num_latt_site_var,
                                                                   block_struct *block, int sites_to_add ) {

  int i, idx, DD_block_id, block_id, cublocks_per_DD_block, cu_block_ID, start;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  cublocks_per_DD_block = nr_threads_per_DD_block / blockDim.x;

  // This serves as a substitute of blockIdx.x, to have a more
  // local and DD-block treatment more independent of the other DD blocks
  cu_block_ID = blockIdx.x % cublocks_per_DD_block;

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in += start;
  //in2 += start;

  int nr_block_even_sites, nr_block_odd_sites;
  nr_block_even_sites = s->num_block_even_sites;
  nr_block_odd_sites = s->num_block_odd_sites;

  // TODO: change the following additions to use cu_csub_PRECISION(...)

  if ( sites_to_add == _EVEN_SITES ) {
    // even
    if ( idx < 6 * nr_block_even_sites ) {
      for ( i = 0; i < 2; i++ ) {

        ( out + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            cu_cmul_PRECISION( ( in + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0], scalar );
      }
    }
  } else if ( sites_to_add == _ODD_SITES ) {
    // odd
    if ( idx < 6 * nr_block_odd_sites ) {
      for ( i = 0; i < 2; i++ ) {

        ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            cu_cmul_PRECISION(
                ( in + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0],
                scalar );
      }
    }
  } else if ( sites_to_add == _FULL_SYSTEM ) {
    // even
    if ( idx < 6 * nr_block_even_sites ) {
      for ( i = 0; i < 2; i++ ) {

        ( out + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            cu_cmul_PRECISION( ( in + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0], scalar );
      }
    }
    // odd
    if ( idx < 6 * nr_block_odd_sites ) {
      for ( i = 0; i < 2; i++ ) {

        ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            cu_cmul_PRECISION(
                ( in + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0],
                scalar );
      }
    }
  }
}


/**
 * out = scalar in on all the sites of the given blocks (launches
 * cuda_block_oe_vector_PRECISION_scale_6threads_opt on a stream).
 *
 * @param out output vector (GPU)
 * @param in input vector (GPU)
 * @param scalar factor
 * @param nr_DD_blocks_to_compute number of blocks to compute
 * @param s Schwarz structure
 * @param l level
 * @param threading thread information
 * @param stream_id index of the CUDA stream in streams
 * @param streams CUDA streams
 * @param color color of the blocks (not used)
 * @param DD_blocks_to_compute_gpu indices of the blocks to compute (GPU)
 * @param DD_blocks_to_compute_cpu indices of the blocks to compute (host, not used)
 */
extern "C" void cuda_block_vector_PRECISION_scale( cuda_vector_PRECISION out, cuda_vector_PRECISION in,
                                                   cu_cmplx_PRECISION scalar, int nr_DD_blocks_to_compute,
                                                   schwarz_PRECISION_struct *s, level_struct *l,
                                                   struct Thread *threading, int stream_id, cudaStream_t *streams,
                                                   int color, int *DD_blocks_to_compute_gpu,
                                                   int *DD_blocks_to_compute_cpu ) {

  if ( nr_DD_blocks_to_compute == 0 ) { return; }

  int nr_threads, nr_threads_per_DD_block, threads_per_cublock;

  nr_threads = ( s->num_block_odd_sites > s->num_block_even_sites ) ? s->num_block_odd_sites
                                                                    : s->num_block_even_sites; // nr sites per DD block
  nr_threads = nr_threads * ( 12 / 2 ); // threads per site
  nr_threads = nr_threads * nr_DD_blocks_to_compute; // nr of DD blocks to compute
  nr_threads_per_DD_block = nr_threads / nr_DD_blocks_to_compute;

  threads_per_cublock = 96;

  cuda_block_oe_vector_PRECISION_scale_6threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock, 0,
                                                      streams[stream_id]>>>(
      out, in, scalar, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
      l->num_lattice_site_var, ( s->cu_s ).block, _FULL_SYSTEM );
}

#endif
