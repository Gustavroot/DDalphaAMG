/**
 * @file
 * Odd-even operators and smoothers of the finest level on the GPU: the odd-even Schur complement and its
 * parts in the componentwise layout (smoother of method 4, GMRES on the Schur complement), the depth-0
 * smoother with the vectors kept on the GPU, and the operator and block solver of the domain-decomposition
 * blocks of the GPU Schwarz smoother (method 2).
 */
#include <mpi.h>

extern "C" {

#define IMPORT_FROM_EXTERN_C
#include "main.h"
#undef IMPORT_FROM_EXTERN_C

#include "profiling.h"
#include "operator.h"
}

#include "cuda_componentwise.h"
#include "cuda_dirac_kernels_componentwise_PRECISION.h"
#include "cuda_complex_cxx.h"
#include "cuda_ghost_PRECISION.h"
#include "cuda_half_ops_PRECISION.h"

#ifdef CUDA_OPT

// this block size is for the full-size Schur complement
constexpr uint diracDefaultBlockSize = 128;

// Pre-definitions of CUDA functions to be called from the CUDA kernels, force inlining on some device functions

// 6 threads, naive

__forceinline__ __device__ void _cuda_block_n_hopping_term_PRECISION_plus_6threads_naive(
    cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start, int amount, schwarz_PRECISION_struct_on_gpu *s,
    int idx, cu_cmplx_PRECISION *buf, int ext_dir, int *gamma_coo, cu_cmplx_PRECISION *gamma_val );
__forceinline__ __device__ void
_cuda_block_n_hopping_term_PRECISION_minus_6threads_naive( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                           int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                           cu_cmplx_PRECISION *buf, int ext_dir );
__global__ void cuda_block_n_hopping_term_PRECISION_plus_6threads_naive(
    cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in, schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
    int nr_threads_per_DD_block, int *DD_blocks_to_compute, int num_latt_site_var, block_struct *block, int ext_dir,
    int amount );
__global__ void cuda_block_n_hopping_term_PRECISION_minus_6threads_naive(
    cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in, schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
    int nr_threads_per_DD_block, int *DD_blocks_to_compute, int num_latt_site_var, block_struct *block, int ext_dir,
    int amount );
__forceinline__ __device__ void _cuda_block_hopping_term_PRECISION_plus_6threads_naive(
    cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start, int amount, schwarz_PRECISION_struct_on_gpu *s,
    int idx, cu_cmplx_PRECISION *buf, int ext_dir, int *gamma_coo, cu_cmplx_PRECISION *gamma_val );
__forceinline__ __device__ void
_cuda_block_hopping_term_PRECISION_minus_6threads_naive( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                         int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                         cu_cmplx_PRECISION *buf, int ext_dir );
__global__ void cuda_block_hopping_term_PRECISION_plus_6threads_naive( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                                       schwarz_PRECISION_struct_on_gpu *s,
                                                                       int thread_id, double csw,
                                                                       int nr_threads_per_DD_block,
                                                                       int *DD_blocks_to_compute, int num_latt_site_var,
                                                                       block_struct *block, int ext_dir, int amount );
__global__ void cuda_block_hopping_term_PRECISION_minus_6threads_naive(
    cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in, schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
    int nr_threads_per_DD_block, int *DD_blocks_to_compute, int num_latt_site_var, block_struct *block, int ext_dir,
    int amount );

// 6 threads, optimized

__forceinline__ __device__ void
_cuda_block_n_hopping_term_PRECISION_plus_6threads_opt( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                        int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                        cu_cmplx_PRECISION *buf, int ext_dir, cu_cmplx_PRECISION *Dgpu,
                                                        int *gamma_coo, cu_cmplx_PRECISION *gamma_val );
__forceinline__ __device__ void
_cuda_block_n_hopping_term_PRECISION_minus_6threads_opt( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                         int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                         cu_cmplx_PRECISION *buf, int ext_dir, cu_cmplx_PRECISION *Dgpu,
                                                         cu_cmplx_PRECISION *gamma_val_loc, int *gamma_coo_loc );
__global__ void cuda_block_n_hopping_term_PRECISION_plus_6threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                                       schwarz_PRECISION_struct_on_gpu *s,
                                                                       int thread_id, double csw,
                                                                       int nr_threads_per_DD_block,
                                                                       int *DD_blocks_to_compute, int num_latt_site_var,
                                                                       block_struct *block, int ext_dir, int amount );
__global__ void cuda_block_n_hopping_term_PRECISION_minus_6threads_opt(
    cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in, schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
    int nr_threads_per_DD_block, int *DD_blocks_to_compute, int num_latt_site_var, block_struct *block, int ext_dir,
    int amount );
__forceinline__ __device__ void
_cuda_block_hopping_term_PRECISION_plus_6threads_opt( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                      int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                      cu_cmplx_PRECISION *buf, int ext_dir, cu_cmplx_PRECISION *Dgpu,
                                                      int *gamma_coo, cu_cmplx_PRECISION *gamma_val );
__forceinline__ __device__ void
_cuda_block_hopping_term_PRECISION_minus_6threads_opt( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                       int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                       cu_cmplx_PRECISION *buf, int ext_dir, cu_cmplx_PRECISION *Dgpu,
                                                       int *gamma_coo, cu_cmplx_PRECISION *gamma_val );
__global__ void cuda_block_hopping_term_PRECISION_plus_6threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                                     schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                     double csw, int nr_threads_per_DD_block,
                                                                     int *DD_blocks_to_compute, int num_latt_site_var,
                                                                     block_struct *block, int ext_dir, int amount );
__global__ void cuda_block_hopping_term_PRECISION_minus_6threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                                      schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                      double csw, int nr_threads_per_DD_block,
                                                                      int *DD_blocks_to_compute, int num_latt_site_var,
                                                                      block_struct *block, int ext_dir, int amount );
__forceinline__ __device__ void _cuda_block_diag_oo_inv_PRECISION_6threads_opt( cu_cmplx_PRECISION *eta,
                                                                                cu_cmplx_PRECISION *phi, int start,
                                                                                schwarz_PRECISION_struct_on_gpu *s,
                                                                                int idx, cu_config_PRECISION *clov_vect,
                                                                                double csw );
__forceinline__ __device__ void _cuda_block_diag_ee_PRECISION_6threads_opt( cu_cmplx_PRECISION *eta,
                                                                            cu_cmplx_PRECISION *phi, int start,
                                                                            schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                                            cu_config_PRECISION *clov_vect,
                                                                            double csw );
__global__ void cuda_block_diag_oo_inv_PRECISION_6threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                               schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                               double csw, int nr_threads_per_DD_block,
                                                               int *DD_blocks_to_compute, int num_latt_site_var,
                                                               block_struct *block );
__global__ void cuda_block_diag_ee_PRECISION_6threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                           schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                           double csw, int nr_threads_per_DD_block,
                                                           int *DD_blocks_to_compute, int num_latt_site_var,
                                                           block_struct *block );
__global__ void cuda_block_oe_vector_PRECISION_saxpy_6threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in1,
                                                                   cu_cmplx_PRECISION *in2, cu_cmplx_PRECISION alpha,
                                                                   schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                   double csw, int nr_threads_per_DD_block,
                                                                   int *DD_blocks_to_compute, int num_latt_site_var,
                                                                   block_struct *block, int sites_to_add );
__global__ void cuda_block_solve_update_6threads_opt( cu_cmplx_PRECISION *phi, cu_cmplx_PRECISION *r,
                                                      cu_cmplx_PRECISION *latest_iter,
                                                      schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
                                                      int kernel_id, int nr_threads_per_DD_block,
                                                      int *DD_blocks_to_compute, int num_latt_site_var,
                                                      block_struct *block );
__global__ void cuda_block_solve_update_12threads_opt( cu_cmplx_PRECISION *phi, cu_cmplx_PRECISION *r,
                                                       cu_cmplx_PRECISION *latest_iter,
                                                       schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
                                                       int kernel_id, int nr_threads_per_DD_block,
                                                       int *DD_blocks_to_compute, int num_latt_site_var,
                                                       block_struct *block );

// 2 threads, optimized

__forceinline__ __device__ void _cuda_block_diag_oo_inv_PRECISION_2threads_opt( cu_cmplx_PRECISION *eta,
                                                                                cu_cmplx_PRECISION *phi, int start,
                                                                                schwarz_PRECISION_struct_on_gpu *s,
                                                                                int idx, cu_config_PRECISION *clov_vect,
                                                                                double csw );
__forceinline__ __device__ void _cuda_block_diag_ee_PRECISION_2threads_opt( cu_cmplx_PRECISION *eta,
                                                                            cu_cmplx_PRECISION *phi, int start,
                                                                            schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                                            cu_config_PRECISION *clov_vect,
                                                                            double csw );
__global__ void cuda_block_diag_oo_inv_PRECISION_2threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                               schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                               double csw, int nr_threads_per_DD_block,
                                                               int *DD_blocks_to_compute, int num_latt_site_var,
                                                               block_struct *block );
__global__ void cuda_block_diag_ee_PRECISION_2threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                           schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                           double csw, int nr_threads_per_DD_block,
                                                           int *DD_blocks_to_compute, int num_latt_site_var,
                                                           block_struct *block );
__forceinline__ __device__ void
_cuda_block_n_hopping_term_PRECISION_plus_2threads_opt( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                        int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                        cu_cmplx_PRECISION *buf, int ext_dir, cu_cmplx_PRECISION *Dgpu,
                                                        int *gamma_coo, cu_cmplx_PRECISION *gamma_val );
__global__ void cuda_block_n_hopping_term_PRECISION_plus_2threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                                       schwarz_PRECISION_struct_on_gpu *s,
                                                                       int thread_id, double csw,
                                                                       int nr_threads_per_DD_block,
                                                                       int *DD_blocks_to_compute, int num_latt_site_var,
                                                                       block_struct *block, int ext_dir, int amount );
__forceinline__ __device__ void
_cuda_block_n_hopping_term_PRECISION_minus_2threads_opt( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                         int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                         cu_cmplx_PRECISION *buf, int ext_dir, cu_cmplx_PRECISION *Dgpu,
                                                         cu_cmplx_PRECISION *gamma_val_loc, int *gamma_coo_loc );
__global__ void cuda_block_n_hopping_term_PRECISION_minus_2threads_opt(
    cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in, schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
    int nr_threads_per_DD_block, int *DD_blocks_to_compute, int num_latt_site_var, block_struct *block, int ext_dir,
    int amount );
__forceinline__ __device__ void
_cuda_block_hopping_term_PRECISION_plus_2threads_opt( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                      int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                      cu_cmplx_PRECISION *buf, int ext_dir, cu_cmplx_PRECISION *Dgpu,
                                                      int *gamma_coo, cu_cmplx_PRECISION *gamma_val );
__global__ void cuda_block_hopping_term_PRECISION_plus_2threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                                     schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                     double csw, int nr_threads_per_DD_block,
                                                                     int *DD_blocks_to_compute, int num_latt_site_var,
                                                                     block_struct *block, int ext_dir, int amount );
__forceinline__ __device__ void
_cuda_block_hopping_term_PRECISION_minus_2threads_opt( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                       int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                       cu_cmplx_PRECISION *buf, int ext_dir, cu_cmplx_PRECISION *Dgpu,
                                                       int *gamma_coo, cu_cmplx_PRECISION *gamma_val );
__global__ void cuda_block_hopping_term_PRECISION_minus_2threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                                      schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                      double csw, int nr_threads_per_DD_block,
                                                                      int *DD_blocks_to_compute, int num_latt_site_var,
                                                                      block_struct *block, int ext_dir, int amount );


//------------------------------------------------------------------------------------------------------------------------------------------

// device functions

/**
 * this function encapsulates code common to the optimized hopping functions (those starting with "_") :
 * computes, for the thread idx, the site of the block, its neighbor in direction ext_dir and the position of
 * the link, and loads the links of the CUDA block into shared memory (outputs through the pointer
 * arguments).
 *
 * @param s Schwarz structure
 * @param ext_dir direction (0..3)
 * @param start first index
 * @param idx thread index within the block
 * @param index index tables of the block sites
 * @param neighbor neighbor table of the blocks
 * @param loc_ind index of the thread within the site
 * @param idx_in_cublock index of the thread within the CUDA block
 * @param k site (output)
 * @param j neighbor site (output)
 * @param i site index within the block (output)
 * @param buf shared-memory buffer
 * @param buf1 part of the shared buffer (output)
 * @param buf2 part of the shared buffer (output)
 * @param Dgpu links of the block staged in shared memory
 * @param ind index table of direction ext_dir (output)
 * @param tps threads per site
 */
__forceinline__ __device__ void _DD_gateway_hopping( schwarz_PRECISION_struct_on_gpu *s, int ext_dir, int start,
                                                     int idx, int ***index, int **neighbor, int *loc_ind,
                                                     int *idx_in_cublock, int *k, int *j, int *i,
                                                     cu_cmplx_PRECISION **buf, cu_cmplx_PRECISION **buf1,
                                                     cu_cmplx_PRECISION **buf2, cu_cmplx_PRECISION **Dgpu, int **ind,
                                                     int tps ) {
  *index = s->oe_index;
  *neighbor = s->op.neighbor_table;
  *loc_ind = idx % tps;
  *idx_in_cublock = idx % blockDim.x;
  *k = 0;
  *j = 0;
  *i = 0;
  *buf += ( *idx_in_cublock / tps ) * 12;
  *buf1 = *buf;
  *buf2 = *buf + 6;
  *Dgpu += ( *idx_in_cublock / tps ) * 9;
  *ind = ( *index )[ext_dir];
}

/**
 * this function encapsulates code common to the optimized hopping functions  (naive variants): offsets into
 * the links and the spinors of the site, and loading of the gamma matrices and links into shared memory
 * (outputs through the pointer arguments).
 *
 * @param s Schwarz structure
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param nr_threads_per_DD_block number of threads per domain-decomposition block
 * @param num_latt_site_var number of variables per lattice site
 * @param idx thread index within the block
 * @param start first index
 * @param int_offset_Dgpu offset into the links (output)
 * @param sites_offset_Dgpu site offset into the links (output)
 * @param out output vector (GPU)
 * @param in input vector (GPU)
 * @param nr_dumps_Dgpu number of loads of links into shared memory
 * @param gamma_coo gamma matrices: coordinates of the nonzero entries (shared memory)
 * @param gamma_val gamma matrices: values of the nonzero entries (shared memory)
 * @param tmp_loc local temporary
 * @param Dgpu_local links in shared memory
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param block block structure
 * @param ext_dir direction (0..3)
 * @param tps threads per site
 */
__forceinline__ __device__ void DD_gateway_hopping( schwarz_PRECISION_struct_on_gpu *s, int *DD_blocks_to_compute,
                                                    int nr_threads_per_DD_block, int num_latt_site_var, int *idx,
                                                    int *start, int *int_offset_Dgpu, int *sites_offset_Dgpu,
                                                    cu_cmplx_PRECISION **out, cu_cmplx_PRECISION **in,
                                                    int *nr_dumps_Dgpu, int **gamma_coo, cu_cmplx_PRECISION **gamma_val,
                                                    cu_cmplx_PRECISION **tmp_loc, cu_cmplx_PRECISION **Dgpu_local,
                                                    int amount, block_struct *block, int ext_dir, int tps ) {
  // tps = CUDA threads per site

  int i, DD_block_id, block_id, cublocks_per_DD_block, cu_block_ID;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = ( *idx ) / nr_threads_per_DD_block;
  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  ( *idx ) = ( *idx ) % nr_threads_per_DD_block;
  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];
  cublocks_per_DD_block = nr_threads_per_DD_block / blockDim.x;
  // This serves as a substitute of blockIdx.x, to have a more
  // local and DD-block treatment more independent of the other DD blocks
  cu_block_ID = blockIdx.x % cublocks_per_DD_block;
  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  ( *start ) = block[block_id].start * num_latt_site_var;
  ( *int_offset_Dgpu ) = ext_dir;
  // This offset is in "units" of nr of lattice sites, and
  // we have to multiply by 9 to get the offset within s->op.Dgpu
  // offset to the beginning of the corresponding DD block

  ( *sites_offset_Dgpu ) = ( nr_threads_per_DD_block / tps ) * block_id;

  // offset to the beginning of the CUDA block within that DD block
  ( *sites_offset_Dgpu ) += ( blockDim.x / tps ) * cu_block_ID;
  ( *out ) += ( *start );
  ( *in ) += ( *start );

  if ( ( ( ( blockDim.x / tps ) * 9 ) % blockDim.x ) == 0 ) {
    ( *nr_dumps_Dgpu ) = ( ( blockDim.x / tps ) * 9 ) / blockDim.x;
  } else {
    ( *nr_dumps_Dgpu ) = ( ( blockDim.x / tps ) * 9 ) / blockDim.x + 1;
  }

  extern __shared__ cu_cmplx_PRECISION shared_data_bare[];
  cu_cmplx_PRECISION *shared_data = shared_data_bare;
  //(*gamma_coo) = (int*)shared_data;
  //shared_data = (cu_cmplx_PRECISION*)((int*)shared_data + 16);
  //(*gamma_val) = shared_data;
  //shared_data = shared_data + 16;
  ( *tmp_loc ) = shared_data;
  shared_data = shared_data + ( 12 / tps ) * blockDim.x;
  ( *Dgpu_local ) = shared_data;

  // loading gamma coordinates into shared memory
  //if( threadIdx.x<16 ){
  //(*gamma_coo)[threadIdx.x] = s->gamma_info_coo[threadIdx.x];
  //(*gamma_coo)[threadIdx.x] = gamma_info_coo_PRECISION[threadIdx.x];
  //}
  // loading gamma values into shared memory
  //if( threadIdx.x<16 ){
  //(*gamma_val)[threadIdx.x] = s->gamma_info_vals[threadIdx.x];
  //(*gamma_val)[threadIdx.x] = gamma_info_vals_PRECISION[threadIdx.x];
  //}

  ( *gamma_val ) = gamma_info_vals_PRECISION;
  ( *gamma_coo ) = gamma_info_coo_PRECISION;

  // initializing to zero a local buffer for temporary computations
  //if(idx < 6*nr_block_even_sites){
  if ( ( *idx ) <
       tps * ( ( amount == _EVEN_SITES ) ? ( s->dir_length_even[ext_dir] ) : ( s->dir_length_odd[ext_dir] ) ) ) {

    for ( i = 0; i < ( 12 / tps ); i++ ) {
      ( *tmp_loc )[threadIdx.x + i * blockDim.x] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
      //(*tmp_loc)[threadIdx.x + blockDim.x] = make_cu_cmplx_PRECISION(0.0,0.0);
    }
  }
}


/**
 * Device part of cuda_block_diag_oo_inv_PRECISION_6threads_opt: eta = D_oo^-1 phi on one odd site of a block
 * (6 threads per site).
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param start first index
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param op_clov_vect clover term of the blocks (vectorized layout)
 * @param csw clover coefficient
 */
__forceinline__ __device__ void
_cuda_block_diag_oo_inv_PRECISION_6threads_opt( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                cu_config_PRECISION *op_clov_vect, double csw ) {
  int local_idx, site_offset, matrx_indx, i, j;
  cu_cmplx_PRECISION *eta_site, *phi_site;
  cu_config_PRECISION *op_clov_vect_site;

  local_idx = idx % 6;
  // this offset is per site and within each CUDA block
  site_offset = ( threadIdx.x / 6 ) * 12;

  eta_site = eta + site_offset;
  phi_site = phi + site_offset;
  op_clov_vect_site = op_clov_vect + ( site_offset / 12 ) * 42;

  eta_site[local_idx] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
  eta_site[6 + local_idx] = make_cu_cmplx_PRECISION( 0.0, 0.0 );

  if ( csw != 0.0 ) {
    // Run over all the sites within this block, and perform: eta = op_clov_vect * phi
    // There are 16 sites per CUDA block, in the case of choosing blockDimx.x equal to 96

    // first compute upper half of vector for each site, then lower half
    for ( i = 0; i < 2; i++ ) {
      // outter loop for matrix*vector double loop unrolled
      for ( j = 0; j < 6; j++ ) {

        // The following index is a mapping from the usual full matrix to the reduced form
        // (i.e. the compressed due to being Hermitian)
        // Usually, in the full form: i*21 + j*6 + local_idx
        if ( local_idx > j ) {
          matrx_indx = 21 - ( 5 - j + 1 ) * ( ( 5 - j + 1 ) + 1 ) / 2 + ( local_idx - j );
        } else if ( local_idx == j ) {
          matrx_indx = 21 - ( 5 - j + 1 ) * ( ( 5 - j + 1 ) + 1 ) / 2;
        } else {
          matrx_indx = 21 - ( 5 - local_idx + 1 ) * ( ( 5 - local_idx + 1 ) + 1 ) / 2 + ( j - local_idx );
        }

        if ( local_idx > j || local_idx == j ) {
          eta_site[6 * i + local_idx] =
              cu_cadd_PRECISION( eta_site[6 * i + local_idx],
                                 cu_cmul_PRECISION( ( op_clov_vect_site + i * 21 )[matrx_indx], phi_site[j + 6 * i] ) );
        } else {
          eta_site[6 * i + local_idx] =
              cu_cadd_PRECISION( eta_site[6 * i + local_idx],
                                 cu_cmul_PRECISION( cu_conj_PRECISION( ( op_clov_vect_site + i * 21 )[matrx_indx] ),
                                                    phi_site[j + 6 * i] ) );
        }
      }
    }
  }
}


/**
 * Device part of cuda_block_diag_oo_inv_PRECISION_2threads_opt: eta = D_oo^-1 phi on one odd site of a block
 * (2 threads per site).
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param start first index
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param op_clov_vect clover term of the blocks (vectorized layout)
 * @param csw clover coefficient
 */
__forceinline__ __device__ void
_cuda_block_diag_oo_inv_PRECISION_2threads_opt( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                cu_config_PRECISION *op_clov_vect, double csw ) {
  int local_idx, site_offset, k, matrx_indx, i, j;
  cu_cmplx_PRECISION *eta_site, *phi_site, *op_clov_vect_site;

  // this offset is per site and within each CUDA block
  site_offset = ( threadIdx.x / 2 ) * 12;

  eta_site = eta + site_offset;
  phi_site = phi + site_offset;
  op_clov_vect_site = op_clov_vect + ( site_offset / 12 ) * 42;

  for ( k = 0; k < 3; k++ ) {

    local_idx = ( idx % 2 ) * 3 + k;

    eta_site[local_idx] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
    eta_site[6 + local_idx] = make_cu_cmplx_PRECISION( 0.0, 0.0 );

    if ( csw != 0.0 ) {
      // Run over all the sites within this block, and perform: eta = op_clov_vect * phi
      // There are 16 sites per CUDA block, in the case of choosing blockDimx.x equal to 96

      // first compute upper half of vector for each site, then lower half
      for ( i = 0; i < 2; i++ ) {
        // outter loop for matrix*vector double loop unrolled
        for ( j = 0; j < 6; j++ ) {

          // The following index is a mapping from the usual full matrix to the reduced form (i.e. the compressed due to being Hermitian)
          // Usually, in the full form: i*21 + j*6 + local_idx
          if ( local_idx > j ) {
            matrx_indx = 21 - ( 5 - j + 1 ) * ( ( 5 - j + 1 ) + 1 ) / 2 + ( local_idx - j );
          } else if ( local_idx == j ) {
            matrx_indx = 21 - ( 5 - j + 1 ) * ( ( 5 - j + 1 ) + 1 ) / 2;
          } else {
            matrx_indx = 21 - ( 5 - local_idx + 1 ) * ( ( 5 - local_idx + 1 ) + 1 ) / 2 + ( j - local_idx );
          }

          if ( local_idx > j || local_idx == j ) {
            eta_site[6 * i + local_idx] = cu_cadd_PRECISION(
                eta_site[6 * i + local_idx],
                cu_cmul_PRECISION( ( op_clov_vect_site + i * 21 )[matrx_indx], phi_site[j + 6 * i] ) );
          } else {
            eta_site[6 * i + local_idx] =
                cu_cadd_PRECISION( eta_site[6 * i + local_idx],
                                   cu_cmul_PRECISION( cu_conj_PRECISION( ( op_clov_vect_site + i * 21 )[matrx_indx] ),
                                                      phi_site[j + 6 * i] ) );
          }
        }
      }
    }
  }
}


/**
 * Device part of cuda_block_diag_ee_PRECISION_6threads_opt: eta = D_ee phi on one even site of a block (6
 * threads per site).
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param start first index
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param op_clov_vect clover term of the blocks (vectorized layout)
 * @param csw clover coefficient
 */
__forceinline__ __device__ void _cuda_block_diag_ee_PRECISION_6threads_opt( cu_cmplx_PRECISION *eta,
                                                                            cu_cmplx_PRECISION *phi, int start,
                                                                            schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                                            cu_config_PRECISION *op_clov_vect,
                                                                            double csw ) {
  int local_idx, site_offset, matrx_indx, i, j;
  cu_cmplx_PRECISION *eta_site, *phi_site;
  cu_config_PRECISION *op_clov_vect_site;

  local_idx = idx % 6;
  // this offset is per site and within each CUDA block
  site_offset = ( threadIdx.x / 6 ) * 12;

  eta_site = eta + site_offset;
  phi_site = phi + site_offset;
  op_clov_vect_site = op_clov_vect + ( site_offset / 12 ) * 42;

  eta_site[local_idx] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
  eta_site[6 + local_idx] = make_cu_cmplx_PRECISION( 0.0, 0.0 );

  if ( csw != 0.0 ) {
    // Run over all the sites within this block, and perform: eta = op_clov_vect * phi
    // There are 16 sites per CUDA block, in the case of choosing blockDimx.x equal to 96

    // first compute upper half of vector for each site, then lower half
    for ( i = 0; i < 2; i++ ) {
      // outter loop for matrix*vector double loop unrolled
      for ( j = 0; j < 6; j++ ) {

        // The following index is a mapping from the usual full matrix to the reduced form (i.e. the compressed due to being Hermitian)
        // Usually, in the full form: i*21 + j*6 + local_idx
        if ( local_idx > j ) {
          matrx_indx = 21 - ( 5 - j + 1 ) * ( ( 5 - j + 1 ) + 1 ) / 2 + ( local_idx - j );
        } else if ( local_idx == j ) {
          matrx_indx = 21 - ( 5 - j + 1 ) * ( ( 5 - j + 1 ) + 1 ) / 2;
        } else {
          matrx_indx = 21 - ( 5 - local_idx + 1 ) * ( ( 5 - local_idx + 1 ) + 1 ) / 2 + ( j - local_idx );
        }

        if ( local_idx > j || local_idx == j ) {
          eta_site[6 * i + local_idx] =
              cu_cadd_PRECISION( eta_site[6 * i + local_idx],
                                 cu_cmul_PRECISION( ( op_clov_vect_site + i * 21 )[matrx_indx], phi_site[j + 6 * i] ) );
        } else {
          eta_site[6 * i + local_idx] =
              cu_cadd_PRECISION( eta_site[6 * i + local_idx],
                                 cu_cmul_PRECISION( cu_conj_PRECISION( ( op_clov_vect_site + i * 21 )[matrx_indx] ),
                                                    phi_site[j + 6 * i] ) );
        }
      }
    }
  }
}


/**
 * Device part of cuda_block_diag_ee_PRECISION_2threads_opt: eta = D_ee phi on one even site of a block (2
 * threads per site).
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param start first index
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param op_clov_vect clover term of the blocks (vectorized layout)
 * @param csw clover coefficient
 */
__forceinline__ __device__ void _cuda_block_diag_ee_PRECISION_2threads_opt( cu_cmplx_PRECISION *eta,
                                                                            cu_cmplx_PRECISION *phi, int start,
                                                                            schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                                            cu_config_PRECISION *op_clov_vect,
                                                                            double csw ) {

  int local_idx, site_offset, k, matrx_indx, i, j;
  cu_cmplx_PRECISION *eta_site, *phi_site;
  cu_config_PRECISION *op_clov_vect_site;

  // this offset is per site and within each CUDA block
  site_offset = ( threadIdx.x / 2 ) * 12;

  eta_site = eta + site_offset;
  phi_site = phi + site_offset;
  op_clov_vect_site = op_clov_vect + ( site_offset / 12 ) * 42;

  for ( k = 0; k < 3; k++ ) {

    local_idx = ( idx % 2 ) * 3 + k;

    eta_site[local_idx] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
    eta_site[6 + local_idx] = make_cu_cmplx_PRECISION( 0.0, 0.0 );

    if ( csw != 0.0 ) {
      // Run over all the sites within this block, and perform: eta = op_clov_vect * phi
      // There are 16 sites per CUDA block, in the case of choosing blockDimx.x equal to 96

      // first compute upper half of vector for each site, then lower half
      for ( i = 0; i < 2; i++ ) {
        // outter loop for matrix*vector double loop unrolled
        for ( j = 0; j < 6; j++ ) {

          // The following index is a mapping from the usual full matrix to the reduced form (i.e. the compressed due to being Hermitian)
          // Usually, in the full form: i*21 + j*6 + local_idx
          if ( local_idx > j ) {
            matrx_indx = 21 - ( 5 - j + 1 ) * ( ( 5 - j + 1 ) + 1 ) / 2 + ( local_idx - j );
          } else if ( local_idx == j ) {
            matrx_indx = 21 - ( 5 - j + 1 ) * ( ( 5 - j + 1 ) + 1 ) / 2;
          } else {
            matrx_indx = 21 - ( 5 - local_idx + 1 ) * ( ( 5 - local_idx + 1 ) + 1 ) / 2 + ( j - local_idx );
          }

          if ( local_idx > j || local_idx == j ) {
            eta_site[6 * i + local_idx] = cu_cadd_PRECISION(
                eta_site[6 * i + local_idx],
                cu_cmul_PRECISION( ( op_clov_vect_site + i * 21 )[matrx_indx], phi_site[j + 6 * i] ) );
          } else {
            eta_site[6 * i + local_idx] =
                cu_cadd_PRECISION( eta_site[6 * i + local_idx],
                                   cu_cmul_PRECISION( cu_conj_PRECISION( ( op_clov_vect_site + i * 21 )[matrx_indx] ),
                                                      phi_site[j + 6 * i] ) );
          }
        }
      }
    }
  }
}


/**
 * Device part of cuda_block_n_hopping_term_PRECISION_plus_6threads_naive for one site of a block: eta +=
 * hopping term from the forward neighbors x+mu in direction ext_dir, inside the block (6 threads per site,
 * links read from global memory).
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param start first index
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param buf shared-memory buffer
 * @param ext_dir direction (0..3)
 * @param gamma_coo gamma matrices: coordinates of the nonzero entries (shared memory)
 * @param gamma_val gamma matrices: values of the nonzero entries (shared memory)
 */
__forceinline__ __device__ void _cuda_block_n_hopping_term_PRECISION_plus_6threads_naive(
    cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start, int amount, schwarz_PRECISION_struct_on_gpu *s,
    int idx, cu_cmplx_PRECISION *buf, int ext_dir, int *gamma_coo, cu_cmplx_PRECISION *gamma_val ) {
  //if amount==0 then even sites, if amount==1 then odd sites, else no oddeven split
  // ext_dir '=' {0,1,2,3} = {T,Z,Y,X}
  int a1, n1, k, j, i, **index, *ind, *neighbor, loc_ind, spin, w, idx_in_cublock;
  cu_cmplx_PRECISION *buf1, *buf2, *leta, *lphi; //eta and phi are already shifted by 'start'
  cu_config_PRECISION *D, *D_pt;
  index = s->oe_index;
  neighbor = s->op.neighbor_table;
  loc_ind = idx % 6;
  idx_in_cublock = idx % blockDim.x;
  k = 0;
  j = 0;
  i = 0;
  buf += ( idx_in_cublock / 6 ) * 12;
  buf1 = buf;
  buf2 = buf + 6;
  D = s->op.D + ( start / 12 ) * 36;
  ind = index[ext_dir];
  if ( amount == _EVEN_SITES ) {
    a1 = 0;
    n1 = s->dir_length_even[ext_dir]; //for the + part
  } else if ( amount == _ODD_SITES ) {
    a1 = s->dir_length_even[ext_dir];
    n1 = a1 + s->dir_length_odd[ext_dir];
  } else {
    a1 = 0;
    n1 = s->dir_length[ext_dir];
  }
  // less threads in charge of this portion of execution, compute contribution due to even sites
  if ( idx < 6 * ( n1 - a1 ) ) {
    i = idx / 6 + a1;
    k = ind[i];
    j = neighbor[4 * k + ext_dir];
    D_pt = D + 36 * k + 9 * ext_dir;

    lphi = phi + 12 * j;
    leta = eta + 12 * k;

    spin = ( loc_ind / 3 ) * 2;

    // prp_T_PRECISION(...)
    buf1[loc_ind] =
        cu_csub_PRECISION( lphi[loc_ind],
                           cu_cmul_PRECISION( ( gamma_val + ext_dir * 4 + spin )[0],
                                              lphi[3 * ( gamma_coo + ext_dir * 4 + spin )[0] + loc_ind % 3] ) );
  }
  __syncthreads();
  if ( idx < 6 * ( n1 - a1 ) ) {
    // nmvm_PRECISION(...), twice
    buf2[loc_ind] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
    for ( w = 0; w < 3; w++ ) {
      buf2[loc_ind] = cu_csub_PRECISION(
          buf2[loc_ind], cu_cmul_PRECISION( D_pt[( loc_ind * 3 ) % 9 + w], buf1[( loc_ind / 3 ) * 3 + w] ) );
    }
  }
  __syncthreads();
  if ( idx < 6 * ( n1 - a1 ) ) {
    // pbp_su3_T_PRECISION(...)
    leta[loc_ind] = cu_csub_PRECISION( leta[loc_ind], buf2[loc_ind] );
    leta[6 + loc_ind] =
        cu_cadd_PRECISION( leta[6 + loc_ind],
                           cu_cmul_PRECISION( ( gamma_val + ext_dir * 4 + spin )[1],
                                              buf2[3 * ( gamma_coo + ext_dir * 4 + spin )[1] + loc_ind % 3] ) );
  }
}


/**
 * Device part of cuda_block_n_hopping_term_PRECISION_plus_2threads_opt for one site of a block: eta +=
 * hopping term from the forward neighbors x+mu in direction ext_dir, inside the block (2 threads per site,
 * links staged in shared memory).
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param start first index
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param buf shared-memory buffer
 * @param ext_dir direction (0..3)
 * @param Dgpu links of the block staged in shared memory
 * @param gamma_coo gamma matrices: coordinates of the nonzero entries (shared memory)
 * @param gamma_val gamma matrices: values of the nonzero entries (shared memory)
 */
__forceinline__ __device__ void
_cuda_block_n_hopping_term_PRECISION_plus_2threads_opt( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                        int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                        cu_cmplx_PRECISION *buf, int ext_dir, cu_cmplx_PRECISION *Dgpu,
                                                        int *gamma_coo, cu_cmplx_PRECISION *gamma_val ) {

  //if amount==0 then even sites, if amount==1 then odd sites, else no oddeven split
  int a1, n1, k, j, i, **index, *ind, *neighbor, loc_ind, spin, w, v, idx_in_cublock;
  cu_cmplx_PRECISION *buf1, *buf2, *leta, *lphi; //eta and phi are already shifted by 'start'

  _DD_gateway_hopping( s, ext_dir, start, idx, &index, &neighbor, &loc_ind, &idx_in_cublock, &k, &j, &i, &buf, &buf1,
                       &buf2, &Dgpu, &ind, 2 );

  if ( amount == _EVEN_SITES ) {
    a1 = 0;
    n1 = s->dir_length_even[ext_dir]; //for the + part
  } else if ( amount == _ODD_SITES ) {
    a1 = s->dir_length_even[ext_dir];
    n1 = a1 + s->dir_length_odd[ext_dir];
  } else {
    a1 = 0;
    n1 = s->dir_length[ext_dir];
  }
  // less threads in charge of this portion of execution, compute contribution due to even sites
  if ( idx < 2 * ( n1 - a1 ) ) {
    // lattice indices
    i = idx / 2 + a1;
    k = ind[i];
    j = neighbor[4 * k + ext_dir];
    // local spinors
    lphi = phi + 12 * j;
    leta = eta + 12 * k;
    // spin within site
    spin = loc_ind * 2;
    // prp_T_PRECISION(...)

    for ( v = 0; v < 3; v++ ) {
      buf1[loc_ind * 3 + v] = cu_csub_PRECISION(
          lphi[loc_ind * 3 + v],
          cu_cmul_PRECISION( ( gamma_val + ext_dir * 4 + spin )[0],
                             lphi[3 * ( gamma_coo + ext_dir * 4 + spin )[0] + ( loc_ind * 3 + v ) % 3] ) );
    }
  }
  //__syncthreads();
  if ( idx < 2 * ( n1 - a1 ) ) {
    // nmvm_PRECISION(...), twice

    for ( v = 0; v < 3; v++ ) {
      buf2[loc_ind * 3 + v] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
      for ( w = 0; w < 3; w++ ) {
        buf2[loc_ind * 3 + v] = cu_csub_PRECISION(
            buf2[loc_ind * 3 + v],
            cu_cmul_PRECISION( Dgpu[( ( loc_ind * 3 + v ) * 3 ) % 9 + w], buf1[( ( loc_ind * 3 + v ) / 3 ) * 3 + w] ) );
      }
    }
  }
  //__syncthreads();
  if ( idx < 6 * ( n1 - a1 ) ) {
    // pbp_su3_T_PRECISION(...)

    for ( v = 0; v < 3; v++ ) {
      leta[loc_ind * 3 + v] = cu_csub_PRECISION( leta[loc_ind * 3 + v], buf2[loc_ind * 3 + v] );
      leta[6 + loc_ind * 3 + v] = cu_cadd_PRECISION(
          leta[6 + loc_ind * 3 + v],
          cu_cmul_PRECISION( ( gamma_val + ext_dir * 4 + spin )[1],
                             buf2[3 * ( gamma_coo + ext_dir * 4 + spin )[1] + ( loc_ind * 3 + v ) % 3] ) );
    }
  }
}


/**
 * Device part of cuda_block_n_hopping_term_PRECISION_plus_6threads_opt for one site of a block: eta +=
 * hopping term from the forward neighbors x+mu in direction ext_dir, inside the block (6 threads per site,
 * links staged in shared memory).
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param start first index
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param buf shared-memory buffer
 * @param ext_dir direction (0..3)
 * @param Dgpu links of the block staged in shared memory
 * @param gamma_coo gamma matrices: coordinates of the nonzero entries (shared memory)
 * @param gamma_val gamma matrices: values of the nonzero entries (shared memory)
 */
__forceinline__ __device__ void
_cuda_block_n_hopping_term_PRECISION_plus_6threads_opt( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                        int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                        cu_cmplx_PRECISION *buf, int ext_dir, cu_cmplx_PRECISION *Dgpu,
                                                        int *gamma_coo, cu_cmplx_PRECISION *gamma_val ) {
  //if amount==0 then even sites, if amount==1 then odd sites, else no oddeven split
  int a1, n1, k, j, i, **index, *ind, *neighbor, loc_ind, spin, w, idx_in_cublock;
  cu_cmplx_PRECISION *buf1, *buf2, *leta, *lphi; //eta and phi are already shifted by 'start'

  _DD_gateway_hopping( s, ext_dir, start, idx, &index, &neighbor, &loc_ind, &idx_in_cublock, &k, &j, &i, &buf, &buf1,
                       &buf2, &Dgpu, &ind, 6 );

  if ( amount == _EVEN_SITES ) {
    a1 = 0;
    n1 = s->dir_length_even[ext_dir]; //for the + part
  } else if ( amount == _ODD_SITES ) {
    a1 = s->dir_length_even[ext_dir];
    n1 = a1 + s->dir_length_odd[ext_dir];
  } else {
    a1 = 0;
    n1 = s->dir_length[ext_dir];
  }
  // less threads in charge of this portion of execution, compute contribution due to even sites
  if ( idx < 6 * ( n1 - a1 ) ) {
    // lattice indices
    i = idx / 6 + a1;
    k = ind[i];
    j = neighbor[4 * k + ext_dir];
    // local spinors
    lphi = phi + 12 * j;
    leta = eta + 12 * k;
    // spin within site
    spin = ( loc_ind / 3 ) * 2;
    // prp_T_PRECISION(...)
    buf1[loc_ind] =
        cu_csub_PRECISION( lphi[loc_ind],
                           cu_cmul_PRECISION( ( gamma_val + ext_dir * 4 + spin )[0],
                                              lphi[3 * ( gamma_coo + ext_dir * 4 + spin )[0] + loc_ind % 3] ) );
  }
  __syncthreads();
  if ( idx < 6 * ( n1 - a1 ) ) {
    // nmvm_PRECISION(...), twice
    buf2[loc_ind] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
    for ( w = 0; w < 3; w++ ) {
      buf2[loc_ind] = cu_csub_PRECISION(
          buf2[loc_ind], cu_cmul_PRECISION( Dgpu[( loc_ind * 3 ) % 9 + w], buf1[( loc_ind / 3 ) * 3 + w] ) );
    }
  }
  __syncthreads();
  if ( idx < 6 * ( n1 - a1 ) ) {
    // pbp_su3_T_PRECISION(...)
    leta[loc_ind] = cu_csub_PRECISION( leta[loc_ind], buf2[loc_ind] );
    leta[6 + loc_ind] =
        cu_cadd_PRECISION( leta[6 + loc_ind],
                           cu_cmul_PRECISION( ( gamma_val + ext_dir * 4 + spin )[1],
                                              buf2[3 * ( gamma_coo + ext_dir * 4 + spin )[1] + loc_ind % 3] ) );
  }
}


/**
 * Device part of cuda_block_n_hopping_term_PRECISION_minus_6threads_naive for one site of a block: eta +=
 * hopping term from the backward neighbors x-mu in direction ext_dir, inside the block (6 threads per site,
 * links read from global memory).
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param start first index
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param buf shared-memory buffer
 * @param ext_dir direction (0..3)
 */
__forceinline__ __device__ void
_cuda_block_n_hopping_term_PRECISION_minus_6threads_naive( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                           int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                           cu_cmplx_PRECISION *buf, int ext_dir ) {
  //if amount==0 then even sites, if amount==1 then odd sites, else no oddeven split
  // dir '=' {0,1,2,3} = {T,Z,Y,X}
  int a1, n1, a2, n2, k = 0, j = 0, i = 0, **index = s->oe_index, *ind, *neighbor = s->op.neighbor_table,
                      loc_ind = idx % 6, spin, w, *gamma_coo, idx_in_cublock = idx % blockDim.x;
  cu_cmplx_PRECISION *gamma_val;

  cu_cmplx_PRECISION *buf1, *buf2;
  buf += ( idx_in_cublock / 6 ) * 12;
  buf1 = buf;
  buf2 = buf + 6;

  cu_config_PRECISION *D = s->op.D + ( start / 12 ) * 36;
  cu_config_PRECISION *D_pt;

  cu_cmplx_PRECISION *leta, *lphi; //eta and phi are already shifted by 'start'

  if ( amount == _EVEN_SITES ) {
    a1 = 0;
    n1 = s->dir_length_even[ext_dir]; //for the + part
    a2 = n1;
    n2 = a2 + s->dir_length_odd[ext_dir]; //for the - part
  } else if ( amount == _ODD_SITES ) {
    a1 = s->dir_length_even[ext_dir];
    n1 = a1 + s->dir_length_odd[ext_dir];
    a2 = 0;
    n2 = a1;
  } else {
    a2 = 0;
    n2 = s->dir_length[ext_dir];
  }

  //a1 = 0; n1 = length_even[mu]+length_odd[mu];
  //a2 = 0; n2 = n1;

  ind = index[ext_dir];

  //and now, compute the contribution due to odd sites
  if ( idx < 6 * ( n2 - a2 ) ) {
    i = idx / 6 + a2;
    k = ind[i];
    j = neighbor[4 * k + ext_dir];
    D_pt = D + 36 * k + 9 * ext_dir;

    lphi = phi + 12 * k;
    leta = eta + 12 * j;

    spin = ( loc_ind / 3 ) * 2;
    //with this setup, gamma_val[0] gives spins 0 and 1, and gamma_val[1] spins 2 and 3
    gamma_val = s->gamma_info_vals + ext_dir * 4 + spin;
    gamma_coo = s->gamma_info_coo + ext_dir * 4 + spin;

    // prn_T_PRECISION(...)
    buf1[loc_ind] =
        cu_cadd_PRECISION( lphi[loc_ind], cu_cmul_PRECISION( gamma_val[0], lphi[3 * gamma_coo[0] + loc_ind % 3] ) );
  }

  __syncthreads();

  if ( idx < 6 * ( n2 - a2 ) ) {
    // nmvmh_PRECISION(...), twice
    buf2[loc_ind] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
    for ( w = 0; w < 3; w++ ) {
      buf2[loc_ind] = cu_csub_PRECISION(
          buf2[loc_ind],
          cu_cmul_PRECISION( cu_conj_PRECISION( D_pt[loc_ind % 3 + w * 3] ), buf1[( loc_ind / 3 ) * 3 + w] ) );
    }
  }

  __syncthreads();

  if ( idx < 6 * ( n2 - a2 ) ) {
    // pbn_su3_T_PRECISION(...)
    leta[loc_ind] = cu_csub_PRECISION( leta[loc_ind], buf2[loc_ind] );
    leta[6 + loc_ind] =
        cu_csub_PRECISION( leta[6 + loc_ind], cu_cmul_PRECISION( gamma_val[1], buf2[3 * gamma_coo[1] + loc_ind % 3] ) );
  }
}


/**
 * Device part of cuda_block_n_hopping_term_PRECISION_minus_2threads_opt for one site of a block: eta +=
 * hopping term from the backward neighbors x-mu in direction ext_dir, inside the block (2 threads per site,
 * links staged in shared memory).
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param start first index
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param buf shared-memory buffer
 * @param ext_dir direction (0..3)
 * @param Dgpu links of the block staged in shared memory
 * @param gamma_val_loc gamma matrices: values (shared memory)
 * @param gamma_coo_loc gamma matrices: coordinates (shared memory)
 */
__forceinline__ __device__ void
_cuda_block_n_hopping_term_PRECISION_minus_2threads_opt( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                         int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                         cu_cmplx_PRECISION *buf, int ext_dir, cu_cmplx_PRECISION *Dgpu,
                                                         cu_cmplx_PRECISION *gamma_val_loc, int *gamma_coo_loc ) {
  //if amount==0 then even sites, if amount==1 then odd sites, else no oddeven split
  int a1, n1, a2, n2, k, j, i, **index, *ind, *neighbor, loc_ind, spin, w, v, idx_in_cublock;
  cu_cmplx_PRECISION *buf1, *buf2, *leta, *lphi; //eta and phi are already shifted by 'start'

  _DD_gateway_hopping( s, ext_dir, start, idx, &index, &neighbor, &loc_ind, &idx_in_cublock, &k, &j, &i, &buf, &buf1,
                       &buf2, &Dgpu, &ind, 2 );

  if ( amount == _EVEN_SITES ) {
    a1 = 0;
    n1 = s->dir_length_even[ext_dir]; //for the + part
    a2 = n1;
    n2 = a2 + s->dir_length_odd[ext_dir]; //for the - part
  } else if ( amount == _ODD_SITES ) {
    a1 = s->dir_length_even[ext_dir];
    n1 = a1 + s->dir_length_odd[ext_dir];
    a2 = 0;
    n2 = a1;
  } else {
    a2 = 0;
    n2 = s->dir_length[ext_dir];
  }
  //and now, compute the contribution due to odd sites
  if ( idx < 2 * ( n2 - a2 ) ) {
    // lattice site indices
    i = idx / 2 + a2;
    k = ind[i];
    j = neighbor[4 * k + ext_dir];
    // site spinors
    lphi = phi + 12 * k;
    leta = eta + 12 * j;
    // sub-site spin
    spin = loc_ind * 2;
    // prn_T_PRECISION(...)

    for ( v = 0; v < 3; v++ ) {
      buf1[loc_ind * 3 + v] = cu_cadd_PRECISION(
          lphi[loc_ind * 3 + v],
          cu_cmul_PRECISION( ( gamma_val_loc + ext_dir * 4 + spin )[0],
                             lphi[3 * ( gamma_coo_loc + ext_dir * 4 + spin )[0] + ( loc_ind * 3 + v ) % 3] ) );
    }
  }
  //__syncthreads();
  if ( idx < 2 * ( n2 - a2 ) ) {
    // nmvmh_PRECISION(...), twice

    for ( v = 0; v < 3; v++ ) {
      buf2[loc_ind * 3 + v] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
      for ( w = 0; w < 3; w++ ) {
        buf2[loc_ind * 3 + v] =
            cu_csub_PRECISION( buf2[loc_ind * 3 + v],
                               cu_cmul_PRECISION( cu_conj_PRECISION( Dgpu[( loc_ind * 3 + v ) % 3 + w * 3] ),
                                                  buf1[( ( loc_ind * 3 + v ) / 3 ) * 3 + w] ) );
      }
    }
  }
  //__syncthreads();
  if ( idx < 2 * ( n2 - a2 ) ) {
    // pbn_su3_T_PRECISION(...)

    for ( v = 0; v < 3; v++ ) {
      leta[loc_ind * 3 + v] = cu_csub_PRECISION( leta[loc_ind * 3 + v], buf2[loc_ind * 3 + v] );
      leta[6 + loc_ind * 3 + v] = cu_csub_PRECISION(
          leta[6 + loc_ind * 3 + v],
          cu_cmul_PRECISION( ( gamma_val_loc + ext_dir * 4 + spin )[1],
                             buf2[3 * ( gamma_coo_loc + ext_dir * 4 + spin )[1] + ( loc_ind * 3 + v ) % 3] ) );
    }
  }
}


/**
 * Device part of cuda_block_n_hopping_term_PRECISION_minus_6threads_opt for one site of a block: eta +=
 * hopping term from the backward neighbors x-mu in direction ext_dir, inside the block (6 threads per site,
 * links staged in shared memory).
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param start first index
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param buf shared-memory buffer
 * @param ext_dir direction (0..3)
 * @param Dgpu links of the block staged in shared memory
 * @param gamma_val_loc gamma matrices: values (shared memory)
 * @param gamma_coo_loc gamma matrices: coordinates (shared memory)
 */
__forceinline__ __device__ void
_cuda_block_n_hopping_term_PRECISION_minus_6threads_opt( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                         int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                         cu_cmplx_PRECISION *buf, int ext_dir, cu_cmplx_PRECISION *Dgpu,
                                                         cu_cmplx_PRECISION *gamma_val_loc, int *gamma_coo_loc ) {
  //if amount==0 then even sites, if amount==1 then odd sites, else no oddeven split
  int a1, n1, a2, n2, k, j, i, **index, *ind, *neighbor, loc_ind, spin, w, idx_in_cublock;
  cu_cmplx_PRECISION *buf1, *buf2, *leta, *lphi; //eta and phi are already shifted by 'start'

  _DD_gateway_hopping( s, ext_dir, start, idx, &index, &neighbor, &loc_ind, &idx_in_cublock, &k, &j, &i, &buf, &buf1,
                       &buf2, &Dgpu, &ind, 6 );

  if ( amount == _EVEN_SITES ) {
    a1 = 0;
    n1 = s->dir_length_even[ext_dir]; //for the + part
    a2 = n1;
    n2 = a2 + s->dir_length_odd[ext_dir]; //for the - part
  } else if ( amount == _ODD_SITES ) {
    a1 = s->dir_length_even[ext_dir];
    n1 = a1 + s->dir_length_odd[ext_dir];
    a2 = 0;
    n2 = a1;
  } else {
    a2 = 0;
    n2 = s->dir_length[ext_dir];
  }
  //and now, compute the contribution due to odd sites
  if ( idx < 6 * ( n2 - a2 ) ) {
    // lattice site indices
    i = idx / 6 + a2;
    k = ind[i];
    j = neighbor[4 * k + ext_dir];
    // site spinors
    lphi = phi + 12 * k;
    leta = eta + 12 * j;
    // sub-site spin
    spin = ( loc_ind / 3 ) * 2;
    // prn_T_PRECISION(...)
    buf1[loc_ind] =
        cu_cadd_PRECISION( lphi[loc_ind],
                           cu_cmul_PRECISION( ( gamma_val_loc + ext_dir * 4 + spin )[0],
                                              lphi[3 * ( gamma_coo_loc + ext_dir * 4 + spin )[0] + loc_ind % 3] ) );
  }
  __syncthreads();
  if ( idx < 6 * ( n2 - a2 ) ) {
    // nmvmh_PRECISION(...), twice
    buf2[loc_ind] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
    for ( w = 0; w < 3; w++ ) {
      buf2[loc_ind] = cu_csub_PRECISION(
          buf2[loc_ind],
          cu_cmul_PRECISION( cu_conj_PRECISION( Dgpu[loc_ind % 3 + w * 3] ), buf1[( loc_ind / 3 ) * 3 + w] ) );
    }
  }
  __syncthreads();
  if ( idx < 6 * ( n2 - a2 ) ) {
    // pbn_su3_T_PRECISION(...)
    leta[loc_ind] = cu_csub_PRECISION( leta[loc_ind], buf2[loc_ind] );
    leta[6 + loc_ind] =
        cu_csub_PRECISION( leta[6 + loc_ind],
                           cu_cmul_PRECISION( ( gamma_val_loc + ext_dir * 4 + spin )[1],
                                              buf2[3 * ( gamma_coo_loc + ext_dir * 4 + spin )[1] + loc_ind % 3] ) );
  }
}


/**
 * Device part of cuda_block_hopping_term_PRECISION_plus_6threads_naive for one site of a block: eta -=
 * hopping term from the forward neighbors x+mu in direction ext_dir, inside the block (6 threads per site,
 * links read from global memory).
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param start first index
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param buf shared-memory buffer
 * @param ext_dir direction (0..3)
 * @param gamma_coo gamma matrices: coordinates of the nonzero entries (shared memory)
 * @param gamma_val gamma matrices: values of the nonzero entries (shared memory)
 */
__forceinline__ __device__ void _cuda_block_hopping_term_PRECISION_plus_6threads_naive(
    cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start, int amount, schwarz_PRECISION_struct_on_gpu *s,
    int idx, cu_cmplx_PRECISION *buf, int ext_dir, int *gamma_coo, cu_cmplx_PRECISION *gamma_val ) {
  //if amount==0 then even sites, if amount==1 then odd sites, else no oddeven split
  // dir '=' {0,1,2,3} = {T,Z,Y,X}
  int a1, n1, k = 0, j = 0, i = 0, **index = s->oe_index, *ind, *neighbor = s->op.neighbor_table, loc_ind = idx % 6,
              spin, w, idx_in_cublock = idx % blockDim.x;

  cu_cmplx_PRECISION *buf1, *buf2;
  buf += ( idx_in_cublock / 6 ) * 12;
  buf1 = buf;
  buf2 = buf + 6;

  cu_config_PRECISION *D = s->op.D + ( start / 12 ) * 36;
  cu_config_PRECISION *D_pt;

  cu_cmplx_PRECISION *leta, *lphi; //eta and phi are already shifted by 'start'

  if ( amount == _EVEN_SITES ) {
    a1 = 0;
    n1 = s->dir_length_even[ext_dir]; //for the + part
  } else if ( amount == _ODD_SITES ) {
    a1 = s->dir_length_even[ext_dir];
    n1 = a1 + s->dir_length_odd[ext_dir];
  } else {
    a1 = 0;
    n1 = s->dir_length[ext_dir];
  }

  ind = index[ext_dir];

  // less threads in charge of this portion of execution, compute contribution due to even sites
  if ( idx < 6 * ( n1 - a1 ) ) {
    i = idx / 6 + a1;
    k = ind[i];
    j = neighbor[4 * k + ext_dir];
    D_pt = D + 36 * k + 9 * ext_dir;

    lphi = phi + 12 * j;
    leta = eta + 12 * k;

    spin = ( loc_ind / 3 ) * 2;

    // prp_T_PRECISION(...)
    buf1[loc_ind] =
        cu_csub_PRECISION( lphi[loc_ind],
                           cu_cmul_PRECISION( ( gamma_val + ext_dir * 4 + spin )[0],
                                              lphi[3 * ( gamma_coo + ext_dir * 4 + spin )[0] + loc_ind % 3] ) );
  }
  __syncthreads();
  if ( idx < 6 * ( n1 - a1 ) ) {
    // mvm_PRECISION(...), twice
    buf2[loc_ind] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
    for ( w = 0; w < 3; w++ ) {
      buf2[loc_ind] = cu_cadd_PRECISION(
          buf2[loc_ind], cu_cmul_PRECISION( D_pt[( loc_ind * 3 ) % 9 + w], buf1[( loc_ind / 3 ) * 3 + w] ) );
    }
  }
  __syncthreads();
  if ( idx < 6 * ( n1 - a1 ) ) {
    // pbp_su3_T_PRECISION(...)
    leta[loc_ind] = cu_csub_PRECISION( leta[loc_ind], buf2[loc_ind] );
    leta[6 + loc_ind] =
        cu_cadd_PRECISION( leta[6 + loc_ind],
                           cu_cmul_PRECISION( ( gamma_val + ext_dir * 4 + spin )[1],
                                              buf2[3 * ( gamma_coo + ext_dir * 4 + spin )[1] + loc_ind % 3] ) );
  }
}


/**
 * Device part of cuda_block_hopping_term_PRECISION_plus_2threads_opt for one site of a block: eta -= hopping
 * term from the forward neighbors x+mu in direction ext_dir, inside the block (2 threads per site, links
 * staged in shared memory).
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param start first index
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param buf shared-memory buffer
 * @param ext_dir direction (0..3)
 * @param Dgpu links of the block staged in shared memory
 * @param gamma_coo gamma matrices: coordinates of the nonzero entries (shared memory)
 * @param gamma_val gamma matrices: values of the nonzero entries (shared memory)
 */
__forceinline__ __device__ void
_cuda_block_hopping_term_PRECISION_plus_2threads_opt( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                      int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                      cu_cmplx_PRECISION *buf, int ext_dir, cu_cmplx_PRECISION *Dgpu,
                                                      int *gamma_coo, cu_cmplx_PRECISION *gamma_val ) {

  //if amount==0 then even sites, if amount==1 then odd sites, else no oddeven split
  int a1, n1, k, j, i, **index, *ind, *neighbor, loc_ind, spin, w, v, idx_in_cublock;
  cu_cmplx_PRECISION *buf1, *buf2, *leta, *lphi; //eta and phi are already shifted by 'start'

  _DD_gateway_hopping( s, ext_dir, start, idx, &index, &neighbor, &loc_ind, &idx_in_cublock, &k, &j, &i, &buf, &buf1,
                       &buf2, &Dgpu, &ind, 2 );

  if ( amount == _EVEN_SITES ) {
    a1 = 0;
    n1 = s->dir_length_even[ext_dir]; //for the + part
  } else if ( amount == _ODD_SITES ) {
    a1 = s->dir_length_even[ext_dir];
    n1 = a1 + s->dir_length_odd[ext_dir];
  } else {
    a1 = 0;
    n1 = s->dir_length[ext_dir];
  }
  // less threads in charge of this portion of execution, compute contribution due to even sites
  if ( idx < 2 * ( n1 - a1 ) ) {
    // lattice site indices
    i = idx / 2 + a1;
    k = ind[i];
    j = neighbor[4 * k + ext_dir];
    // site spinors
    lphi = phi + 12 * j;
    leta = eta + 12 * k;
    // sub-site spin
    spin = loc_ind * 2;
    // prp_T_PRECISION(...)

    for ( v = 0; v < 3; v++ ) {
      buf1[loc_ind * 3 + v] = cu_csub_PRECISION(
          lphi[loc_ind * 3 + v],
          cu_cmul_PRECISION( ( gamma_val + ext_dir * 4 + spin )[0],
                             lphi[3 * ( gamma_coo + ext_dir * 4 + spin )[0] + ( loc_ind * 3 + v ) % 3] ) );
    }
  }
  //__syncthreads();
  if ( idx < 2 * ( n1 - a1 ) ) {
    // mvm_PRECISION(...), twice

    for ( v = 0; v < 3; v++ ) {
      buf2[loc_ind * 3 + v] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
      for ( w = 0; w < 3; w++ ) {
        buf2[loc_ind * 3 + v] = cu_cadd_PRECISION(
            buf2[loc_ind * 3 + v],
            cu_cmul_PRECISION( Dgpu[( ( loc_ind * 3 + v ) * 3 ) % 9 + w], buf1[( ( loc_ind * 3 + v ) / 3 ) * 3 + w] ) );
      }
    }
  }
  //__syncthreads();
  if ( idx < 2 * ( n1 - a1 ) ) {
    // pbp_su3_T_PRECISION(...)

    for ( v = 0; v < 3; v++ ) {
      leta[loc_ind * 3 + v] = cu_csub_PRECISION( leta[loc_ind * 3 + v], buf2[loc_ind * 3 + v] );
      leta[6 + loc_ind * 3 + v] = cu_cadd_PRECISION(
          leta[6 + loc_ind * 3 + v],
          cu_cmul_PRECISION( ( gamma_val + ext_dir * 4 + spin )[1],
                             buf2[3 * ( gamma_coo + ext_dir * 4 + spin )[1] + ( loc_ind * 3 + v ) % 3] ) );
    }
  }
}


/**
 * Device part of cuda_block_hopping_term_PRECISION_plus_6threads_opt for one site of a block: eta -= hopping
 * term from the forward neighbors x+mu in direction ext_dir, inside the block (6 threads per site, links
 * staged in shared memory).
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param start first index
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param buf shared-memory buffer
 * @param ext_dir direction (0..3)
 * @param Dgpu links of the block staged in shared memory
 * @param gamma_coo gamma matrices: coordinates of the nonzero entries (shared memory)
 * @param gamma_val gamma matrices: values of the nonzero entries (shared memory)
 */
__forceinline__ __device__ void
_cuda_block_hopping_term_PRECISION_plus_6threads_opt( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                      int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                      cu_cmplx_PRECISION *buf, int ext_dir, cu_cmplx_PRECISION *Dgpu,
                                                      int *gamma_coo, cu_cmplx_PRECISION *gamma_val ) {

  //if amount==0 then even sites, if amount==1 then odd sites, else no oddeven split
  int a1, n1, k, j, i, **index, *ind, *neighbor, loc_ind, spin, w, idx_in_cublock;
  cu_cmplx_PRECISION *buf1, *buf2, *leta, *lphi; //eta and phi are already shifted by 'start'

  _DD_gateway_hopping( s, ext_dir, start, idx, &index, &neighbor, &loc_ind, &idx_in_cublock, &k, &j, &i, &buf, &buf1,
                       &buf2, &Dgpu, &ind, 6 );

  if ( amount == _EVEN_SITES ) {
    a1 = 0;
    n1 = s->dir_length_even[ext_dir]; //for the + part
  } else if ( amount == _ODD_SITES ) {
    a1 = s->dir_length_even[ext_dir];
    n1 = a1 + s->dir_length_odd[ext_dir];
  } else {
    a1 = 0;
    n1 = s->dir_length[ext_dir];
  }
  // less threads in charge of this portion of execution, compute contribution due to even sites
  if ( idx < 6 * ( n1 - a1 ) ) {
    // lattice site indices
    i = idx / 6 + a1;
    k = ind[i];
    j = neighbor[4 * k + ext_dir];
    // site spinors
    lphi = phi + 12 * j;
    leta = eta + 12 * k;
    // sub-site spin
    spin = ( loc_ind / 3 ) * 2;
    // prp_T_PRECISION(...)
    buf1[loc_ind] =
        cu_csub_PRECISION( lphi[loc_ind],
                           cu_cmul_PRECISION( ( gamma_val + ext_dir * 4 + spin )[0],
                                              lphi[3 * ( gamma_coo + ext_dir * 4 + spin )[0] + loc_ind % 3] ) );
  }
  __syncthreads();
  if ( idx < 6 * ( n1 - a1 ) ) {
    // mvm_PRECISION(...), twice
    buf2[loc_ind] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
    for ( w = 0; w < 3; w++ ) {
      buf2[loc_ind] = cu_cadd_PRECISION(
          buf2[loc_ind], cu_cmul_PRECISION( Dgpu[( loc_ind * 3 ) % 9 + w], buf1[( loc_ind / 3 ) * 3 + w] ) );
    }
  }
  __syncthreads();
  if ( idx < 6 * ( n1 - a1 ) ) {
    // pbp_su3_T_PRECISION(...)
    leta[loc_ind] = cu_csub_PRECISION( leta[loc_ind], buf2[loc_ind] );
    leta[6 + loc_ind] =
        cu_cadd_PRECISION( leta[6 + loc_ind],
                           cu_cmul_PRECISION( ( gamma_val + ext_dir * 4 + spin )[1],
                                              buf2[3 * ( gamma_coo + ext_dir * 4 + spin )[1] + loc_ind % 3] ) );
  }
}


/**
 * Device part of cuda_block_hopping_term_PRECISION_minus_6threads_naive for one site of a block: eta -=
 * hopping term from the backward neighbors x-mu in direction ext_dir, inside the block (6 threads per site,
 * links read from global memory).
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param start first index
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param buf shared-memory buffer
 * @param ext_dir direction (0..3)
 */
__forceinline__ __device__ void
_cuda_block_hopping_term_PRECISION_minus_6threads_naive( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                         int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                         cu_cmplx_PRECISION *buf, int ext_dir ) {

  //if amount==0 then even sites, if amount==1 then odd sites, else no oddeven split

  // dir '=' {0,1,2,3} = {T,Z,Y,X}
  int a1, n1, a2, n2, k = 0, j = 0, i = 0, **index = s->oe_index, *ind, *neighbor = s->op.neighbor_table,
                      loc_ind = idx % 6, spin, w, *gamma_coo, idx_in_cublock = idx % blockDim.x;
  cu_cmplx_PRECISION *gamma_val;
  cu_cmplx_PRECISION *buf1, *buf2;

  buf += ( idx_in_cublock / 6 ) * 12;
  buf1 = buf;
  buf2 = buf + 6;

  cu_config_PRECISION *D = s->op.D + ( start / 12 ) * 36;
  cu_config_PRECISION *D_pt;

  cu_cmplx_PRECISION *leta, *lphi; //eta and phi are already shifted by 'start'

  if ( amount == _EVEN_SITES ) {
    a1 = 0;
    n1 = s->dir_length_even[ext_dir]; //for the + part
    a2 = n1;
    n2 = a2 + s->dir_length_odd[ext_dir]; //for the - part
  } else if ( amount == _ODD_SITES ) {
    a1 = s->dir_length_even[ext_dir];
    n1 = a1 + s->dir_length_odd[ext_dir];
    a2 = 0;
    n2 = a1;
  } else {
    a2 = 0;
    n2 = s->dir_length[ext_dir];
  }

  ind = index[ext_dir];

  //and now, compute the contribution due to odd sites
  if ( idx < 6 * ( n2 - a2 ) ) {
    i = idx / 6 + a2;
    k = ind[i];
    j = neighbor[4 * k + ext_dir];
    D_pt = D + 36 * k + 9 * ext_dir;

    lphi = phi + 12 * k;
    leta = eta + 12 * j;

    spin = ( loc_ind / 3 ) * 2;
    //with this setup, gamma_val[0] gives spins 0 and 1, and gamma_val[1] spins 2 and 3
    gamma_val = s->gamma_info_vals + ext_dir * 4 + spin;
    gamma_coo = s->gamma_info_coo + ext_dir * 4 + spin;

    // prn_T_PRECISION(...)
    buf1[loc_ind] =
        cu_cadd_PRECISION( lphi[loc_ind], cu_cmul_PRECISION( gamma_val[0], lphi[3 * gamma_coo[0] + loc_ind % 3] ) );
  }
  __syncthreads();
  if ( idx < 6 * ( n2 - a2 ) ) {
    // mvmh_PRECISION(...), twice
    buf2[loc_ind] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
    for ( w = 0; w < 3; w++ ) {
      buf2[loc_ind] = cu_cadd_PRECISION(
          buf2[loc_ind],
          cu_cmul_PRECISION( cu_conj_PRECISION( D_pt[loc_ind % 3 + w * 3] ), buf1[( loc_ind / 3 ) * 3 + w] ) );
    }
  }
  __syncthreads();
  if ( idx < 6 * ( n2 - a2 ) ) {
    // pbn_su3_T_PRECISION(...)
    leta[loc_ind] = cu_csub_PRECISION( leta[loc_ind], buf2[loc_ind] );
    leta[6 + loc_ind] =
        cu_csub_PRECISION( leta[6 + loc_ind], cu_cmul_PRECISION( gamma_val[1], buf2[3 * gamma_coo[1] + loc_ind % 3] ) );
  }
}


/**
 * Device part of cuda_block_hopping_term_PRECISION_minus_2threads_opt for one site of a block: eta -=
 * hopping term from the backward neighbors x-mu in direction ext_dir, inside the block (2 threads per site,
 * links staged in shared memory).
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param start first index
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param buf shared-memory buffer
 * @param ext_dir direction (0..3)
 * @param Dgpu links of the block staged in shared memory
 * @param gamma_coo gamma matrices: coordinates of the nonzero entries (shared memory)
 * @param gamma_val gamma matrices: values of the nonzero entries (shared memory)
 */
__forceinline__ __device__ void
_cuda_block_hopping_term_PRECISION_minus_2threads_opt( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                       int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                       cu_cmplx_PRECISION *buf, int ext_dir, cu_cmplx_PRECISION *Dgpu,
                                                       int *gamma_coo, cu_cmplx_PRECISION *gamma_val ) {

  //if amount==0 then even sites, if amount==1 then odd sites, else no oddeven split
  int a1, n1, a2, n2, k, j, i, **index, *ind, *neighbor, loc_ind, spin, w, v, idx_in_cublock;
  cu_cmplx_PRECISION *buf1, *buf2, *leta, *lphi; //eta and phi are already shifted by 'start'

  _DD_gateway_hopping( s, ext_dir, start, idx, &index, &neighbor, &loc_ind, &idx_in_cublock, &k, &j, &i, &buf, &buf1,
                       &buf2, &Dgpu, &ind, 2 );

  if ( amount == _EVEN_SITES ) {
    a1 = 0;
    n1 = s->dir_length_even[ext_dir]; //for the + part
    a2 = n1;
    n2 = a2 + s->dir_length_odd[ext_dir]; //for the - part
  } else if ( amount == _ODD_SITES ) {
    a1 = s->dir_length_even[ext_dir];
    n1 = a1 + s->dir_length_odd[ext_dir];
    a2 = 0;
    n2 = a1;
  } else {
    a2 = 0;
    n2 = s->dir_length[ext_dir];
  }
  //and now, compute the contribution due to odd sites
  if ( idx < 2 * ( n2 - a2 ) ) {
    // lattice site indices
    i = idx / 2 + a2;
    k = ind[i];
    j = neighbor[4 * k + ext_dir];
    // site spinors
    lphi = phi + 12 * k;
    leta = eta + 12 * j;
    // sub-site spin
    spin = loc_ind * 2;
    // prn_T_PRECISION(...)

    for ( v = 0; v < 3; v++ ) {
      buf1[loc_ind * 3 + v] = cu_cadd_PRECISION(
          lphi[loc_ind * 3 + v],
          cu_cmul_PRECISION( ( gamma_val + ext_dir * 4 + spin )[0],
                             lphi[3 * ( gamma_coo + ext_dir * 4 + spin )[0] + ( loc_ind * 3 + v ) % 3] ) );
    }
  }
  //__syncthreads();
  if ( idx < 2 * ( n2 - a2 ) ) {
    // mvmh_PRECISION(...), twice

    for ( v = 0; v < 3; v++ ) {
      buf2[loc_ind * 3 + v] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
      for ( w = 0; w < 3; w++ ) {
        buf2[loc_ind * 3 + v] =
            cu_cadd_PRECISION( buf2[loc_ind * 3 + v],
                               cu_cmul_PRECISION( cu_conj_PRECISION( Dgpu[( loc_ind * 3 + v ) % 3 + w * 3] ),
                                                  buf1[( ( loc_ind * 3 + v ) / 3 ) * 3 + w] ) );
      }
    }
  }
  //__syncthreads();
  if ( idx < 2 * ( n2 - a2 ) ) {
    // pbn_su3_T_PRECISION(...)

    for ( v = 0; v < 3; v++ ) {
      leta[loc_ind * 3 + v] = cu_csub_PRECISION( leta[loc_ind * 3 + v], buf2[loc_ind * 3 + v] );
      leta[6 + loc_ind * 3 + v] = cu_csub_PRECISION(
          leta[6 + loc_ind * 3 + v],
          cu_cmul_PRECISION( ( gamma_val + ext_dir * 4 + spin )[1],
                             buf2[3 * ( gamma_coo + ext_dir * 4 + spin )[1] + ( loc_ind * 3 + v ) % 3] ) );
    }
  }
}


/**
 * Device part of cuda_block_hopping_term_PRECISION_minus_6threads_opt for one site of a block: eta -=
 * hopping term from the backward neighbors x-mu in direction ext_dir, inside the block (6 threads per site,
 * links staged in shared memory).
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param start first index
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param buf shared-memory buffer
 * @param ext_dir direction (0..3)
 * @param Dgpu links of the block staged in shared memory
 * @param gamma_coo gamma matrices: coordinates of the nonzero entries (shared memory)
 * @param gamma_val gamma matrices: values of the nonzero entries (shared memory)
 */
__forceinline__ __device__ void
_cuda_block_hopping_term_PRECISION_minus_6threads_opt( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                       int amount, schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                       cu_cmplx_PRECISION *buf, int ext_dir, cu_cmplx_PRECISION *Dgpu,
                                                       int *gamma_coo, cu_cmplx_PRECISION *gamma_val ) {

  //if amount==0 then even sites, if amount==1 then odd sites, else no oddeven split
  int a1, n1, a2, n2, k, j, i, **index, *ind, *neighbor, loc_ind, spin, w, idx_in_cublock;
  cu_cmplx_PRECISION *buf1, *buf2, *leta, *lphi; //eta and phi are already shifted by 'start'

  _DD_gateway_hopping( s, ext_dir, start, idx, &index, &neighbor, &loc_ind, &idx_in_cublock, &k, &j, &i, &buf, &buf1,
                       &buf2, &Dgpu, &ind, 6 );

  if ( amount == _EVEN_SITES ) {
    a1 = 0;
    n1 = s->dir_length_even[ext_dir]; //for the + part
    a2 = n1;
    n2 = a2 + s->dir_length_odd[ext_dir]; //for the - part
  } else if ( amount == _ODD_SITES ) {
    a1 = s->dir_length_even[ext_dir];
    n1 = a1 + s->dir_length_odd[ext_dir];
    a2 = 0;
    n2 = a1;
  } else {
    a2 = 0;
    n2 = s->dir_length[ext_dir];
  }
  //and now, compute the contribution due to odd sites
  if ( idx < 6 * ( n2 - a2 ) ) {
    // lattice site indices
    i = idx / 6 + a2;
    k = ind[i];
    j = neighbor[4 * k + ext_dir];
    // site spinors
    lphi = phi + 12 * k;
    leta = eta + 12 * j;
    // sub-site spin
    spin = ( loc_ind / 3 ) * 2;
    // prn_T_PRECISION(...)
    buf1[loc_ind] =
        cu_cadd_PRECISION( lphi[loc_ind],
                           cu_cmul_PRECISION( ( gamma_val + ext_dir * 4 + spin )[0],
                                              lphi[3 * ( gamma_coo + ext_dir * 4 + spin )[0] + loc_ind % 3] ) );
  }
  __syncthreads();
  if ( idx < 6 * ( n2 - a2 ) ) {
    // mvmh_PRECISION(...), twice
    buf2[loc_ind] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
    for ( w = 0; w < 3; w++ ) {
      buf2[loc_ind] = cu_cadd_PRECISION(
          buf2[loc_ind],
          cu_cmul_PRECISION( cu_conj_PRECISION( Dgpu[loc_ind % 3 + w * 3] ), buf1[( loc_ind / 3 ) * 3 + w] ) );
    }
  }
  __syncthreads();
  if ( idx < 6 * ( n2 - a2 ) ) {
    // pbn_su3_T_PRECISION(...)
    leta[loc_ind] = cu_csub_PRECISION( leta[loc_ind], buf2[loc_ind] );
    leta[6 + loc_ind] =
        cu_csub_PRECISION( leta[6 + loc_ind],
                           cu_cmul_PRECISION( ( gamma_val + ext_dir * 4 + spin )[1],
                                              buf2[3 * ( gamma_coo + ext_dir * 4 + spin )[1] + loc_ind % 3] ) );
  }
}


/**
 * Update after the block solve, 12 threads per site: latest_iter = correction (buffer s->oe_buf[2]),
 * phi += correction, r = new block residual (buffer s->oe_buf[3]), on all the sites of each block.
 *
 * @param phi solution (GPU), updated
 * @param r residual (GPU), updated
 * @param latest_iter latest correction (GPU), output
 * @param s Schwarz structure
 * @param thread_id thread id
 * @param csw clover coefficient
 * @param kernel_id kernel identifier (not used for the update itself)
 * @param nr_threads_per_DD_block number of threads per domain-decomposition block
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param num_latt_site_var number of variables per lattice site
 * @param block block structure
 */
__global__ void cuda_block_solve_update_12threads_opt( cu_cmplx_PRECISION *phi, cu_cmplx_PRECISION *r,
                                                       cu_cmplx_PRECISION *latest_iter,
                                                       schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
                                                       int kernel_id, int nr_threads_per_DD_block,
                                                       int *DD_blocks_to_compute, int num_latt_site_var,
                                                       block_struct *block ) {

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

  cu_cmplx_PRECISION **tmp = s->oe_buf;
  cu_cmplx_PRECISION *tmp2 = tmp[2];
  cu_cmplx_PRECISION *tmp3 = tmp[3];

  phi += start;
  r += start;
  latest_iter += start;
  tmp2 += start;
  tmp3 += start;

  int nr_block_even_sites, nr_block_odd_sites;
  nr_block_even_sites = s->num_block_even_sites;
  nr_block_odd_sites = s->num_block_odd_sites;

  // update phi, latest_iter, r

  // even
  if ( idx < 12 * nr_block_even_sites ) {

    ( latest_iter + cu_block_ID * blockDim.x + threadIdx.x )[0] = ( tmp2 + cu_block_ID * blockDim.x + threadIdx.x )[0];
  }
  // odd
  if ( idx < 12 * nr_block_odd_sites ) {

    ( latest_iter + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] =
        ( tmp2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0];
  }
  // even
  if ( idx < 12 * nr_block_even_sites ) {

    ( phi + cu_block_ID * blockDim.x + threadIdx.x )[0] = cu_cadd_PRECISION(
        ( phi + cu_block_ID * blockDim.x + threadIdx.x )[0], ( tmp2 + cu_block_ID * blockDim.x + threadIdx.x )[0] );
  }
  // odd
  if ( idx < 12 * nr_block_odd_sites ) {

    ( phi + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] =
        cu_cadd_PRECISION( ( phi + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0],
                           ( tmp2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] );
  }
  // even
  if ( idx < 12 * nr_block_even_sites ) {

    ( r + cu_block_ID * blockDim.x + threadIdx.x )[0] = ( tmp3 + cu_block_ID * blockDim.x + threadIdx.x )[0];
  }
  // odd
  if ( idx < 12 * nr_block_odd_sites ) {

    ( r + 12 * nr_block_even_sites + cu_block_ID * blockDim.x + threadIdx.x )[0] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
  }
}


/**
 * As cuda_block_solve_update_12threads_opt with 6 threads per site.
 *
 * @param phi solution (GPU), updated
 * @param r residual (GPU), updated
 * @param latest_iter latest correction (GPU), output
 * @param s Schwarz structure
 * @param thread_id thread id
 * @param csw clover coefficient
 * @param kernel_id variant of the update
 * @param nr_threads_per_DD_block number of threads per domain-decomposition block
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param num_latt_site_var number of variables per lattice site
 * @param block block structure
 */
__global__ void cuda_block_solve_update_6threads_opt( cu_cmplx_PRECISION *phi, cu_cmplx_PRECISION *r,
                                                      cu_cmplx_PRECISION *latest_iter,
                                                      schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
                                                      int kernel_id, int nr_threads_per_DD_block,
                                                      int *DD_blocks_to_compute, int num_latt_site_var,
                                                      block_struct *block ) {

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

  cu_cmplx_PRECISION **tmp = s->oe_buf;
  cu_cmplx_PRECISION *tmp2 = tmp[2];
  cu_cmplx_PRECISION *tmp3 = tmp[3];

  phi += start;
  r += start;
  latest_iter += start;
  tmp2 += start;
  tmp3 += start;

  int nr_block_even_sites, nr_block_odd_sites;
  nr_block_even_sites = s->num_block_even_sites;
  nr_block_odd_sites = s->num_block_odd_sites;

  // update phi, latest_iter, r

  // even
  if ( idx < 6 * nr_block_even_sites ) {
    for ( i = 0; i < 2; i++ ) {
      ( latest_iter + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
          ( tmp2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0];
    }
  }
  // odd
  if ( idx < 6 * nr_block_odd_sites ) {
    for ( i = 0; i < 2; i++ ) {
      ( latest_iter + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
          ( tmp2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0];
    }
  }
  // even
  if ( idx < 6 * nr_block_even_sites ) {
    for ( i = 0; i < 2; i++ ) {
      ( phi + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] = make_cu_cmplx_PRECISION(
          cu_creal_PRECISION( ( phi + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) +
              cu_creal_PRECISION( ( tmp2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ),
          cu_cimag_PRECISION( ( phi + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) +
              cu_cimag_PRECISION( ( tmp2 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] ) );
    }
  }
  // odd
  if ( idx < 6 * nr_block_odd_sites ) {
    for ( i = 0; i < 2; i++ ) {
      ( phi + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
          make_cu_cmplx_PRECISION(
              cu_creal_PRECISION( ( phi + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                    threadIdx.x )[0] ) +
                  cu_creal_PRECISION( ( tmp2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 +
                                        blockDim.x * i + threadIdx.x )[0] ),
              cu_cimag_PRECISION( ( phi + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i +
                                    threadIdx.x )[0] ) +
                  cu_cimag_PRECISION( ( tmp2 + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 +
                                        blockDim.x * i + threadIdx.x )[0] ) );
    }
  }
  // even
  if ( idx < 6 * nr_block_even_sites ) {
    for ( i = 0; i < 2; i++ ) {
      ( r + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
          ( tmp3 + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0];
    }
  }
  // odd
  if ( idx < 6 * nr_block_odd_sites ) {
    for ( i = 0; i < 2; i++ ) {
      ( r + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
          make_cu_cmplx_PRECISION( 0.0, 0.0 );
    }
  }
}


// WARNING: the use of this function may lead to performance reduction
#ifdef CUDA_DYNAMIC_PARALLELISM
/**
 * Disabled: unused code that relies on CUDA Dynamic Parallelism (device-side kernel launches /
 * cudaMemcpyAsync). CDP is not supported under MPS, so its presence in the device-linked module makes every
 * kernel launch fail when several MPI ranks share one GPU.  (kept for reference).
 *
 * @param out output vector (GPU)
 * @param in input vector (GPU)
 * @param s Schwarz structure
 * @param thread_id thread id
 * @param csw clover coefficient
 * @param nr_DD_blocks_to_compute number of blocks to compute
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param num_latt_site_var number of variables per lattice site
 * @param block block structure
 * @param sites_to_compute _EVEN_SITES, _ODD_SITES or _FULL_SYSTEM
 */
__global__ void cuda_block_n_hopping_term_PRECISION( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                     schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
                                                     int nr_DD_blocks_to_compute, int *DD_blocks_to_compute,
                                                     int num_latt_site_var, block_struct *block,
                                                     int sites_to_compute ) {

  if ( nr_DD_blocks_to_compute == 0 ) { return; }

  int dir;
  int threads_per_cublock, nr_threads, nr_threads_per_DD_block;
  size_t tot_shared_mem;

  // we choose here a multiple of 96 due to being the smallest nr divisible by 32, but also divisible by 6
  threads_per_cublock = 96;

  nr_threads = ( s->num_block_odd_sites > s->num_block_even_sites ) ? s->num_block_odd_sites : s->num_block_even_sites;
  nr_threads = nr_threads * ( 12 / 2 );
  nr_threads = nr_threads * nr_DD_blocks_to_compute;

  nr_threads_per_DD_block = nr_threads / nr_DD_blocks_to_compute;

  if ( threadIdx.x == 0 ) {

    // hopping term, even sites
    tot_shared_mem = 1 * ( 2 * threads_per_cublock ) * sizeof( cu_cmplx_PRECISION );
    for ( dir = 0; dir < 4; dir++ ) {
      cuda_block_n_hopping_term_PRECISION_plus_6threads_naive<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                                tot_shared_mem>>>(
          out, in, s, thread_id, csw, nr_threads_per_DD_block, DD_blocks_to_compute, num_latt_site_var, block, dir,
          sites_to_compute );
      cuda_block_n_hopping_term_PRECISION_minus_6threads_naive<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                                 tot_shared_mem>>>(
          out, in, s, thread_id, csw, nr_threads_per_DD_block, DD_blocks_to_compute, num_latt_site_var, block, dir,
          sites_to_compute );
    }
  }
}


/**
 * Use of dynamic parallelism to make _D2D copies  (disabled together with the CUDA Dynamic Parallelism code,
 * see cuda_block_n_hopping_term_PRECISION).
 *
 * @param out output vector (GPU)
 * @param in input vector (GPU)
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param block block structure
 * @param num_latt_site_var number of variables per lattice site
 * @param s Schwarz structure
 */
__global__ void cuda_blocks_vector_copy_noncontig_PRECISION_dyn_dev( cuda_vector_PRECISION out,
                                                                     cuda_vector_PRECISION in,
                                                                     int *DD_blocks_to_compute, block_struct *block,
                                                                     int num_latt_site_var,
                                                                     schwarz_PRECISION_struct_on_gpu *s ) {

  int block_id, start;

  block_id = DD_blocks_to_compute[blockIdx.x];
  start = block[block_id].start * num_latt_site_var;

  if ( threadIdx.x == 0 ) {
    cudaMemcpyAsync( out + start, in + start, ( s->block_vector_size ) * sizeof( cu_cmplx_PRECISION ),
                     cudaMemcpyDeviceToDevice );
  }
}


#endif // CUDA_DYNAMIC_PARALLELISM

/**
 * Device part of cuda_block_PRECISION_boundary_op_plus_naive for one boundary site of block block_id: eta -=
 * the coupling to the +mu neighbor outside the block in direction ext_dir.
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param block_id index of the block
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param buf shared-memory buffer
 * @param ext_dir direction (0..3)
 * @param block block structure
 */
__forceinline__ __device__ void _cuda_block_PRECISION_boundary_op_plus_naive( cu_cmplx_PRECISION *eta,
                                                                              cu_cmplx_PRECISION *phi, int block_id,
                                                                              schwarz_PRECISION_struct_on_gpu *s,
                                                                              int idx, cu_cmplx_PRECISION *buf,
                                                                              int ext_dir, block_struct *block ) {

  int i, loc_ind = idx % 6, spin, w, *gamma_coo, idx_in_cublock = idx % blockDim.x, index, neighbor_index,
         *bbl = s->block_boundary_length;
  cu_cmplx_PRECISION *gamma_val;

  cu_cmplx_PRECISION *buf1, *buf2;
  buf += ( idx_in_cublock / 6 ) * 12;
  buf1 = buf;
  buf2 = buf + 6;

  cu_config_PRECISION *D = s->op.D;
  cu_config_PRECISION *D_pt;

  cu_cmplx_PRECISION *eta_pt, *phi_pt; //eta and phi are already shifted by 'start'

  i = idx / 6;
  i *= 2;
  i += bbl[2 * ext_dir];

  index = block[block_id].bt_on_gpu[i];
  neighbor_index = block[block_id].bt_on_gpu[i + 1];

  D_pt = D + 36 * index + 9 * ext_dir;

  phi_pt = phi + 12 * neighbor_index;
  eta_pt = eta + 12 * index;

  spin = ( loc_ind / 3 ) * 2;
  //with this setup, gamma_val[0] gives spins 0 and 1, and gamma_val[1] spins 2 and 3
  //gamma_val = s->gamma_info_vals + ext_dir*4 + spin;
  //gamma_coo = s->gamma_info_coo  + ext_dir*4 + spin;
  gamma_val = gamma_info_vals_PRECISION + ext_dir * 4 + spin;
  gamma_coo = gamma_info_coo_PRECISION + ext_dir * 4 + spin;

  // prp_T_PRECISION(...)
  buf1[loc_ind] =
      cu_csub_PRECISION( phi_pt[loc_ind], cu_cmul_PRECISION( gamma_val[0], phi_pt[3 * gamma_coo[0] + loc_ind % 3] ) );
  __syncthreads();
  // mvm_PRECISION(...), twice
  buf2[loc_ind] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
  for ( w = 0; w < 3; w++ ) {
    buf2[loc_ind] = cu_cadd_PRECISION(
        buf2[loc_ind], cu_cmul_PRECISION( D_pt[( loc_ind * 3 ) % 9 + w], buf1[( loc_ind / 3 ) * 3 + w] ) );
  }
  __syncthreads();
  //pbp_su3_T_PRECISION( buf2, eta_pt );
  eta_pt[loc_ind] = cu_csub_PRECISION( eta_pt[loc_ind], buf2[loc_ind] );
  eta_pt[6 + loc_ind] =
      cu_cadd_PRECISION( eta_pt[6 + loc_ind], cu_cmul_PRECISION( gamma_val[1], buf2[3 * gamma_coo[1] + loc_ind % 3] ) );
}


/**
 * out -= coupling of the boundary sites of each block to their +mu neighbors outside the block, direction
 * ext_dir.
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
 * @param ext_dir direction (0..3)
 */
__global__ void cuda_block_PRECISION_boundary_op_plus_naive( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                             schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                             double csw, int nr_threads_per_DD_block,
                                                             int *DD_blocks_to_compute, int num_latt_site_var,
                                                             block_struct *block, int ext_dir ) {
  int idx;
  idx = threadIdx.x + blockDim.x * blockIdx.x;

  //int DD_block_id, block_id, start;
  int DD_block_id, block_id;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  extern __shared__ cu_cmplx_PRECISION shared_data[];

  // a part of shared_memory is dedicated to even sites, the rest to odd sites
  cu_cmplx_PRECISION *shared_data_loc = shared_data;
  cu_cmplx_PRECISION *tmp_loc;

  //the following are 'bare' values, i.e. with respect to the 0th element within a CUDA block
  // EVEN
  tmp_loc = shared_data_loc;

  _cuda_block_PRECISION_boundary_op_plus_naive( out, in, block_id, s, idx, tmp_loc, ext_dir, block );
}


/**
 * Device part of cuda_block_PRECISION_boundary_op_minus_naive for one boundary site of block block_id: eta
 * -= the coupling to the -mu neighbor outside the block in direction ext_dir.
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param block_id index of the block
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param buf shared-memory buffer
 * @param ext_dir direction (0..3)
 * @param block block structure
 */
__forceinline__ __device__ void _cuda_block_PRECISION_boundary_op_minus_naive( cu_cmplx_PRECISION *eta,
                                                                               cu_cmplx_PRECISION *phi, int block_id,
                                                                               schwarz_PRECISION_struct_on_gpu *s,
                                                                               int idx, cu_cmplx_PRECISION *buf,
                                                                               int ext_dir, block_struct *block ) {
  int i, loc_ind = idx % 6, spin, w, *gamma_coo, idx_in_cublock = idx % blockDim.x, index, neighbor_index,
         *bbl = s->block_boundary_length;
  cu_cmplx_PRECISION *gamma_val;

  cu_cmplx_PRECISION *buf1, *buf2;
  buf += ( idx_in_cublock / 6 ) * 12;
  buf1 = buf;
  buf2 = buf + 6;

  cu_config_PRECISION *D = s->op.D;
  cu_config_PRECISION *D_pt;

  cu_cmplx_PRECISION *eta_pt, *phi_pt; //eta and phi are already shifted by 'start'

  i = idx / 6;
  i *= 2;
  i += bbl[2 * ext_dir + 1];

  index = block[block_id].bt_on_gpu[i];
  neighbor_index = block[block_id].bt_on_gpu[i + 1];

  D_pt = D + 36 * neighbor_index + 9 * ext_dir;

  phi_pt = phi + 12 * neighbor_index;
  eta_pt = eta + 12 * index;

  spin = ( loc_ind / 3 ) * 2;
  //with this setup, gamma_val[0] gives spins 0 and 1, and gamma_val[1] spins 2 and 3
  //gamma_val = s->gamma_info_vals + ext_dir*4 + spin;
  //gamma_coo = s->gamma_info_coo  + ext_dir*4 + spin;
  gamma_val = gamma_info_vals_PRECISION + ext_dir * 4 + spin;
  gamma_coo = gamma_info_coo_PRECISION + ext_dir * 4 + spin;

  // prn_T_PRECISION(...)
  buf1[loc_ind] =
      cu_cadd_PRECISION( phi_pt[loc_ind], cu_cmul_PRECISION( gamma_val[0], phi_pt[3 * gamma_coo[0] + loc_ind % 3] ) );

  __syncthreads();

  // mvmh_PRECISION(...), twice
  buf2[loc_ind] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
  for ( w = 0; w < 3; w++ ) {
    buf2[loc_ind] = cu_cadd_PRECISION(
        buf2[loc_ind],
        cu_cmul_PRECISION( cu_conj_PRECISION( D_pt[loc_ind % 3 + w * 3] ), buf1[( loc_ind / 3 ) * 3 + w] ) );
  }

  __syncthreads();

  //pbn_su3_T_PRECISION( buf2, eta_pt );
  eta_pt[loc_ind] = cu_csub_PRECISION( eta_pt[loc_ind], buf2[loc_ind] );
  eta_pt[6 + loc_ind] =
      cu_csub_PRECISION( eta_pt[6 + loc_ind], cu_cmul_PRECISION( gamma_val[1], buf2[3 * gamma_coo[1] + loc_ind % 3] ) );
}


/**
 * out -= coupling of the boundary sites of each block to their -mu neighbors outside the block, direction
 * ext_dir.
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
 * @param ext_dir direction (0..3)
 */
__global__ void cuda_block_PRECISION_boundary_op_minus_naive( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                              schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                              double csw, int nr_threads_per_DD_block,
                                                              int *DD_blocks_to_compute, int num_latt_site_var,
                                                              block_struct *block, int ext_dir ) {
  int idx;
  idx = threadIdx.x + blockDim.x * blockIdx.x;

  //int DD_block_id, block_id, start;
  int DD_block_id, block_id;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  extern __shared__ cu_cmplx_PRECISION shared_data[];

  // a part of shared_memory is dedicated to even sites, the rest to odd sites
  cu_cmplx_PRECISION *shared_data_loc = shared_data;
  cu_cmplx_PRECISION *tmp_loc;

  //the following are 'bare' values, i.e. with respect to the 0th element within a CUDA block
  // EVEN
  tmp_loc = shared_data_loc;

  _cuda_block_PRECISION_boundary_op_minus_naive( out, in, block_id, s, idx, tmp_loc, ext_dir, block );
}


// TODO: move the following boundary-related (host) functions to cuda_schwarz_generic.c ?

/**
 * Device part of cuda_n_block_PRECISION_boundary_op_plus_naive for one boundary site of block block_id: eta
 * += the coupling to the +mu neighbor outside the block in direction ext_dir.
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param block_id index of the block
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param buf shared-memory buffer
 * @param ext_dir direction (0..3)
 * @param block block structure
 */
__forceinline__ __device__ void _cuda_n_block_PRECISION_boundary_op_plus_naive( cu_cmplx_PRECISION *eta,
                                                                                cu_cmplx_PRECISION *phi, int block_id,
                                                                                schwarz_PRECISION_struct_on_gpu *s,
                                                                                int idx, cu_cmplx_PRECISION *buf,
                                                                                int ext_dir, block_struct *block ) {
  int i, loc_ind = idx % 6, spin, w, *gamma_coo, idx_in_cublock = idx % blockDim.x, index, neighbor_index,
         *bbl = s->block_boundary_length;
  cu_cmplx_PRECISION *gamma_val;

  cu_cmplx_PRECISION *buf1, *buf2;
  buf += ( idx_in_cublock / 6 ) * 12;
  buf1 = buf;
  buf2 = buf + 6;

  cu_config_PRECISION *D = s->op.D;
  cu_config_PRECISION *D_pt;

  cu_cmplx_PRECISION *eta_pt, *phi_pt; //eta and phi are already shifted by 'start'

  i = idx / 6;
  i *= 2;
  i += bbl[2 * ext_dir];

  index = block[block_id].bt_on_gpu[i];
  neighbor_index = block[block_id].bt_on_gpu[i + 1];

  D_pt = D + 36 * index + 9 * ext_dir;

  phi_pt = phi + 12 * neighbor_index;
  eta_pt = eta + 12 * index;

  spin = ( loc_ind / 3 ) * 2;
  //with this setup, gamma_val[0] gives spins 0 and 1, and gamma_val[1] spins 2 and 3
  //gamma_val = s->gamma_info_vals + ext_dir*4 + spin;
  //gamma_coo = s->gamma_info_coo  + ext_dir*4 + spin;
  gamma_val = gamma_info_vals_PRECISION + ext_dir * 4 + spin;
  gamma_coo = gamma_info_coo_PRECISION + ext_dir * 4 + spin;

  // prp_T_PRECISION(...)
  buf1[loc_ind] =
      cu_csub_PRECISION( phi_pt[loc_ind], cu_cmul_PRECISION( gamma_val[0], phi_pt[3 * gamma_coo[0] + loc_ind % 3] ) );
  __syncthreads();
  // nmvm_PRECISION(...), twice
  buf2[loc_ind] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
  for ( w = 0; w < 3; w++ ) {
    buf2[loc_ind] = cu_csub_PRECISION(
        buf2[loc_ind], cu_cmul_PRECISION( D_pt[( loc_ind * 3 ) % 9 + w], buf1[( loc_ind / 3 ) * 3 + w] ) );
  }
  __syncthreads();
  //pbp_su3_T_PRECISION( buf2, eta_pt );
  eta_pt[loc_ind] = cu_csub_PRECISION( eta_pt[loc_ind], buf2[loc_ind] );
  eta_pt[6 + loc_ind] =
      cu_cadd_PRECISION( eta_pt[6 + loc_ind], cu_cmul_PRECISION( gamma_val[1], buf2[3 * gamma_coo[1] + loc_ind % 3] ) );
}


/**
 * Device part of cuda_n_block_PRECISION_boundary_op_minus_naive for one boundary site of block block_id: eta
 * += the coupling to the -mu neighbor outside the block in direction ext_dir.
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param block_id index of the block
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param buf shared-memory buffer
 * @param ext_dir direction (0..3)
 * @param block block structure
 */
__forceinline__ __device__ void _cuda_n_block_PRECISION_boundary_op_minus_naive( cu_cmplx_PRECISION *eta,
                                                                                 cu_cmplx_PRECISION *phi, int block_id,
                                                                                 schwarz_PRECISION_struct_on_gpu *s,
                                                                                 int idx, cu_cmplx_PRECISION *buf,
                                                                                 int ext_dir, block_struct *block ) {

  int i, loc_ind = idx % 6, spin, w, *gamma_coo, idx_in_cublock = idx % blockDim.x, index, neighbor_index,
         *bbl = s->block_boundary_length;
  cu_cmplx_PRECISION *gamma_val;

  cu_cmplx_PRECISION *buf1, *buf2;
  buf += ( idx_in_cublock / 6 ) * 12;
  buf1 = buf;
  buf2 = buf + 6;

  cu_config_PRECISION *D = s->op.D;
  cu_config_PRECISION *D_pt;

  cu_cmplx_PRECISION *eta_pt, *phi_pt; //eta and phi are already shifted by 'start'

  i = idx / 6;
  i *= 2;
  i += bbl[2 * ext_dir + 1];

  index = block[block_id].bt_on_gpu[i];
  neighbor_index = block[block_id].bt_on_gpu[i + 1];

  D_pt = D + 36 * neighbor_index + 9 * ext_dir;

  phi_pt = phi + 12 * neighbor_index;
  eta_pt = eta + 12 * index;

  spin = ( loc_ind / 3 ) * 2;
  //with this setup, gamma_val[0] gives spins 0 and 1, and gamma_val[1] spins 2 and 3
  //gamma_val = s->gamma_info_vals + ext_dir*4 + spin;
  //gamma_coo = s->gamma_info_coo  + ext_dir*4 + spin;
  gamma_val = gamma_info_vals_PRECISION + ext_dir * 4 + spin;
  gamma_coo = gamma_info_coo_PRECISION + ext_dir * 4 + spin;

  // prn_T_PRECISION(...)
  buf1[loc_ind] =
      cu_cadd_PRECISION( phi_pt[loc_ind], cu_cmul_PRECISION( gamma_val[0], phi_pt[3 * gamma_coo[0] + loc_ind % 3] ) );

  __syncthreads();

  // nmvmh_PRECISION(...), twice
  buf2[loc_ind] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
  for ( w = 0; w < 3; w++ ) {
    //buf2[ loc_ind ] = cu_cadd_PRECISION( buf2[ loc_ind ], cu_cmul_PRECISION(
    //cu_conj_PRECISION(D_pt[ loc_ind%3 + w*3 ]), buf1[ (loc_ind/3)*3 + w ] ) );
    buf2[loc_ind] = cu_csub_PRECISION(
        buf2[loc_ind],
        cu_cmul_PRECISION( cu_conj_PRECISION( D_pt[loc_ind % 3 + w * 3] ), buf1[( loc_ind / 3 ) * 3 + w] ) );
  }

  __syncthreads();

  //pbn_su3_T_PRECISION( buf2, eta_pt );
  eta_pt[loc_ind] = cu_csub_PRECISION( eta_pt[loc_ind], buf2[loc_ind] );
  eta_pt[6 + loc_ind] =
      cu_csub_PRECISION( eta_pt[6 + loc_ind], cu_cmul_PRECISION( gamma_val[1], buf2[3 * gamma_coo[1] + loc_ind % 3] ) );
}


/*
__device__ void
_cuda_block_d_plus_clover_PRECISION_6threads_naive(		cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
								schwarz_PRECISION_struct_on_gpu *s, int idx, cu_cmplx_PRECISION *buf,
								int ext_dir ){

  int k=0, j=0, i=0, **index = s->index, *ind,
      *neighbor = s->op.neighbor_table, loc_ind=idx%6, spin, w, *gamma_coo,
      idx_in_cublock = idx%blockDim.x;
  cu_cmplx_PRECISION *gamma_val;

  cu_cmplx_PRECISION *buf1, *buf2, *buf3, *buf4;
  buf += (idx_in_cublock/6)*24;
  buf1 = buf + 0*6;
  buf2 = buf + 1*6;
  buf3 = buf + 2*6;
  buf4 = buf + 3*6;

  cu_config_PRECISION* D = s->op.D + (start/12)*36;
  cu_config_PRECISION* D_pt;

  cu_cmplx_PRECISION *leta, *lphi; //eta and phi are already shifted by 'start'

  ind = index[ext_dir];

  i = idx/6;
  k = ind[i];
  j = neighbor[4*k+ext_dir];
  D_pt = D + 36*k + 9*ext_dir;

  // already added <start> to the original input spinors
  lphi = phi;
  leta = eta;

  spin = (loc_ind/3)*2;
  //with this setup, gamma_val[0] gives spins 0 and 1, and gamma_val[1] spins 2 and 3
  //gamma_val = s->gamma_info_vals + ext_dir*4 + spin;
  //gamma_coo = s->gamma_info_coo  + ext_dir*4 + spin;
  gamma_val = gamma_info_vals_PRECISION + ext_dir*4 + spin;
  gamma_coo = gamma_info_coo_PRECISION  + ext_dir*4 + spin;

  // prn_T_PRECISION(...)
  buf1[ loc_ind ] = cu_cadd_PRECISION( (lphi + 12*k)[ loc_ind ],
  				       cu_cmul_PRECISION(
  				       gamma_val[0], (lphi + 12*k)[ 3*gamma_coo[0] + loc_ind%3 ] )
  				      );

  // prp_T_PRECISION(...)
  buf2[ loc_ind ] = cu_csub_PRECISION( (lphi + 12*j)[ loc_ind ],
  				       cu_cmul_PRECISION(
  				       gamma_val[0], (lphi + 12*j)[ 3*gamma_coo[0] + loc_ind%3 ] )
  				      );
  __syncthreads();
  // mvmh_PRECISION(...), twice
  buf3[ loc_ind ] = make_cu_cmplx_PRECISION(0.0,0.0);
  for( w=0; w<3; w++ ){
    buf3[ loc_ind ] = cu_cadd_PRECISION( buf3[ loc_ind ],
    					 cu_cmul_PRECISION(
    					 cu_conj_PRECISION(D_pt[ loc_ind%3 + w*3 ]), buf1[ (loc_ind/3)*3 + w ] )
    					);
  }

  // mvm_PRECISION(...), twice
  buf4[ loc_ind ] = make_cu_cmplx_PRECISION(0.0,0.0);
  for( w=0; w<3; w++ ){
    buf4[ loc_ind ] = cu_cadd_PRECISION( buf4[ loc_ind ],
    					 cu_cmul_PRECISION(
    					 D_pt[ (loc_ind*3)%9 + w ], buf2[ (loc_ind/3)*3 + w ] )
    					);
  }
  __syncthreads();
  // pbn_su3_T_PRECISION(...)
  (leta + 12*j)[ loc_ind ] = cu_csub_PRECISION( (leta + 12*j)[ loc_ind ], buf3[ loc_ind ] );
  (leta + 12*j)[ 6 + loc_ind ] = cu_csub_PRECISION( (leta + 12*j)[ 6 + loc_ind ],
  						    cu_cmul_PRECISION(
  						    gamma_val[1], buf3[ 3*gamma_coo[1] + loc_ind%3 ] )
  						   );

  // pbp_su3_T_PRECISION(...);
  (leta + 12*k)[ loc_ind ] = cu_csub_PRECISION( (leta + 12*k)[ loc_ind ], buf4[ loc_ind ] );
  (leta + 12*k)[ 6 + loc_ind ] = cu_cadd_PRECISION( (leta + 12*k)[ 6 + loc_ind ],
  						    cu_cmul_PRECISION(
  						    gamma_val[1], buf4[ 3*gamma_coo[1] + loc_ind%3 ] )
  						   );

}
*/


/**
 * Device part of cuda_block_site_clover_PRECISION: eta = A phi (clover term) on one site of a block.
 *
 * @param eta output (GPU), already shifted to the block
 * @param phi input (GPU), already shifted to the block
 * @param start first index
 * @param s Schwarz structure
 * @param idx thread index within the block
 * @param op_clov clover term of the blocks
 * @param csw clover coefficient
 */
__forceinline__ __device__ void _cuda_block_site_clover_PRECISION( cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi,
                                                                   int start, schwarz_PRECISION_struct_on_gpu *s,
                                                                   int idx, cu_config_PRECISION *op_clov, double csw ) {
  int local_idx = idx % 6;
  // this offset is per site and within each CUDA block
  int site_offset = ( threadIdx.x / 6 ) * 12;

  cu_cmplx_PRECISION *eta_site = eta + site_offset;
  cu_cmplx_PRECISION *phi_site = phi + site_offset;
  cu_config_PRECISION *op_clov_site = op_clov + ( site_offset / 12 ) * 42;

  int i, k, matrx_indx;

  eta_site[local_idx] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
  eta_site[6 + local_idx] = make_cu_cmplx_PRECISION( 0.0, 0.0 );

  for ( k = 0; k < 2; k++ ) {
    for ( i = 0; i < 6; i++ ) {
      if ( ( i + k * 6 ) > local_idx ) {
        matrx_indx =
            12 + 15 * k + ( 14 - ( ( 5 - local_idx % 6 - 1 ) * ( 5 - local_idx % 6 - 1 + 1 ) / 2 + ( 5 - i ) ) );
        eta_site[local_idx] = cu_cadd_PRECISION( eta_site[local_idx],
                                                 cu_cmul_PRECISION( op_clov_site[matrx_indx], phi_site[i + k * 6] ) );
      } else if ( ( i + k * 6 ) < local_idx ) {
        matrx_indx = 12 + 15 * k + ( 14 - ( ( 5 - i - 1 ) * ( 5 - i - 1 + 1 ) / 2 + ( 5 - local_idx % 6 ) ) );
        eta_site[local_idx] = cu_cadd_PRECISION(
            eta_site[local_idx],
            cu_cmul_PRECISION( cu_conj_PRECISION( op_clov_site[matrx_indx] ), phi_site[i + k * 6] ) );
      } else { // i==local_idx
        eta_site[local_idx] =
            cu_cadd_PRECISION( eta_site[local_idx], cu_cmul_PRECISION( op_clov_site[local_idx], phi_site[local_idx] ) );
      }
    }
    local_idx += 6;
  }
}


/**
 * out += coupling of the boundary sites of each block to their +mu neighbors outside the block, direction
 * ext_dir.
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
 * @param ext_dir direction (0..3)
 */
__global__ void cuda_n_block_PRECISION_boundary_op_plus_naive( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                               schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                               double csw, int nr_threads_per_DD_block,
                                                               int *DD_blocks_to_compute, int num_latt_site_var,
                                                               block_struct *block, int ext_dir ) {

  int idx;
  idx = threadIdx.x + blockDim.x * blockIdx.x;

  //int DD_block_id, block_id, start;
  int DD_block_id, block_id;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  extern __shared__ cu_cmplx_PRECISION shared_data[];

  // a part of shared_memory is dedicated to even sites, the rest to odd sites
  cu_cmplx_PRECISION *shared_data_loc = shared_data;
  cu_cmplx_PRECISION *tmp_loc;

  //the following are 'bare' values, i.e. with respect to the 0th element within a CUDA block
  // EVEN
  tmp_loc = shared_data_loc;

  _cuda_n_block_PRECISION_boundary_op_plus_naive( out, in, block_id, s, idx, tmp_loc, ext_dir, block );
}


/**
 * out += coupling of the boundary sites of each block to their -mu neighbors outside the block, direction
 * ext_dir.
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
 * @param ext_dir direction (0..3)
 */
__global__ void cuda_n_block_PRECISION_boundary_op_minus_naive( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                                schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                double csw, int nr_threads_per_DD_block,
                                                                int *DD_blocks_to_compute, int num_latt_site_var,
                                                                block_struct *block, int ext_dir ) {

  int idx;
  idx = threadIdx.x + blockDim.x * blockIdx.x;

  //int DD_block_id, block_id, start;
  int DD_block_id, block_id;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  extern __shared__ cu_cmplx_PRECISION shared_data[];

  // a part of shared_memory is dedicated to even sites, the rest to odd sites
  cu_cmplx_PRECISION *shared_data_loc = shared_data;
  cu_cmplx_PRECISION *tmp_loc;

  //the following are 'bare' values, i.e. with respect to the 0th element within a CUDA block
  // EVEN
  tmp_loc = shared_data_loc;

  _cuda_n_block_PRECISION_boundary_op_minus_naive( out, in, block_id, s, idx, tmp_loc, ext_dir, block );
}


/**
 * out = A in (clover term) on all the sites of the domain-decomposition blocks.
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
 */
__global__ void cuda_block_site_clover_PRECISION( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                  schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
                                                  int nr_threads_per_DD_block, int *DD_blocks_to_compute,
                                                  int num_latt_site_var, block_struct *block ) {

  // IMPORTANT: each component of each site is independent, and so, 12 threads could be used per
  //            lattice site, but here we use 6 due to loading s->op.clover into shared memory
  //            collaboratively by all the threads

  int i, idx, DD_block_id, block_id, cublocks_per_DD_block, cu_block_ID, size_D_clov, start, nr_D_dumps;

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

  // the size of the local matrix to apply
  size_D_clov = ( csw != 0.0 ) ? 42 : 12;

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in += start;

  cu_config_PRECISION *op = s->op.clover_gpustorg;
  //cu_config_PRECISION *op = s->op.oe_clover_gpustorg;
  // FIXME: instead of 12, use num_latt_site_var
  op += ( start / 12 ) * size_D_clov;

  extern __shared__ cu_cmplx_PRECISION shared_data[];

  //TODO: can we trim the use of shared memory ... ?

  cu_cmplx_PRECISION *shared_data_loc = shared_data;
  cu_cmplx_PRECISION *in_o, *out_o;
  cu_config_PRECISION *clov_o;

  in_o = shared_data_loc + 0 * ( 2 * blockDim.x );
  out_o = shared_data_loc + 1 * ( 2 * blockDim.x );

  clov_o = (cu_cmplx_PRECISION *)( (cu_cmplx_PRECISION *)shared_data_loc + 2 * ( 2 * blockDim.x ) );

  // odd
  //if(idx < 2*nr_block_odd_sites){
  for ( i = 0; i < 2; i++ ) {
    in_o[blockDim.x * i + threadIdx.x] = ( in + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0];
  }

  for ( i = 0; i < 2; i++ ) {
    //out_o[blockDim.x*i + threadIdx.x] = ( out + cu_block_ID*blockDim.x*2 + blockDim.x*i + threadIdx.x )[0];
  }

  // The factor of 12 comes from (the factor of 16 comes from the nr of lattice sites
  // per CUDA block: 96/6 = 16): 72*16=1152 ----> 1152/96=12. This implies 12 dumps of data into shared_memory
  nr_D_dumps = ( blockDim.x / 6 ) * size_D_clov / blockDim.x; // = 7 always
  //nr_D_dumps /= nr_D_dumps;
  for ( i = 0; i < nr_D_dumps; i++ ) {
    clov_o[blockDim.x * i + threadIdx.x] =
        ( op + cu_block_ID * blockDim.x * nr_D_dumps + blockDim.x * i + threadIdx.x )[0];
  }
  //}

  __syncthreads();

  i = idx / 6;

  _cuda_block_site_clover_PRECISION( out_o, in_o, start, s, idx, clov_o, csw );

  __syncthreads();

  //if(idx < 2*nr_block_odd_sites){
  for ( i = 0; i < 2; i++ ) {
    ( out + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] = out_o[blockDim.x * i + threadIdx.x];
  }
  //}

  __syncthreads();

  i = idx / 6;
}


/**
 * out = A in for a diagonal self coupling (12 entries per site, s->op.clover_gpustorg), entry by entry, on the
 * sites of the blocks.
 *
 * @param out output vector (GPU)
 * @param in input vector (GPU)
 * @param s Schwarz structure
 * @param thread_id thread id
 * @param nr_threads_per_DD_block number of threads per domain-decomposition block
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param num_latt_site_var number of variables per lattice site
 * @param block block structure
 */
__global__ void cuda_clover_diag_PRECISION( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                            schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                            int nr_threads_per_DD_block, int *DD_blocks_to_compute,
                                            int num_latt_site_var, block_struct *block ) {

  int idx, DD_block_id, block_id, size_D_clov, start;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  //cublocks_per_DD_block = nr_threads_per_DD_block/blockDim.x;

  // the size of the local matrix to apply
  size_D_clov = 12;

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in += start;

  cu_config_PRECISION *op = s->op.clover_gpustorg;
  op += ( start / num_latt_site_var ) * size_D_clov;

  // main operation of this kernel : out[idx] = in[idx]*op[idx]
  out[idx] = cu_cmul_PRECISION( in[idx], op[idx] );
}


//-----------------------------------------------------------------------------------------------------------
// host functions


/**
 * out = D_oo^-1 in on the odd sites of the domain-decomposition blocks (6 threads per site).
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
 */
__global__ void cuda_block_diag_oo_inv_PRECISION_6threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                               schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                               double csw, int nr_threads_per_DD_block,
                                                               int *DD_blocks_to_compute, int num_latt_site_var,
                                                               block_struct *block ) {
  int i, idx, DD_block_id, block_id, cublocks_per_DD_block, cu_block_ID, size_D_oeclov, start, nr_D_dumps;
  int nr_block_even_sites, nr_block_odd_sites;

  cu_cmplx_PRECISION *shared_data_loc, *in_o, *out_o, *clov_vect_b_o;

  nr_block_even_sites = s->num_block_even_sites;
  nr_block_odd_sites = s->num_block_odd_sites;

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

  // the size of the local matrix to apply
  //size_D_oeclov = (csw!=0.0) ? 72 : 12;
  size_D_oeclov = ( csw != 0.0 ) ? 42 : 12;

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in += start;

  if ( csw != 0 ) {

    // this operator is stored in column form!
    //cu_config_PRECISION *op_oe_vect = s->op.oe_clover_vectorized;
    cu_config_PRECISION *op_oe_vect = s->op.oe_clover_gpustorg;
    // FIXME: instead of 12, use num_latt_site_var
    op_oe_vect += ( start / 12 ) * size_D_oeclov;

    extern __shared__ cu_cmplx_PRECISION shared_data[];

    shared_data_loc = shared_data;

    in_o = shared_data_loc + 0 * ( 2 * blockDim.x );
    out_o = shared_data_loc + 1 * ( 2 * blockDim.x );

    clov_vect_b_o = (cu_cmplx_PRECISION *)( (cu_cmplx_PRECISION *)shared_data_loc + 2 * ( 2 * blockDim.x ) );

    // odd
    if ( idx < 6 * nr_block_odd_sites ) {
      for ( i = 0; i < 2; i++ ) {
        in_o[blockDim.x * i + threadIdx.x] =
            ( in + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0];
      }
      // The factor of 12 comes from (the factor of 16 comes from the nr of lattice sites per CUDA block:
      // 96/6 = 16): 72*16=1152 ----> 1152/96=12. This implies 12 dumps of data into shared_memory
      nr_D_dumps = ( blockDim.x / 6 ) * size_D_oeclov / blockDim.x; // = 7 always
      //nr_D_dumps /= nr_D_dumps;
      for ( i = 0; i < nr_D_dumps; i++ ) {
        clov_vect_b_o[blockDim.x * i + threadIdx.x] =
            ( op_oe_vect + 42 * nr_block_even_sites + cu_block_ID * blockDim.x * nr_D_dumps + blockDim.x * i +
              threadIdx.x )[0];
      }
    }
    __syncthreads();
    // FUNCTION: chi = D_{oo}^{-1} * eta_{0}
    if ( idx < 6 * nr_block_odd_sites ) {
      _cuda_block_diag_oo_inv_PRECISION_6threads_opt( out_o, in_o, start, s, idx, clov_vect_b_o, csw );
    }
    __syncthreads();
    // odd
    if ( idx < 6 * nr_block_odd_sites ) {
      for ( i = 0; i < 2; i++ ) {
        ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] =
            out_o[blockDim.x * i + threadIdx.x];
      }
    }
  } else {
    // this operator is stored in column form!
    //cu_config_PRECISION *op_oe_vect = s->op.oe_clover_vectorized;
    cu_config_PRECISION *op_oe_vect = s->op.oe_clover_gpustorg;
    op_oe_vect += ( start / num_latt_site_var ) * size_D_oeclov;

    // offsetting to the <odd> portion of the DD block
    in += 12 * nr_block_even_sites;
    out += 12 * nr_block_even_sites;
    op_oe_vect += 12 * nr_block_even_sites;

    // shift idx to live at the beginning of the (1/6-th)-of-site for the threads's corresponding site
    idx *= 2;

    for ( i = 0; i < 2; i++ ) { out[idx + i] = cu_cdiv_PRECISION( in[idx + i], op_oe_vect[idx + i] ); }
  }
}


/**
 * out = D_oo^-1 in on the odd sites of the domain-decomposition blocks (2 threads per site).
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
 */
__global__ void cuda_block_diag_oo_inv_PRECISION_2threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                               schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                               double csw, int nr_threads_per_DD_block,
                                                               int *DD_blocks_to_compute, int num_latt_site_var,
                                                               block_struct *block ) {
  int i, idx, DD_block_id, block_id, cublocks_per_DD_block, cu_block_ID, size_D_oeclov, start, nr_D_dumps;
  int nr_block_even_sites, nr_block_odd_sites;

  cu_cmplx_PRECISION *shared_data_loc, *in_o, *out_o, *clov_vect_b_o;

  nr_block_even_sites = s->num_block_even_sites;
  nr_block_odd_sites = s->num_block_odd_sites;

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

  // the size of the local matrix to apply
  //size_D_oeclov = (csw!=0.0) ? 72 : 12;
  size_D_oeclov = ( csw != 0.0 ) ? 42 : 12;

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in += start;

  if ( csw != 0.0 ) {

    // this operator is stored in column form!
    //cu_config_PRECISION *op_oe_vect = s->op.oe_clover_vectorized;
    cu_config_PRECISION *op_oe_vect = s->op.oe_clover_gpustorg;
    // FIXME: instead of 12, use num_latt_site_var
    op_oe_vect += ( start / 12 ) * size_D_oeclov;

    extern __shared__ cu_cmplx_PRECISION shared_data[];

    shared_data_loc = shared_data;

    in_o = shared_data_loc + 0 * ( 6 * blockDim.x );
    out_o = shared_data_loc + 1 * ( 6 * blockDim.x );

    clov_vect_b_o = (cu_cmplx_PRECISION *)( (cu_cmplx_PRECISION *)shared_data_loc + 2 * ( 6 * blockDim.x ) );

    // odd
    if ( idx < 2 * nr_block_odd_sites ) {
      for ( i = 0; i < 6; i++ ) {
        in_o[blockDim.x * i + threadIdx.x] =
            ( in + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 6 + blockDim.x * i + threadIdx.x )[0];
      }
      // the factor of 12 comes from (the factor of 16 comes from the nr of lattice sites per CUDA
      // block: 96/6 = 16): 72*16=1152 ----> 1152/96=12. This implies 12 dumps of data into shared_memory
      nr_D_dumps = ( blockDim.x / 2 ) * size_D_oeclov / blockDim.x; // = 21 always
      //nr_D_dumps /= nr_D_dumps;
      for ( i = 0; i < nr_D_dumps; i++ ) {
        clov_vect_b_o[blockDim.x * i + threadIdx.x] =
            ( op_oe_vect + 42 * nr_block_even_sites + cu_block_ID * blockDim.x * nr_D_dumps + blockDim.x * i +
              threadIdx.x )[0];
      }
    }

    if ( blockDim.x > 32 ) __syncthreads();

    // FUNCTION: chi = D_{oo}^{-1} * eta_{0}
    if ( idx < 2 * nr_block_odd_sites ) {
      _cuda_block_diag_oo_inv_PRECISION_2threads_opt( out_o, in_o, start, s, idx, clov_vect_b_o, csw );
    }

    if ( blockDim.x > 32 ) __syncthreads();

    // odd
    if ( idx < 2 * nr_block_odd_sites ) {
      for ( i = 0; i < 6; i++ ) {
        ( out + 12 * nr_block_even_sites + cu_block_ID * blockDim.x * 6 + blockDim.x * i + threadIdx.x )[0] =
            out_o[blockDim.x * i + threadIdx.x];
      }
    }

  } else {
    // this operator is stored in column form!
    //cu_config_PRECISION *op_oe_vect = s->op.oe_clover_vectorized;
    cu_config_PRECISION *op_oe_vect = s->op.oe_clover_gpustorg;
    op_oe_vect += ( start / num_latt_site_var ) * size_D_oeclov;

    // offsetting to the <odd> portion of the DD block
    in += 12 * nr_block_even_sites;
    out += 12 * nr_block_even_sites;
    op_oe_vect += 12 * nr_block_even_sites;

    // shift idx to live at the beginning of the half-site for the threads's corresponding site
    idx *= 6;

    for ( i = 0; i < 6; i++ ) { out[idx + i] = cu_cdiv_PRECISION( in[idx + i], op_oe_vect[idx + i] ); }
  }
}


/**
 * out = D_ee in on the even sites of the domain-decomposition blocks (6 threads per site).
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
 */
__global__ void cuda_block_diag_ee_PRECISION_6threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                           schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                           double csw, int nr_threads_per_DD_block,
                                                           int *DD_blocks_to_compute, int num_latt_site_var,
                                                           block_struct *block ) {
  int i, idx, DD_block_id, block_id, cublocks_per_DD_block, cu_block_ID, size_D_oeclov, start, nr_D_dumps;
  int nr_block_odd_sites;

  cu_cmplx_PRECISION *shared_data_loc, *in_o, *out_o, *clov_vect_b_o;

  //nr_block_even_sites = s->num_block_even_sites;
  nr_block_odd_sites = s->num_block_odd_sites;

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

  // the size of the local matrix to apply
  //size_D_oeclov = (csw!=0.0) ? 72 : 12;
  size_D_oeclov = ( csw != 0.0 ) ? 42 : 12;

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in += start;

  if ( csw != 0 ) {

    // this operator is stored in column form!
    //cu_config_PRECISION *op_oe_vect = s->op.oe_clover_vectorized;
    cu_config_PRECISION *op_oe_vect = s->op.oe_clover_gpustorg;
    // FIXME: instead of 12, use num_latt_site_var
    op_oe_vect += ( start / 12 ) * size_D_oeclov;

    extern __shared__ cu_cmplx_PRECISION shared_data[];

    shared_data_loc = shared_data;

    in_o = shared_data_loc + 0 * ( 2 * blockDim.x );
    out_o = shared_data_loc + 1 * ( 2 * blockDim.x );

    clov_vect_b_o = (cu_cmplx_PRECISION *)( (cu_cmplx_PRECISION *)shared_data_loc + 2 * ( 2 * blockDim.x ) );

    // odd
    if ( idx < 6 * nr_block_odd_sites ) {
      for ( i = 0; i < 2; i++ ) {
        //in_o[blockDim.x*i + threadIdx.x] = ( in + 12*nr_block_even_sites + cu_block_ID*blockDim.x*2 +
        // blockDim.x*i + threadIdx.x )[0];
        in_o[blockDim.x * i + threadIdx.x] = ( in + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0];
      }
      // the factor of 12 comes from (the factor of 16 comes from the nr of lattice sites per CUDA block: 96/6 = 16):
      // 72*16=1152 ----> 1152/96=12. This implies 12 dumps of data into shared_memory
      nr_D_dumps = ( blockDim.x / 6 ) * size_D_oeclov / blockDim.x; // = 7 always
      //nr_D_dumps /= nr_D_dumps;
      for ( i = 0; i < nr_D_dumps; i++ ) {
        //clov_vect_b_o[blockDim.x*i + threadIdx.x] = ( op_oe_vect + 42*nr_block_even_sites +
        // cu_block_ID*blockDim.x*nr_D_dumps + blockDim.x*i + threadIdx.x )[0];
        clov_vect_b_o[blockDim.x * i + threadIdx.x] =
            ( op_oe_vect + cu_block_ID * blockDim.x * nr_D_dumps + blockDim.x * i + threadIdx.x )[0];
      }
    }
    __syncthreads();
    // FUNCTION: chi = D_{oo}^{-1} * eta_{0}
    if ( idx < 6 * nr_block_odd_sites ) {
      _cuda_block_diag_ee_PRECISION_6threads_opt( out_o, in_o, start, s, idx, clov_vect_b_o, csw );
    }
    __syncthreads();
    // odd
    if ( idx < 6 * nr_block_odd_sites ) {
      for ( i = 0; i < 2; i++ ) {
        //( out + 12*nr_block_even_sites + cu_block_ID*blockDim.x*2 + blockDim.x*i + threadIdx.x )[0] =
        // out_o[blockDim.x*i + threadIdx.x];
        ( out + cu_block_ID * blockDim.x * 2 + blockDim.x * i + threadIdx.x )[0] = out_o[blockDim.x * i + threadIdx.x];
      }
    }
  } else {

    // this operator is stored in column form!
    //cu_config_PRECISION *op_oe_vect = s->op.oe_clover_vectorized;
    cu_config_PRECISION *op_oe_vect = s->op.oe_clover_gpustorg;
    op_oe_vect += ( start / num_latt_site_var ) * size_D_oeclov;

    // shift idx to live at the beginning of the (1/6-th)-of-site for the threads's corresponding site
    idx *= 2;

    for ( i = 0; i < 2; i++ ) { out[idx + i] = cu_cmul_PRECISION( in[idx + i], op_oe_vect[idx + i] ); }
  }
}


/**
 * out = D_ee in on the even sites of the domain-decomposition blocks (2 threads per site).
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
 */
__global__ void cuda_block_diag_ee_PRECISION_2threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                           schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                           double csw, int nr_threads_per_DD_block,
                                                           int *DD_blocks_to_compute, int num_latt_site_var,
                                                           block_struct *block ) {
  int i, idx, DD_block_id, block_id, cublocks_per_DD_block, cu_block_ID, size_D_oeclov, start, nr_D_dumps;
  int nr_block_odd_sites;

  cu_cmplx_PRECISION *shared_data_loc, *in_o, *out_o, *clov_vect_b_o;

  //nr_block_even_sites = s->num_block_even_sites;
  nr_block_odd_sites = s->num_block_odd_sites;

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

  // the size of the local matrix to apply
  //size_D_oeclov = (csw!=0.0) ? 72 : 12;
  size_D_oeclov = ( csw != 0.0 ) ? 42 : 12;

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in += start;

  if ( csw != 0.0 ) {

    // this operator is stored in column form!
    //cu_config_PRECISION *op_oe_vect = s->op.oe_clover_vectorized;
    cu_config_PRECISION *op_oe_vect = s->op.oe_clover_gpustorg;
    // FIXME: instead of 12, use num_latt_site_var
    op_oe_vect += ( start / 12 ) * size_D_oeclov;

    extern __shared__ cu_cmplx_PRECISION shared_data[];

    shared_data_loc = shared_data;

    in_o = shared_data_loc + 0 * ( 6 * blockDim.x );
    out_o = shared_data_loc + 1 * ( 6 * blockDim.x );

    clov_vect_b_o = (cu_cmplx_PRECISION *)( (cu_cmplx_PRECISION *)shared_data_loc + 2 * ( 6 * blockDim.x ) );

    // odd
    if ( idx < 2 * nr_block_odd_sites ) {
      for ( i = 0; i < 6; i++ ) {
        //in_o[blockDim.x*i + threadIdx.x] = ( in + 12*nr_block_even_sites + cu_block_ID*blockDim.x*2 +
        // blockDim.x*i + threadIdx.x )[0];
        in_o[blockDim.x * i + threadIdx.x] = ( in + cu_block_ID * blockDim.x * 6 + blockDim.x * i + threadIdx.x )[0];
      }
      // the factor of 12 comes from (the factor of 16 comes from the nr of lattice sites per CUDA block: 96/6 = 16):
      // 72*16=1152 ----> 1152/96=12. This implies 12 dumps of data into shared_memory
      nr_D_dumps = ( blockDim.x / 2 ) * size_D_oeclov / blockDim.x; // = 7 always
      //nr_D_dumps /= nr_D_dumps;
      for ( i = 0; i < nr_D_dumps; i++ ) {
        //clov_vect_b_o[blockDim.x*i + threadIdx.x] = ( op_oe_vect + 42*nr_block_even_sites +
        // cu_block_ID*blockDim.x*nr_D_dumps + blockDim.x*i + threadIdx.x )[0];
        clov_vect_b_o[blockDim.x * i + threadIdx.x] =
            ( op_oe_vect + cu_block_ID * blockDim.x * nr_D_dumps + blockDim.x * i + threadIdx.x )[0];
      }
    }

    if ( blockDim.x > 32 ) __syncthreads();

    // FUNCTION: chi = D_{oo}^{-1} * eta_{0}
    if ( idx < 2 * nr_block_odd_sites ) {
      _cuda_block_diag_ee_PRECISION_2threads_opt( out_o, in_o, start, s, idx, clov_vect_b_o, csw );
    }

    if ( blockDim.x > 32 ) __syncthreads();

    // update tmp2 and tmp3
    // odd
    if ( idx < 2 * nr_block_odd_sites ) {
      for ( i = 0; i < 6; i++ ) {
        //( out + 12*nr_block_even_sites + cu_block_ID*blockDim.x*2 + blockDim.x*i + threadIdx.x )[0] =
        // out_o[blockDim.x*i + threadIdx.x];
        ( out + cu_block_ID * blockDim.x * 6 + blockDim.x * i + threadIdx.x )[0] = out_o[blockDim.x * i + threadIdx.x];
      }
    }

  } else {

    cu_config_PRECISION *op_oe_vect = s->op.oe_clover_gpustorg;
    op_oe_vect += ( start / num_latt_site_var ) * size_D_oeclov;

    idx *= 6;

    for ( i = 0; i < 6; i++ ) { out[idx + i] = cu_cmul_PRECISION( in[idx + i], op_oe_vect[idx + i] ); }
  }
}


/**
 * eta += hopping term of the domain-decomposition blocks: contributions from the forward neighbors x+mu in
 * direction ext_dir, inside each block, on the sites selected by amount (6 threads per site, links read from
 * global memory; gamma_val and gamma_coo, the gamma matrices, are loaded into shared memory).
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
 * @param ext_dir direction (0..3)
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 */
__global__ void cuda_block_n_hopping_term_PRECISION_plus_6threads_naive(
    cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in, schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
    int nr_threads_per_DD_block, int *DD_blocks_to_compute, int num_latt_site_var, block_struct *block, int ext_dir,
    int amount ) {
  int idx, *gamma_coo, DD_block_id, block_id, start;
  cu_cmplx_PRECISION *gamma_val, *shared_data, *tmp_loc;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in += start;

  extern __shared__ cu_cmplx_PRECISION shared_data_bare[];
  shared_data = shared_data_bare;

  gamma_coo = (int *)shared_data;
  shared_data = (cu_cmplx_PRECISION *)( (int *)shared_data + 16 );

  gamma_val = shared_data;
  shared_data = shared_data + 16;

  tmp_loc = shared_data;
  shared_data = shared_data + 2 * blockDim.x;

  // loading gamma coordinates into shared memory
  if ( threadIdx.x < 16 ) { gamma_coo[threadIdx.x] = s->gamma_info_coo[threadIdx.x]; }
  // loading gamma values into shared memory
  if ( threadIdx.x < 16 ) { gamma_val[threadIdx.x] = s->gamma_info_vals[threadIdx.x]; }
  // initializing to zero a local buffer for temporary computations
  //if(idx < 6*nr_block_even_sites){
  if ( idx < 6 * ( ( amount == _EVEN_SITES ) ? ( s->dir_length_even[ext_dir] ) : ( s->dir_length_odd[ext_dir] ) ) ) {
    tmp_loc[threadIdx.x] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
    tmp_loc[threadIdx.x + blockDim.x] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
  }
  __syncthreads();
  _cuda_block_n_hopping_term_PRECISION_plus_6threads_naive( out, in, start, amount, s, idx, tmp_loc, ext_dir, gamma_coo,
                                                            gamma_val );
}


/**
 * eta += hopping term of the domain-decomposition blocks: contributions from the forward neighbors x+mu in
 * direction ext_dir, inside each block, on the sites selected by amount (2 threads per site, links staged in
 * shared memory; gamma_val and gamma_coo, the gamma matrices, are loaded into shared memory).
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
 * @param ext_dir direction (0..3)
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 */
__global__ void cuda_block_n_hopping_term_PRECISION_plus_2threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                                       schwarz_PRECISION_struct_on_gpu *s,
                                                                       int thread_id, double csw,
                                                                       int nr_threads_per_DD_block,
                                                                       int *DD_blocks_to_compute, int num_latt_site_var,
                                                                       block_struct *block, int ext_dir, int amount ) {
  int idx, i, *gamma_coo, start, int_offset_Dgpu, sites_offset_Dgpu, nr_dumps_Dgpu;
  cu_cmplx_PRECISION *gamma_val, *Dgpu_local, *tmp_loc, *Dgpu;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  DD_gateway_hopping( s, DD_blocks_to_compute, nr_threads_per_DD_block, num_latt_site_var, &idx, &start,
                      &int_offset_Dgpu, &sites_offset_Dgpu, &out, &in, &nr_dumps_Dgpu, &gamma_coo, &gamma_val, &tmp_loc,
                      &Dgpu_local, amount, block, ext_dir, 2 );

  // due to computing the _plus_ kernel
  int_offset_Dgpu += 0 * 8;
  if ( amount == _EVEN_SITES ) {
    int_offset_Dgpu += 0 * 4;
  } else if ( amount == _ODD_SITES ) {
    int_offset_Dgpu += 1 * 4;
  } else {
    // TODO
  }

  // each site-and-dir of Dgpu has 9 entries
  // created offset of Dgpu
  Dgpu = s->op.Dgpu[int_offset_Dgpu] + sites_offset_Dgpu * 9;
  for ( i = 0; i < nr_dumps_Dgpu; i++ ) {
    // not all threads are needed when loading Dgpu
    if ( ( i * blockDim.x + idx % blockDim.x ) < ( ( blockDim.x / 2 ) * 9 ) ) {
      Dgpu_local[i * blockDim.x + threadIdx.x] = Dgpu[i * blockDim.x + threadIdx.x];
    }
  }
  if ( blockDim.x > 32 ) __syncthreads();
  _cuda_block_n_hopping_term_PRECISION_plus_2threads_opt( out, in, start, amount, s, idx, tmp_loc, ext_dir, Dgpu_local,
                                                          gamma_coo, gamma_val );
}


/**
 * eta += hopping term of the domain-decomposition blocks: contributions from the forward neighbors x+mu in
 * direction ext_dir, inside each block, on the sites selected by amount (6 threads per site, links staged in
 * shared memory; gamma_val and gamma_coo, the gamma matrices, are loaded into shared memory).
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
 * @param ext_dir direction (0..3)
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 */
__global__ void cuda_block_n_hopping_term_PRECISION_plus_6threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                                       schwarz_PRECISION_struct_on_gpu *s,
                                                                       int thread_id, double csw,
                                                                       int nr_threads_per_DD_block,
                                                                       int *DD_blocks_to_compute, int num_latt_site_var,
                                                                       block_struct *block, int ext_dir, int amount ) {
  int idx, i, *gamma_coo, start, int_offset_Dgpu, sites_offset_Dgpu, nr_dumps_Dgpu;
  cu_cmplx_PRECISION *gamma_val, *Dgpu_local, *tmp_loc, *Dgpu;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  DD_gateway_hopping( s, DD_blocks_to_compute, nr_threads_per_DD_block, num_latt_site_var, &idx, &start,
                      &int_offset_Dgpu, &sites_offset_Dgpu, &out, &in, &nr_dumps_Dgpu, &gamma_coo, &gamma_val, &tmp_loc,
                      &Dgpu_local, amount, block, ext_dir, 6 );

  // due to computing the _plus_ kernel
  int_offset_Dgpu += 0 * 8;
  if ( amount == _EVEN_SITES ) {
    int_offset_Dgpu += 0 * 4;
  } else if ( amount == _ODD_SITES ) {
    int_offset_Dgpu += 1 * 4;
  } else {
    // TODO
  }

  // each site-and-dir of Dgpu has 9 entries
  // created offset of Dgpu
  Dgpu = s->op.Dgpu[int_offset_Dgpu] + sites_offset_Dgpu * 9;
  for ( i = 0; i < nr_dumps_Dgpu; i++ ) {
    // not all threads are needed when loading Dgpu
    if ( ( i * blockDim.x + idx % blockDim.x ) < ( ( blockDim.x / 6 ) * 9 ) ) {
      Dgpu_local[i * blockDim.x + threadIdx.x] = Dgpu[i * blockDim.x + threadIdx.x];
    }
  }
  __syncthreads();
  _cuda_block_n_hopping_term_PRECISION_plus_6threads_opt( out, in, start, amount, s, idx, tmp_loc, ext_dir, Dgpu_local,
                                                          gamma_coo, gamma_val );
}


/**
 * eta += hopping term of the domain-decomposition blocks: contributions from the backward neighbors x-mu in
 * direction ext_dir, inside each block, on the sites selected by amount (6 threads per site, links read from
 * global memory; gamma_val and gamma_coo, the gamma matrices, are loaded into shared memory).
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
 * @param ext_dir direction (0..3)
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 */
__global__ void cuda_block_n_hopping_term_PRECISION_minus_6threads_naive(
    cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in, schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
    int nr_threads_per_DD_block, int *DD_blocks_to_compute, int num_latt_site_var, block_struct *block, int ext_dir,
    int amount ) {
  int idx, DD_block_id, block_id, start, nr_block_even_sites;
  cu_cmplx_PRECISION *tmp_loc, *shared_data_loc;

  idx = threadIdx.x + blockDim.x * blockIdx.x;
  nr_block_even_sites = s->num_block_even_sites;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in += start;

  extern __shared__ cu_cmplx_PRECISION shared_data[];

  // a part of shared_memory is dedicated to even sites, the rest to odd sites
  shared_data_loc = shared_data;

  //the following are 'bare' values, i.e. with respect to the 0th element within a CUDA block
  // EVEN
  tmp_loc = shared_data_loc;
  if ( idx < 6 * nr_block_even_sites ) {
    tmp_loc[threadIdx.x] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
    tmp_loc[threadIdx.x + blockDim.x] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
  } //even
  _cuda_block_n_hopping_term_PRECISION_minus_6threads_naive( out, in, start, amount, s, idx, tmp_loc, ext_dir );
}


/**
 * eta += hopping term of the domain-decomposition blocks: contributions from the backward neighbors x-mu in
 * direction ext_dir, inside each block, on the sites selected by amount (2 threads per site, links staged in
 * shared memory; gamma_val and gamma_coo, the gamma matrices, are loaded into shared memory).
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
 * @param ext_dir direction (0..3)
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 */
__global__ void cuda_block_n_hopping_term_PRECISION_minus_2threads_opt(
    cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in, schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
    int nr_threads_per_DD_block, int *DD_blocks_to_compute, int num_latt_site_var, block_struct *block, int ext_dir,
    int amount ) {
  int idx, i, *gamma_coo, start, int_offset_Dgpu, sites_offset_Dgpu, nr_dumps_Dgpu;
  cu_cmplx_PRECISION *gamma_val, *Dgpu_local, *tmp_loc, *Dgpu;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  DD_gateway_hopping( s, DD_blocks_to_compute, nr_threads_per_DD_block, num_latt_site_var, &idx, &start,
                      &int_offset_Dgpu, &sites_offset_Dgpu, &out, &in, &nr_dumps_Dgpu, &gamma_coo, &gamma_val, &tmp_loc,
                      &Dgpu_local, amount, block, ext_dir, 2 );

  int_offset_Dgpu = ext_dir;
  // due to computing the _minus_ kernel
  int_offset_Dgpu += 1 * 8;
  if ( amount == _EVEN_SITES ) {
    int_offset_Dgpu += 0 * 4;
  } else if ( amount == _ODD_SITES ) {
    int_offset_Dgpu += 1 * 4;
  } else {
    // TODO
  }

  // created offset of Dgpu
  Dgpu = s->op.Dgpu[int_offset_Dgpu] + sites_offset_Dgpu * 9;
  for ( i = 0; i < nr_dumps_Dgpu; i++ ) {
    // not all threads are needed when loading Dgpu
    if ( ( i * blockDim.x + idx % blockDim.x ) < ( ( blockDim.x / 2 ) * 9 ) ) {
      Dgpu_local[i * blockDim.x + threadIdx.x] = Dgpu[i * blockDim.x + threadIdx.x];
    }
  }
  if ( blockDim.x > 32 ) __syncthreads();
  _cuda_block_n_hopping_term_PRECISION_minus_2threads_opt( out, in, start, amount, s, idx, tmp_loc, ext_dir, Dgpu_local,
                                                           gamma_val, gamma_coo );
}


/**
 * eta += hopping term of the domain-decomposition blocks: contributions from the backward neighbors x-mu in
 * direction ext_dir, inside each block, on the sites selected by amount (6 threads per site, links staged in
 * shared memory; gamma_val and gamma_coo, the gamma matrices, are loaded into shared memory).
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
 * @param ext_dir direction (0..3)
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 */
__global__ void cuda_block_n_hopping_term_PRECISION_minus_6threads_opt(
    cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in, schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
    int nr_threads_per_DD_block, int *DD_blocks_to_compute, int num_latt_site_var, block_struct *block, int ext_dir,
    int amount ) {
  int idx, i, *gamma_coo, start, int_offset_Dgpu, sites_offset_Dgpu, nr_dumps_Dgpu;
  cu_cmplx_PRECISION *gamma_val, *Dgpu_local, *tmp_loc, *Dgpu;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  DD_gateway_hopping( s, DD_blocks_to_compute, nr_threads_per_DD_block, num_latt_site_var, &idx, &start,
                      &int_offset_Dgpu, &sites_offset_Dgpu, &out, &in, &nr_dumps_Dgpu, &gamma_coo, &gamma_val, &tmp_loc,
                      &Dgpu_local, amount, block, ext_dir, 6 );

  int_offset_Dgpu = ext_dir;
  // due to computing the _minus_ kernel
  int_offset_Dgpu += 1 * 8;
  if ( amount == _EVEN_SITES ) {
    int_offset_Dgpu += 0 * 4;
  } else if ( amount == _ODD_SITES ) {
    int_offset_Dgpu += 1 * 4;
  } else {
    // TODO
  }

  // created offset of Dgpu
  Dgpu = s->op.Dgpu[int_offset_Dgpu] + sites_offset_Dgpu * 9;
  for ( i = 0; i < nr_dumps_Dgpu; i++ ) {
    // not all threads are needed when loading Dgpu
    if ( ( i * blockDim.x + idx % blockDim.x ) < ( ( blockDim.x / 6 ) * 9 ) ) {
      Dgpu_local[i * blockDim.x + threadIdx.x] = Dgpu[i * blockDim.x + threadIdx.x];
    }
  }
  __syncthreads();
  _cuda_block_n_hopping_term_PRECISION_minus_6threads_opt( out, in, start, amount, s, idx, tmp_loc, ext_dir, Dgpu_local,
                                                           gamma_val, gamma_coo );
}


/**
 * eta -= hopping term of the domain-decomposition blocks: contributions from the forward neighbors x+mu in
 * direction ext_dir, inside each block, on the sites selected by amount (6 threads per site, links read from
 * global memory; gamma_val and gamma_coo, the gamma matrices, are loaded into shared memory).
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
 * @param ext_dir direction (0..3)
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 */
__global__ void cuda_block_hopping_term_PRECISION_plus_6threads_naive( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                                       schwarz_PRECISION_struct_on_gpu *s,
                                                                       int thread_id, double csw,
                                                                       int nr_threads_per_DD_block,
                                                                       int *DD_blocks_to_compute, int num_latt_site_var,
                                                                       block_struct *block, int ext_dir, int amount ) {
  int idx, *gamma_coo, DD_block_id, block_id, start;
  cu_cmplx_PRECISION *gamma_val;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in += start;

  extern __shared__ cu_cmplx_PRECISION shared_data_bare[];
  cu_cmplx_PRECISION *shared_data = shared_data_bare;

  gamma_coo = (int *)shared_data;
  shared_data = (cu_cmplx_PRECISION *)( (int *)shared_data + 16 );

  gamma_val = shared_data;
  shared_data = shared_data + 16;

  cu_cmplx_PRECISION *tmp_loc;
  tmp_loc = shared_data;
  shared_data = shared_data + 2 * blockDim.x;

  // loading gamma coordinates into shared memory
  if ( threadIdx.x < 16 ) { gamma_coo[threadIdx.x] = s->gamma_info_coo[threadIdx.x]; }

  // loading gamma values into shared memory
  if ( threadIdx.x < 16 ) { gamma_val[threadIdx.x] = s->gamma_info_vals[threadIdx.x]; }

  // initializing to zero a local buffer for temporary computations
  //if(idx < 6*nr_block_even_sites){
  if ( idx < 6 * ( ( amount == _EVEN_SITES ) ? ( s->dir_length_even[ext_dir] ) : ( s->dir_length_odd[ext_dir] ) ) ) {
    tmp_loc[threadIdx.x] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
    tmp_loc[threadIdx.x + blockDim.x] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
  }
  __syncthreads();
  _cuda_block_hopping_term_PRECISION_plus_6threads_naive( out, in, start, amount, s, idx, tmp_loc, ext_dir, gamma_coo,
                                                          gamma_val );
}


/**
 * eta -= hopping term of the domain-decomposition blocks: contributions from the forward neighbors x+mu in
 * direction ext_dir, inside each block, on the sites selected by amount (2 threads per site, links staged in
 * shared memory; gamma_val and gamma_coo, the gamma matrices, are loaded into shared memory).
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
 * @param ext_dir direction (0..3)
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 */
__global__ void cuda_block_hopping_term_PRECISION_plus_2threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                                     schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                     double csw, int nr_threads_per_DD_block,
                                                                     int *DD_blocks_to_compute, int num_latt_site_var,
                                                                     block_struct *block, int ext_dir, int amount ) {
  int idx, i, *gamma_coo, start, int_offset_Dgpu, sites_offset_Dgpu, nr_dumps_Dgpu;
  cu_cmplx_PRECISION *gamma_val, *Dgpu_local, *tmp_loc, *Dgpu;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  DD_gateway_hopping( s, DD_blocks_to_compute, nr_threads_per_DD_block, num_latt_site_var, &idx, &start,
                      &int_offset_Dgpu, &sites_offset_Dgpu, &out, &in, &nr_dumps_Dgpu, &gamma_coo, &gamma_val, &tmp_loc,
                      &Dgpu_local, amount, block, ext_dir, 2 );

  int_offset_Dgpu = ext_dir;
  // due to computing the _minus_ kernel
  int_offset_Dgpu += 0 * 8;
  if ( amount == _EVEN_SITES ) {
    int_offset_Dgpu += 0 * 4;
  } else if ( amount == _ODD_SITES ) {
    int_offset_Dgpu += 1 * 4;
  } else {
    // TODO
  }

  // created offset of Dgpu
  Dgpu = s->op.Dgpu[int_offset_Dgpu] + sites_offset_Dgpu * 9;

  for ( i = 0; i < nr_dumps_Dgpu; i++ ) {
    // not all threads are needed when loading Dgpu
    if ( ( i * blockDim.x + idx % blockDim.x ) < ( ( blockDim.x / 2 ) * 9 ) ) {
      Dgpu_local[i * blockDim.x + threadIdx.x] = Dgpu[i * blockDim.x + threadIdx.x];
    }
  }
  if ( blockDim.x > 32 ) __syncthreads();
  _cuda_block_hopping_term_PRECISION_plus_2threads_opt( out, in, start, amount, s, idx, tmp_loc, ext_dir, Dgpu_local,
                                                        gamma_coo, gamma_val );
}


/**
 * eta -= hopping term of the domain-decomposition blocks: contributions from the forward neighbors x+mu in
 * direction ext_dir, inside each block, on the sites selected by amount (6 threads per site, links staged in
 * shared memory; gamma_val and gamma_coo, the gamma matrices, are loaded into shared memory).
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
 * @param ext_dir direction (0..3)
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 */
__global__ void cuda_block_hopping_term_PRECISION_plus_6threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                                     schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                     double csw, int nr_threads_per_DD_block,
                                                                     int *DD_blocks_to_compute, int num_latt_site_var,
                                                                     block_struct *block, int ext_dir, int amount ) {
  int idx, i, *gamma_coo, start, int_offset_Dgpu, sites_offset_Dgpu, nr_dumps_Dgpu;
  cu_cmplx_PRECISION *gamma_val, *Dgpu_local, *tmp_loc, *Dgpu;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  DD_gateway_hopping( s, DD_blocks_to_compute, nr_threads_per_DD_block, num_latt_site_var, &idx, &start,
                      &int_offset_Dgpu, &sites_offset_Dgpu, &out, &in, &nr_dumps_Dgpu, &gamma_coo, &gamma_val, &tmp_loc,
                      &Dgpu_local, amount, block, ext_dir, 6 );

  int_offset_Dgpu = ext_dir;
  // due to computing the _minus_ kernel
  int_offset_Dgpu += 0 * 8;
  if ( amount == _EVEN_SITES ) {
    int_offset_Dgpu += 0 * 4;
  } else if ( amount == _ODD_SITES ) {
    int_offset_Dgpu += 1 * 4;
  } else {
    // TODO
  }

  // created offset of Dgpu
  Dgpu = s->op.Dgpu[int_offset_Dgpu] + sites_offset_Dgpu * 9;

  for ( i = 0; i < nr_dumps_Dgpu; i++ ) {
    // not all threads are needed when loading Dgpu
    if ( ( i * blockDim.x + idx % blockDim.x ) < ( ( blockDim.x / 6 ) * 9 ) ) {
      Dgpu_local[i * blockDim.x + threadIdx.x] = Dgpu[i * blockDim.x + threadIdx.x];
    }
  }
  __syncthreads();
  _cuda_block_hopping_term_PRECISION_plus_6threads_opt( out, in, start, amount, s, idx, tmp_loc, ext_dir, Dgpu_local,
                                                        gamma_coo, gamma_val );
}


/**
 * eta -= hopping term of the domain-decomposition blocks: contributions from the backward neighbors x-mu in
 * direction ext_dir, inside each block, on the sites selected by amount (6 threads per site, links read from
 * global memory; gamma_val and gamma_coo, the gamma matrices, are loaded into shared memory).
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
 * @param ext_dir direction (0..3)
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 */
__global__ void cuda_block_hopping_term_PRECISION_minus_6threads_naive(
    cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in, schwarz_PRECISION_struct_on_gpu *s, int thread_id, double csw,
    int nr_threads_per_DD_block, int *DD_blocks_to_compute, int num_latt_site_var, block_struct *block, int ext_dir,
    int amount ) {
  int idx, DD_block_id, block_id, start, nr_block_even_sites;
  cu_cmplx_PRECISION *shared_data_loc, *tmp_loc;

  idx = threadIdx.x + blockDim.x * blockIdx.x;
  nr_block_even_sites = s->num_block_even_sites;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx / nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx % nr_threads_per_DD_block;

  // this int will be the ACTUAL DD block ID, in the sense of accessing data from e.g. block_struct* block
  block_id = DD_blocks_to_compute[DD_block_id];

  // this is the DD-block start of the spinors (phi, r, latest_iter and temporary ones)
  start = block[block_id].start * num_latt_site_var;

  out += start;
  in += start;

  extern __shared__ cu_cmplx_PRECISION shared_data[];

  // a part of shared_memory is dedicated to even sites, the rest to odd sites
  shared_data_loc = shared_data;

  //the following are 'bare' values, i.e. with respect to the 0th element within a CUDA block
  // EVEN
  tmp_loc = shared_data_loc;

  if ( idx < 6 * nr_block_even_sites ) {
    tmp_loc[threadIdx.x] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
    tmp_loc[threadIdx.x + blockDim.x] = make_cu_cmplx_PRECISION( 0.0, 0.0 );
  } //even
  _cuda_block_hopping_term_PRECISION_minus_6threads_naive( out, in, start, amount, s, idx, tmp_loc, ext_dir );
}


/**
 * eta -= hopping term of the domain-decomposition blocks: contributions from the backward neighbors x-mu in
 * direction ext_dir, inside each block, on the sites selected by amount (2 threads per site, links staged in
 * shared memory; gamma_val and gamma_coo, the gamma matrices, are loaded into shared memory).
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
 * @param ext_dir direction (0..3)
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 */
__global__ void cuda_block_hopping_term_PRECISION_minus_2threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                                      schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                      double csw, int nr_threads_per_DD_block,
                                                                      int *DD_blocks_to_compute, int num_latt_site_var,
                                                                      block_struct *block, int ext_dir, int amount ) {
  int idx, i, *gamma_coo, start, int_offset_Dgpu, sites_offset_Dgpu, nr_dumps_Dgpu;
  cu_cmplx_PRECISION *gamma_val, *Dgpu_local, *tmp_loc, *Dgpu;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  DD_gateway_hopping( s, DD_blocks_to_compute, nr_threads_per_DD_block, num_latt_site_var, &idx, &start,
                      &int_offset_Dgpu, &sites_offset_Dgpu, &out, &in, &nr_dumps_Dgpu, &gamma_coo, &gamma_val, &tmp_loc,
                      &Dgpu_local, amount, block, ext_dir, 2 );

  int_offset_Dgpu = ext_dir;
  // due to computing the _minus_ kernel
  int_offset_Dgpu += 1 * 8;
  if ( amount == _EVEN_SITES ) {
    int_offset_Dgpu += 0 * 4;
  } else if ( amount == _ODD_SITES ) {
    int_offset_Dgpu += 1 * 4;
  } else {
    // TODO
  }

  // created offset of Dgpu
  Dgpu = s->op.Dgpu[int_offset_Dgpu] + sites_offset_Dgpu * 9;
  for ( i = 0; i < nr_dumps_Dgpu; i++ ) {
    // not all threads are needed when loading Dgpu
    if ( ( i * blockDim.x + idx % blockDim.x ) < ( ( blockDim.x / 2 ) * 9 ) ) {
      Dgpu_local[i * blockDim.x + threadIdx.x] = Dgpu[i * blockDim.x + threadIdx.x];
    }
  }
  if ( blockDim.x > 32 ) __syncthreads();
  _cuda_block_hopping_term_PRECISION_minus_2threads_opt( out, in, start, amount, s, idx, tmp_loc, ext_dir, Dgpu_local,
                                                         gamma_coo, gamma_val );
}


/**
 * eta -= hopping term of the domain-decomposition blocks: contributions from the backward neighbors x-mu in
 * direction ext_dir, inside each block, on the sites selected by amount (6 threads per site, links staged in
 * shared memory; gamma_val and gamma_coo, the gamma matrices, are loaded into shared memory).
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
 * @param ext_dir direction (0..3)
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 */
__global__ void cuda_block_hopping_term_PRECISION_minus_6threads_opt( cu_cmplx_PRECISION *out, cu_cmplx_PRECISION *in,
                                                                      schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                      double csw, int nr_threads_per_DD_block,
                                                                      int *DD_blocks_to_compute, int num_latt_site_var,
                                                                      block_struct *block, int ext_dir, int amount ) {
  int idx, i, *gamma_coo, start, int_offset_Dgpu, sites_offset_Dgpu, nr_dumps_Dgpu;
  cu_cmplx_PRECISION *gamma_val, *Dgpu_local, *tmp_loc, *Dgpu;

  idx = threadIdx.x + blockDim.x * blockIdx.x;

  DD_gateway_hopping( s, DD_blocks_to_compute, nr_threads_per_DD_block, num_latt_site_var, &idx, &start,
                      &int_offset_Dgpu, &sites_offset_Dgpu, &out, &in, &nr_dumps_Dgpu, &gamma_coo, &gamma_val, &tmp_loc,
                      &Dgpu_local, amount, block, ext_dir, 6 );

  int_offset_Dgpu = ext_dir;
  // due to computing the _minus_ kernel
  int_offset_Dgpu += 1 * 8;
  if ( amount == _EVEN_SITES ) {
    int_offset_Dgpu += 0 * 4;
  } else if ( amount == _ODD_SITES ) {
    int_offset_Dgpu += 1 * 4;
  } else {
    // TODO
  }

  // created offset of Dgpu
  Dgpu = s->op.Dgpu[int_offset_Dgpu] + sites_offset_Dgpu * 9;
  for ( i = 0; i < nr_dumps_Dgpu; i++ ) {
    // not all threads are needed when loading Dgpu
    if ( ( i * blockDim.x + idx % blockDim.x ) < ( ( blockDim.x / 6 ) * 9 ) ) {
      Dgpu_local[i * blockDim.x + threadIdx.x] = Dgpu[i * blockDim.x + threadIdx.x];
    }
  }
  __syncthreads();
  _cuda_block_hopping_term_PRECISION_minus_6threads_opt( out, in, start, amount, s, idx, tmp_loc, ext_dir, Dgpu_local,
                                                         gamma_coo, gamma_val );
}


/**
 * Schur complement of the blocks, out = (D_ee - D_eo D_oo^-1 D_oe) in, on the sites sites_to_solve of the
 * given blocks, on a stream (the kernels of the operator parts as tuned in
 * g.CUDA_threads_per_lattice_site_type*).
 *
 * @param out output vector (GPU)
 * @param in input vector (GPU)
 * @param s Schwarz structure
 * @param l level
 * @param nr_DD_blocks_to_compute number of blocks to compute
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param streams CUDA streams
 * @param stream_id index of the CUDA stream
 * @param sites_to_solve _EVEN_SITES, _ODD_SITES or _FULL_SYSTEM
 */
extern "C" void cuda_apply_block_schur_complement_PRECISION( cuda_vector_PRECISION out, cuda_vector_PRECISION in,
                                                             schwarz_PRECISION_struct *s, level_struct *l,
                                                             int nr_DD_blocks_to_compute, int *DD_blocks_to_compute,
                                                             cudaStream_t *streams, int stream_id,
                                                             int sites_to_solve ) {
  if ( nr_DD_blocks_to_compute == 0 ) { return; }

  int dir, size_D_oeclov, threads_per_cublock_diagops, threads_per_cublock, nr_threads, nr_threads_per_DD_block;
  cu_cmplx_PRECISION **tmp, *tmp0, *tmp1;
  size_t tot_shared_mem;

  tmp = ( s->s_on_gpu_cpubuff ).oe_buf;
  tmp0 = tmp[0];
  tmp1 = tmp[1];

  // this is the size of the local matrix, i.e. per lattice site. 12^2=144, but ... (??)
  //size_D_oeclov = (g.csw!=0.0) ? 72 : 12;
  size_D_oeclov = ( g.csw != 0.0 ) ? 42 : 12;

  // -*-*-*-*-* DIAGONAL EVEN OPERATION : block_diag_ee_PRECISION( out, in, start, s, l, threading ); (tunable! -- type1)

  threads_per_cublock_diagops = g.CUDA_threads_per_CUDA_block_type1[0];

  // nr sites per DD block
  nr_threads = ( s->num_block_odd_sites > s->num_block_even_sites ) ? s->num_block_odd_sites : s->num_block_even_sites;
  nr_threads = nr_threads * g.CUDA_threads_per_lattice_site_type1[0]; // threads per site
  nr_threads = nr_threads * nr_DD_blocks_to_compute; // nr of DD blocks to compute

  nr_threads_per_DD_block = nr_threads / nr_DD_blocks_to_compute;

  // no shared memory needed in the simple operation of multiplying against a diagonal (when g.csw=0)
  if ( g.csw != 0.0 ) {
    tot_shared_mem = 2 * ( ( 12 / g.CUDA_threads_per_lattice_site_type1[0] ) * threads_per_cublock_diagops ) *
            sizeof( cu_cmplx_PRECISION ) +
        1 * size_D_oeclov * ( threads_per_cublock_diagops / g.CUDA_threads_per_lattice_site_type1[0] ) *
            sizeof( cu_config_PRECISION );
  } else {
    tot_shared_mem = 0;
  }

  if ( g.CUDA_threads_per_lattice_site_type1[0] == 6 ) {
    cuda_block_diag_ee_PRECISION_6threads_opt<<<nr_threads / threads_per_cublock_diagops, threads_per_cublock_diagops,
                                                tot_shared_mem, streams[stream_id]>>>(
        out, in, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute, l->num_lattice_site_var,
        ( s->cu_s ).block );
  } else if ( g.CUDA_threads_per_lattice_site_type1[0] == 2 ) {
    cuda_block_diag_ee_PRECISION_2threads_opt<<<nr_threads / threads_per_cublock_diagops, threads_per_cublock_diagops,
                                                tot_shared_mem, streams[stream_id]>>>(
        out, in, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute, l->num_lattice_site_var,
        ( s->cu_s ).block );
  } else {
    // change the following exit and error output
    if ( g.my_rank == 0 ) printf( "ERROR : CUDA threads per lattice site can be only 2 or 6 \n" );
    exit( 1 );
  }

  // -*-*-*-*-* DEFINE : vector_PRECISION_define( tmp[0], 0, start + 12*s->num_block_even_sites, start + s->block_vector_size, l ); ( use type2? ) (tunable! -- type2)

  nr_threads = ( s->num_block_odd_sites > s->num_block_even_sites ) ? s->num_block_odd_sites : s->num_block_even_sites;
  nr_threads = nr_threads * 12;
  nr_threads = nr_threads * nr_DD_blocks_to_compute;
  nr_threads_per_DD_block = nr_threads / nr_DD_blocks_to_compute;

  threads_per_cublock = 3 * g.CUDA_threads_per_CUDA_block_type2[0];

  cuda_block_oe_vector_PRECISION_define_12threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock, 0,
                                                        streams[stream_id]>>>(
      tmp0, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute, l->num_lattice_site_var,
      ( s->cu_s ).block, _ODD_SITES, make_cu_cmplx_PRECISION( 0.0, 0.0 ) );

  // -*-*-*-*-* HOPPING (tunable! -- type1)

  //block_hopping_term_PRECISION( tmp[0], in, start, _ODD_SITES, s, l, threading );

  threads_per_cublock = g.CUDA_threads_per_CUDA_block_type1[0];

  tot_shared_mem =
      1 * ( ( 12 / g.CUDA_threads_per_lattice_site_type1[0] ) * threads_per_cublock ) * sizeof( cu_cmplx_PRECISION ) +
      1 * 9 * ( threads_per_cublock / g.CUDA_threads_per_lattice_site_type1[0] ) * sizeof( cu_cmplx_PRECISION );
  //16*sizeof(cu_cmplx_PRECISION) + 16*sizeof(int);

  for ( dir = 0; dir < 4; dir++ ) {

    nr_threads = ( sites_to_solve == _EVEN_SITES ) ? s->dir_length_even[dir] : s->dir_length_odd[dir];
    nr_threads = nr_threads * g.CUDA_threads_per_lattice_site_type1[0];
    nr_threads = nr_threads * nr_DD_blocks_to_compute;
    nr_threads_per_DD_block = nr_threads / nr_DD_blocks_to_compute;

    if ( g.CUDA_threads_per_lattice_site_type1[0] == 6 ) {
      cuda_block_hopping_term_PRECISION_plus_6threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                            tot_shared_mem, streams[stream_id]>>>(
          tmp0, in, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute,
          l->num_lattice_site_var, ( s->cu_s ).block, dir, _ODD_SITES );
    } else if ( g.CUDA_threads_per_lattice_site_type1[0] == 2 ) {
      cuda_block_hopping_term_PRECISION_plus_2threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                            tot_shared_mem, streams[stream_id]>>>(
          tmp0, in, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute,
          l->num_lattice_site_var, ( s->cu_s ).block, dir, _ODD_SITES );
    } else {
      // change the following exit and error output
      if ( g.my_rank == 0 ) printf( "ERROR : CUDA threads per lattice site can be only 2 or 6 \n" );
      exit( 1 );
    }

    if ( g.CUDA_threads_per_lattice_site_type1[0] == 6 ) {
      cuda_block_hopping_term_PRECISION_minus_6threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                             tot_shared_mem, streams[stream_id]>>>(
          tmp0, in, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute,
          l->num_lattice_site_var, ( s->cu_s ).block, dir, _ODD_SITES );
    } else if ( g.CUDA_threads_per_lattice_site_type1[0] == 2 ) {
      cuda_block_hopping_term_PRECISION_minus_2threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                             tot_shared_mem, streams[stream_id]>>>(
          tmp0, in, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute,
          l->num_lattice_site_var, ( s->cu_s ).block, dir, _ODD_SITES );
    } else {
      // change the following exit and error output
      if ( g.my_rank == 0 ) printf( "ERROR : CUDA threads per lattice site can be only 2 or 6 \n" );
      exit( 1 );
    }
  }

  // -*-*-*-*-* INVERSION OF ODD BLOCK DIAGONAL (tunable! -- type1)

  //block_diag_oo_inv_PRECISION( tmp[1], tmp[0], start, s, l, threading );
  // diag_oo inv

  threads_per_cublock_diagops = g.CUDA_threads_per_CUDA_block_type1[0];

  // nr sites per DD block
  nr_threads = ( s->num_block_odd_sites > s->num_block_even_sites ) ? s->num_block_odd_sites : s->num_block_even_sites;
  nr_threads = nr_threads * g.CUDA_threads_per_lattice_site_type1[0]; // threads per site
  nr_threads = nr_threads * nr_DD_blocks_to_compute; // nr of DD blocks to compute
  nr_threads_per_DD_block = nr_threads / nr_DD_blocks_to_compute;

  // no shared memory needed when applying with diag (when g.csw=0)
  if ( g.csw != 0.0 ) {
    tot_shared_mem = 2 * ( ( 12 / g.CUDA_threads_per_lattice_site_type1[0] ) * threads_per_cublock_diagops ) *
            sizeof( cu_cmplx_PRECISION ) +
        1 * size_D_oeclov * ( threads_per_cublock_diagops / g.CUDA_threads_per_lattice_site_type1[0] ) *
            sizeof( cu_config_PRECISION );
  } else {
    tot_shared_mem = 0;
  }

  if ( g.CUDA_threads_per_lattice_site_type1[0] == 6 ) {
    cuda_block_diag_oo_inv_PRECISION_6threads_opt<<<nr_threads / threads_per_cublock_diagops,
                                                    threads_per_cublock_diagops, tot_shared_mem, streams[stream_id]>>>(
        tmp1, tmp0, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute,
        l->num_lattice_site_var, ( s->cu_s ).block );
  } else if ( g.CUDA_threads_per_lattice_site_type1[0] == 2 ) {
    cuda_block_diag_oo_inv_PRECISION_2threads_opt<<<nr_threads / threads_per_cublock_diagops,
                                                    threads_per_cublock_diagops, tot_shared_mem, streams[stream_id]>>>(
        tmp1, tmp0, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute,
        l->num_lattice_site_var, ( s->cu_s ).block );
  } else {
    // change the following exit and error output
    if ( g.my_rank == 0 ) printf( "ERROR : CUDA threads per lattice site can be only 2 or 6 \n" );
    exit( 1 );
  }

  // -*-*-*-*-* HOPPING NEGATIVE (tunable! -- type1)

  //block_n_hopping_term_PRECISION( out, tmp[1], start, _EVEN_SITES, s, l, threading );
  // hopping term, even sites

  threads_per_cublock = g.CUDA_threads_per_CUDA_block_type1[0];
  tot_shared_mem =
      1 * ( ( 12 / g.CUDA_threads_per_lattice_site_type1[0] ) * threads_per_cublock ) * sizeof( cu_cmplx_PRECISION ) +
      1 * 9 * ( threads_per_cublock / g.CUDA_threads_per_lattice_site_type1[0] ) * sizeof( cu_cmplx_PRECISION );
  //16*sizeof(cu_cmplx_PRECISION) + 16*sizeof(int);

  for ( dir = 0; dir < 4; dir++ ) {

    nr_threads = ( sites_to_solve == _EVEN_SITES ) ? s->dir_length_even[dir] : s->dir_length_odd[dir];
    nr_threads = nr_threads * g.CUDA_threads_per_lattice_site_type1[0];
    nr_threads = nr_threads * nr_DD_blocks_to_compute;
    nr_threads_per_DD_block = nr_threads / nr_DD_blocks_to_compute;

    if ( g.CUDA_threads_per_lattice_site_type1[0] == 6 ) {
      cuda_block_n_hopping_term_PRECISION_plus_6threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                              tot_shared_mem, streams[stream_id]>>>(
          out, tmp1, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute,
          l->num_lattice_site_var, ( s->cu_s ).block, dir, _EVEN_SITES );
    } else if ( g.CUDA_threads_per_lattice_site_type1[0] == 2 ) {
      cuda_block_n_hopping_term_PRECISION_plus_2threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                              tot_shared_mem, streams[stream_id]>>>(
          out, tmp1, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute,
          l->num_lattice_site_var, ( s->cu_s ).block, dir, _EVEN_SITES );
    } else {
      // change the following exit and error output
      if ( g.my_rank == 0 ) printf( "ERROR : CUDA threads per lattice site can be only 2 or 6 \n" );
      exit( 1 );
    }

    if ( g.CUDA_threads_per_lattice_site_type1[0] == 6 ) {
      cuda_block_n_hopping_term_PRECISION_minus_6threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                               tot_shared_mem, streams[stream_id]>>>(
          out, tmp1, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute,
          l->num_lattice_site_var, ( s->cu_s ).block, dir, _EVEN_SITES );
    } else if ( g.CUDA_threads_per_lattice_site_type1[0] == 2 ) {
      cuda_block_n_hopping_term_PRECISION_minus_2threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                               tot_shared_mem, streams[stream_id]>>>(
          out, tmp1, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute,
          l->num_lattice_site_var, ( s->cu_s ).block, dir, _EVEN_SITES );
    } else {
      // change the following exit and error output
      if ( g.my_rank == 0 ) printf( "ERROR : CUDA threads per lattice site can be only 2 or 6 \n" );
      exit( 1 );
    }
  }
}


/**
 * Copies the given blocks of in to out with one cudaMemcpyAsync per block (blocks not contiguous in memory).
 *
 * @param out output vector (GPU)
 * @param in input vector (GPU)
 * @param nr_DD_blocks_to_compute number of blocks to compute
 * @param s Schwarz structure
 * @param l level
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param streams CUDA streams
 */
extern "C" void cuda_blocks_vector_copy_noncontig_PRECISION_naive( cuda_vector_PRECISION out, cuda_vector_PRECISION in,
                                                                   int nr_DD_blocks_to_compute,
                                                                   schwarz_PRECISION_struct *s, level_struct *l,
                                                                   int *DD_blocks_to_compute, cudaStream_t *streams ) {
  if ( nr_DD_blocks_to_compute == 0 ) { return; }

  int i, b_start;
  for ( i = 0; i < nr_DD_blocks_to_compute; i++ ) {
    b_start = s->block[DD_blocks_to_compute[i]].start * l->num_lattice_site_var;
    cuda_vector_PRECISION_copy( (void *)out, (void *)in, b_start, s->block_vector_size, l, _D2D, _CUDA_ASYNC, 0,
                                streams );
  }
}


#ifdef CUDA_DYNAMIC_PARALLELISM
/**
 * Disabled: unused code that relies on CUDA Dynamic Parallelism (device-side kernel launches /
 * cudaMemcpyAsync). CDP is not supported under MPS, so its presence in the device-linked module makes every
 * kernel launch fail when several MPI ranks share one GPU. Use of dynamic parallelism --> good idea, but not
 * as good as odd-even launch (see cuda_block_oe_vector_PRECISION_copy_6threads_opt(...))  (kept for
 * reference).
 *
 * @param out output vector (GPU)
 * @param in input vector (GPU)
 * @param nr_DD_blocks_to_compute number of blocks to compute
 * @param s Schwarz structure
 * @param l level
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param streams CUDA streams
 * @param stream_id index of the CUDA stream
 */
extern "C" void cuda_blocks_vector_copy_noncontig_PRECISION_dyn( cuda_vector_PRECISION out, cuda_vector_PRECISION in,
                                                                 int nr_DD_blocks_to_compute,
                                                                 schwarz_PRECISION_struct *s, level_struct *l,
                                                                 int *DD_blocks_to_compute, cudaStream_t *streams,
                                                                 int stream_id ) {
  if ( nr_DD_blocks_to_compute == 0 ) { return; }

  cuda_blocks_vector_copy_noncontig_PRECISION_dyn_dev<<<nr_DD_blocks_to_compute, 32, 0, streams[stream_id]>>>(
      out, in, DD_blocks_to_compute, ( s->cu_s ).block, l->num_lattice_site_var, s->s_on_gpu );
}


#endif // CUDA_DYNAMIC_PARALLELISM

/**
 * Approximate solve of the odd-even reduced system of the given domain-decomposition blocks (Schwarz
 * smoother on the GPU): D_oo^-1 on the odd sites, reduction to the even sites, minimal-residual iterations
 * on the Schur complement (local_minres_PRECISION_CUDA), back-substitution to the odd sites, then update of
 * phi, r and latest_iter (cuda_block_solve_update_*). With solve_at_cpu the CPU code
 * block_solve_oddeven_PRECISION is used instead.
 *
 * @param phi solution (GPU), updated
 * @param r residual (GPU), updated
 * @param latest_iter latest correction (GPU), output
 * @param start first entry (CPU solver only)
 * @param nr_DD_blocks_to_compute number of blocks to compute
 * @param s Schwarz structure
 * @param l level
 * @param threading thread information
 * @param stream_id index of the CUDA stream
 * @param streams CUDA streams
 * @param solve_at_cpu 1: use the CPU block solver
 * @param color color of the blocks
 * @param DD_blocks_to_compute_gpu indices of the blocks to compute (GPU)
 * @param DD_blocks_to_compute_cpu indices of the blocks to compute (host)
 */
extern "C" void cuda_block_solve_oddeven_PRECISION( cuda_vector_PRECISION phi, cuda_vector_PRECISION r,
                                                    cuda_vector_PRECISION latest_iter, int start,
                                                    int nr_DD_blocks_to_compute, schwarz_PRECISION_struct *s,
                                                    level_struct *l, struct Thread *threading, int stream_id,
                                                    cudaStream_t *streams, int solve_at_cpu, int color,
                                                    int *DD_blocks_to_compute_gpu, int *DD_blocks_to_compute_cpu ) {
  if ( nr_DD_blocks_to_compute == 0 ) { return; }

  if ( solve_at_cpu ) {
    block_solve_oddeven_PRECISION( (vector_PRECISION)phi, (vector_PRECISION)r, (vector_PRECISION)latest_iter, start, s,
                                   l, threading );
  } else {

    // -*-*-*-*-* SOME INITIAL COMMENTS AND INITS

    int threads_per_cublock, nr_threads, size_D_oeclov, nr_threads_per_DD_block, dir, threads_per_cublock_diagops;
    size_t tot_shared_mem;

    // The 'nr_threads' var needed is computed like this: max between num_block_even_sites and num_block_odd_sites,
    // and then for each lattice site (of those even-odd), we need 12/2 really independent components, due to gamma5
    // symmetry. I.e. each thread is in charge of one site component !

    // this is the size of the local matrix, i.e. per lattice site
    size_D_oeclov = ( g.csw != 0.0 ) ? 42 : 12;

    // ingredients composing shared memory:
    //                                     1. for memory associated to spinors, we first multiply threads_per_cublock by 2,
    // 					      this is to account for gamma5 symmetry (because we're thinking this way: 6 CUDA
    //					      threads correspond to a single lattice site), then, the factor of 4 comes from
    //					      the sub-spinors we need to use within the kernel: phi_?, r_?, tmp_2_?, tmp_3_?,
    //					      and finally the factor of 2 comes from the odd-even preconditioning taken here
    //                                     2. size_D_oeclov gives us the size of the local matrix per site, hence we need to
    //					      multiply by threads_per_cublock/6 (which gives us the nr of sites per CUDA block),
    //					      and then the factor of 2 comes from odd-even
    //
    // it's fundamental to think about the implementation here in the following way:
    //
    //                                     each CUDA block computes a certain nr of lattice sites, say X, but we're using
    //					   odd-even preconditioning, therefore that same CUDA block is in charge not only
    //					   of computing those X (say, even) sites, but also of computing the associated X
    //					   (then, odd) sites through odd-even preconditioning

    cu_cmplx_PRECISION **tmp, *tmp2, *tmp3;
    tmp = ( s->s_on_gpu_cpubuff ).oe_buf;
    tmp2 = tmp[2];
    tmp3 = tmp[3];

    // -*-*-*-*-* COPYING tmp3 <- r (tunable! -- type2)

    // nr sites per DD block
    nr_threads =
        ( s->num_block_odd_sites > s->num_block_even_sites ) ? s->num_block_odd_sites : s->num_block_even_sites;
    nr_threads = nr_threads * 12; // threads per site
    nr_threads = nr_threads * nr_DD_blocks_to_compute; // nr of DD blocks to compute
    nr_threads_per_DD_block = nr_threads / nr_DD_blocks_to_compute;

    // it's important to accomodate for the factor of 3 in 4*3=12
    threads_per_cublock = 3 * g.CUDA_threads_per_CUDA_block_type2[0];

    // IMPORTANT: out of the three following options for copying odd-even, we choose the
    //            most efficient one, which in turn is not necessary obvious
    //cuda_blocks_vector_copy_noncontig_PRECISION_naive(tmp3, r, nr_DD_blocks_to_compute, s, l,
    // DD_blocks_to_compute_cpu, streams);
    //cuda_blocks_vector_copy_noncontig_PRECISION_dyn(tmp3, r, nr_DD_blocks_to_compute, s, l,
    // DD_blocks_to_compute_gpu, streams, 0);

    cuda_block_oe_vector_PRECISION_copy_12threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock, 0,
                                                        streams[stream_id]>>>(
        tmp3, r, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
        l->num_lattice_site_var, ( s->cu_s ).block, _FULL_SYSTEM );

    // -*-*-*-*-* INVERSION OF ODD BLOCK DIAGONAL (tunable! -- type1)

    // diag_oo inv
    // nr sites per DD block
    nr_threads =
        ( s->num_block_odd_sites > s->num_block_even_sites ) ? s->num_block_odd_sites : s->num_block_even_sites;
    nr_threads = nr_threads * ( g.CUDA_threads_per_lattice_site_type1[0] ); // threads per site
    nr_threads = nr_threads * nr_DD_blocks_to_compute; // nr of DD blocks to compute
    nr_threads_per_DD_block = nr_threads / nr_DD_blocks_to_compute;
    threads_per_cublock_diagops = g.CUDA_threads_per_CUDA_block_type1[0];
    if ( g.csw != 0 ) {
      tot_shared_mem = 2 * ( ( 12 / g.CUDA_threads_per_lattice_site_type1[0] ) * threads_per_cublock_diagops ) *
              sizeof( cu_cmplx_PRECISION ) +
          1 * size_D_oeclov * ( threads_per_cublock_diagops / g.CUDA_threads_per_lattice_site_type1[0] ) *
              sizeof( cu_config_PRECISION );
    } else {
      tot_shared_mem = 0;
    }
    if ( g.CUDA_threads_per_lattice_site_type1[0] == 2 ) {
      cuda_block_diag_oo_inv_PRECISION_2threads_opt<<<
          nr_threads / threads_per_cublock_diagops, threads_per_cublock_diagops, tot_shared_mem, streams[stream_id]>>>(
          tmp2, tmp3, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
          l->num_lattice_site_var, ( s->cu_s ).block );
    } else if ( g.CUDA_threads_per_lattice_site_type1[0] == 6 ) {
      cuda_block_diag_oo_inv_PRECISION_6threads_opt<<<
          nr_threads / threads_per_cublock_diagops, threads_per_cublock_diagops, tot_shared_mem, streams[stream_id]>>>(
          tmp2, tmp3, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
          l->num_lattice_site_var, ( s->cu_s ).block );
    } else {
      // change the following exit and error output
      if ( g.my_rank == 0 ) printf( "ERROR : CUDA threads per lattice site can be only 2 or 6 \n" );
      exit( 1 );
    }

    // -*-*-*-*-* HOPPING TERM NEGATIVE (tunable! -- type1)

    // hopping term, even sites

    threads_per_cublock = g.CUDA_threads_per_CUDA_block_type1[0];

    tot_shared_mem =
        1 * ( ( 12 / g.CUDA_threads_per_lattice_site_type1[0] ) * threads_per_cublock ) * sizeof( cu_cmplx_PRECISION ) +
        1 * 9 * ( threads_per_cublock / g.CUDA_threads_per_lattice_site_type1[0] ) * sizeof( cu_cmplx_PRECISION );
    //16*sizeof(cu_cmplx_PRECISION) + 16*sizeof(int);

    for ( dir = 0; dir < 4; dir++ ) {

      nr_threads = s->dir_length_even[dir];
      nr_threads = nr_threads * g.CUDA_threads_per_lattice_site_type1[0];
      nr_threads = nr_threads * nr_DD_blocks_to_compute;
      nr_threads_per_DD_block = nr_threads / nr_DD_blocks_to_compute;

      if ( g.CUDA_threads_per_lattice_site_type1[0] == 6 ) {
        cuda_block_n_hopping_term_PRECISION_plus_6threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                                tot_shared_mem, streams[stream_id]>>>(
            tmp3, tmp2, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
            l->num_lattice_site_var, ( s->cu_s ).block, dir, _EVEN_SITES );
      } else if ( g.CUDA_threads_per_lattice_site_type1[0] == 2 ) {
        cuda_block_n_hopping_term_PRECISION_plus_2threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                                tot_shared_mem, streams[stream_id]>>>(
            tmp3, tmp2, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
            l->num_lattice_site_var, ( s->cu_s ).block, dir, _EVEN_SITES );
      } else {
        // change the following exit and error output
        if ( g.my_rank == 0 ) printf( "ERROR : CUDA threads per lattice site can be only 2 or 6 \n" );
        exit( 1 );
      }

      if ( g.CUDA_threads_per_lattice_site_type1[0] == 6 ) {
        cuda_block_n_hopping_term_PRECISION_minus_6threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                                 tot_shared_mem, streams[stream_id]>>>(
            tmp3, tmp2, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
            l->num_lattice_site_var, ( s->cu_s ).block, dir, _EVEN_SITES );
      } else if ( g.CUDA_threads_per_lattice_site_type1[0] == 2 ) {
        cuda_block_n_hopping_term_PRECISION_minus_2threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                                 tot_shared_mem, streams[stream_id]>>>(
            tmp3, tmp2, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
            l->num_lattice_site_var, ( s->cu_s ).block, dir, _EVEN_SITES );
      } else {
        // change the following exit and error output
        if ( g.my_rank == 0 ) printf( "ERROR : CUDA threads per lattice site can be only 2 or 6 \n" );
        exit( 1 );
      }
    }

    // -*-*-*-*-* MINIMAL RESIDUAL ON EVEN SITES

    local_minres_PRECISION_CUDA( NULL, tmp3, tmp2, s, l, nr_DD_blocks_to_compute, DD_blocks_to_compute_gpu, streams,
                                 stream_id, _EVEN_SITES );

    // -*-*-*-*-* HOPPING TERM NEGATIVE (tunable! -- type1)

    // hopping term, odd sites

    threads_per_cublock = g.CUDA_threads_per_CUDA_block_type1[0];

    tot_shared_mem =
        1 * ( ( 12 / g.CUDA_threads_per_lattice_site_type1[0] ) * threads_per_cublock ) * sizeof( cu_cmplx_PRECISION ) +
        1 * 9 * ( threads_per_cublock / g.CUDA_threads_per_lattice_site_type1[0] ) * sizeof( cu_cmplx_PRECISION );
    //16*sizeof(cu_cmplx_PRECISION) + 16*sizeof(int);

    for ( dir = 0; dir < 4; dir++ ) {

      nr_threads = s->dir_length_odd[dir];
      nr_threads = nr_threads * g.CUDA_threads_per_lattice_site_type1[0];
      nr_threads = nr_threads * nr_DD_blocks_to_compute;
      nr_threads_per_DD_block = nr_threads / nr_DD_blocks_to_compute;

      if ( g.CUDA_threads_per_lattice_site_type1[0] == 6 ) {
        cuda_block_n_hopping_term_PRECISION_plus_6threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                                tot_shared_mem, streams[stream_id]>>>(
            tmp3, tmp2, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
            l->num_lattice_site_var, ( s->cu_s ).block, dir, _ODD_SITES );
      } else if ( g.CUDA_threads_per_lattice_site_type1[0] == 2 ) {
        cuda_block_n_hopping_term_PRECISION_plus_2threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                                tot_shared_mem, streams[stream_id]>>>(
            tmp3, tmp2, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
            l->num_lattice_site_var, ( s->cu_s ).block, dir, _ODD_SITES );
      } else {
        // change the following exit and error output
        if ( g.my_rank == 0 ) printf( "ERROR : CUDA threads per lattice site can be only 2 or 6 \n" );
        exit( 1 );
      }

      if ( g.CUDA_threads_per_lattice_site_type1[0] == 6 ) {
        cuda_block_n_hopping_term_PRECISION_minus_6threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                                 tot_shared_mem, streams[stream_id]>>>(
            tmp3, tmp2, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
            l->num_lattice_site_var, ( s->cu_s ).block, dir, _ODD_SITES );
      } else if ( g.CUDA_threads_per_lattice_site_type1[0] == 2 ) {
        cuda_block_n_hopping_term_PRECISION_minus_2threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                                 tot_shared_mem, streams[stream_id]>>>(
            tmp3, tmp2, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
            l->num_lattice_site_var, ( s->cu_s ).block, dir, _ODD_SITES );
      } else {
        // change the following exit and error output
        if ( g.my_rank == 0 ) printf( "ERROR : CUDA threads per lattice site can be only 2 or 6 \n" );
        exit( 1 );
      }
    }

    // -*-*-*-*-* INVERSION OF ODD BLOCK DIAGONAL (tunable! -- type1)

    // diag_oo inv
    // nr sites per DD block
    nr_threads =
        ( s->num_block_odd_sites > s->num_block_even_sites ) ? s->num_block_odd_sites : s->num_block_even_sites;
    nr_threads = nr_threads * ( g.CUDA_threads_per_lattice_site_type1[0] ); // threads per site
    nr_threads = nr_threads * nr_DD_blocks_to_compute; // nr of DD blocks to compute
    nr_threads_per_DD_block = nr_threads / nr_DD_blocks_to_compute;
    threads_per_cublock_diagops = g.CUDA_threads_per_CUDA_block_type1[0];
    if ( g.csw != 0.0 ) {
      tot_shared_mem = 2 * ( ( 12 / g.CUDA_threads_per_lattice_site_type1[0] ) * threads_per_cublock_diagops ) *
              sizeof( cu_cmplx_PRECISION ) +
          1 * size_D_oeclov * ( threads_per_cublock_diagops / g.CUDA_threads_per_lattice_site_type1[0] ) *
              sizeof( cu_config_PRECISION );
    } else {
      tot_shared_mem = 0;
    }

    if ( g.CUDA_threads_per_lattice_site_type1[0] == 2 ) {
      cuda_block_diag_oo_inv_PRECISION_2threads_opt<<<
          nr_threads / threads_per_cublock_diagops, threads_per_cublock_diagops, tot_shared_mem, streams[stream_id]>>>(
          tmp2, tmp3, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
          l->num_lattice_site_var, ( s->cu_s ).block );
    } else if ( g.CUDA_threads_per_lattice_site_type1[0] == 6 ) {
      cuda_block_diag_oo_inv_PRECISION_6threads_opt<<<
          nr_threads / threads_per_cublock_diagops, threads_per_cublock_diagops, tot_shared_mem, streams[stream_id]>>>(
          tmp2, tmp3, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
          l->num_lattice_site_var, ( s->cu_s ).block );
    } else {
      // change the following exit and error output
      if ( g.my_rank == 0 ) printf( "ERROR : CUDA threads per lattice site can be only 2 or 6 \n" );
      exit( 1 );
    }

    // -*-*-*-*-* FINAL UPDATE WITHIN BLOCK_SOLVE (tunable! -- type2)

    // update phi and latest_iter, and r
    // nr sites per DD block

    nr_threads =
        ( s->num_block_odd_sites > s->num_block_even_sites ) ? s->num_block_odd_sites : s->num_block_even_sites;
    nr_threads = nr_threads * 12; // threads per site
    nr_threads = nr_threads * nr_DD_blocks_to_compute; // nr of DD blocks to compute
    nr_threads_per_DD_block = nr_threads / nr_DD_blocks_to_compute;

    threads_per_cublock = 3 * g.CUDA_threads_per_CUDA_block_type2[0];

    cuda_block_solve_update_12threads_opt<<<nr_threads / threads_per_cublock, threads_per_cublock, 0,
                                            streams[stream_id]>>>( phi, r, latest_iter, s->s_on_gpu, g.my_rank, g.csw,
                                                                   0, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
                                                                   l->num_lattice_site_var, ( s->cu_s ).block );
  }
}

// TODO: move the following boundary-related (host) functions to cuda_schwarz_generic.c ?

/**
 * r -= coupling of the boundary sites of the given blocks to the neighboring blocks, in the four directions
 * (both orientations).
 *
 * @param eta output (GPU), updated
 * @param phi input (GPU)
 * @param nr_DD_blocks_to_compute number of blocks to compute
 * @param s Schwarz structure
 * @param l level
 * @param threading thread information
 * @param stream_id index of the CUDA stream
 * @param streams CUDA streams
 * @param color color of the blocks
 * @param DD_blocks_to_compute_gpu indices of the blocks to compute (GPU)
 * @param DD_blocks_to_compute_cpu indices of the blocks to compute (host)
 */
extern "C" void cuda_block_PRECISION_boundary_op( cuda_vector_PRECISION eta, cuda_vector_PRECISION phi,
                                                  int nr_DD_blocks_to_compute, schwarz_PRECISION_struct *s,
                                                  level_struct *l, struct Thread *threading, int stream_id,
                                                  cudaStream_t *streams, int color, int *DD_blocks_to_compute_gpu,
                                                  int *DD_blocks_to_compute_cpu ) {
  if ( nr_DD_blocks_to_compute == 0 ) { return; }

  int dir, nr_threads, nr_threads_per_DD_block, threads_per_cublock, tot_shared_mem;

  threads_per_cublock = 96;
  tot_shared_mem = 1 * ( 2 * threads_per_cublock ) * sizeof( cu_cmplx_PRECISION ) + 16 * sizeof( cu_cmplx_PRECISION ) +
      16 * sizeof( int );

  for ( dir = 0; dir < 4; dir++ ) {
    // both directions (+ and -) are independent of each other... <<NOT AS IN THE HOPPING TERM>>
    //nr_threads = s->num_boundary_sites[dir*2] + s->num_boundary_sites[dir*2+1];
    nr_threads = s->num_boundary_sites[dir * 2];
    nr_threads = nr_threads * ( 12 / 2 );
    nr_threads = nr_threads * nr_DD_blocks_to_compute;
    nr_threads_per_DD_block = nr_threads / nr_DD_blocks_to_compute;
    cuda_block_PRECISION_boundary_op_plus_naive<<<nr_threads / threads_per_cublock, threads_per_cublock, tot_shared_mem,
                                                  streams[stream_id]>>>(
        eta, phi, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
        l->num_lattice_site_var, ( s->cu_s ).block, dir );

    cuda_block_PRECISION_boundary_op_minus_naive<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                   tot_shared_mem, streams[stream_id]>>>(
        eta, phi, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
        l->num_lattice_site_var, ( s->cu_s ).block, dir );
  }
}

/**
 * r += coupling of the boundary sites of the given blocks to the neighboring blocks, in the four directions
 * (both orientations).
 *
 * @param eta output (GPU), updated
 * @param phi input (GPU)
 * @param nr_DD_blocks_to_compute number of blocks to compute
 * @param s Schwarz structure
 * @param l level
 * @param threading thread information
 * @param stream_id index of the CUDA stream
 * @param streams CUDA streams
 * @param color color of the blocks
 * @param DD_blocks_to_compute_gpu indices of the blocks to compute (GPU)
 * @param DD_blocks_to_compute_cpu indices of the blocks to compute (host)
 */
extern "C" void cuda_n_block_PRECISION_boundary_op( cuda_vector_PRECISION eta, cuda_vector_PRECISION phi,
                                                    int nr_DD_blocks_to_compute, schwarz_PRECISION_struct *s,
                                                    level_struct *l, struct Thread *threading, int stream_id,
                                                    cudaStream_t *streams, int color, int *DD_blocks_to_compute_gpu,
                                                    int *DD_blocks_to_compute_cpu ) {
  if ( nr_DD_blocks_to_compute == 0 ) { return; }

  int dir, nr_threads, nr_threads_per_DD_block, threads_per_cublock, tot_shared_mem;

  threads_per_cublock = 96;
  tot_shared_mem = 1 * ( 2 * threads_per_cublock ) * sizeof( cu_cmplx_PRECISION ) + 16 * sizeof( cu_cmplx_PRECISION ) +
      16 * sizeof( int );

  for ( dir = 0; dir < 4; dir++ ) {

    // both directions (+ and -) are independent of each other... <<NOT AS IN THE HOPPING TERM>>
    //nr_threads = s->num_boundary_sites[dir*2] + s->num_boundary_sites[dir*2+1];
    nr_threads = s->num_boundary_sites[dir * 2];
    nr_threads = nr_threads * ( 12 / 2 );
    nr_threads = nr_threads * nr_DD_blocks_to_compute;
    nr_threads_per_DD_block = nr_threads / nr_DD_blocks_to_compute;

    cuda_n_block_PRECISION_boundary_op_plus_naive<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                    tot_shared_mem, streams[stream_id]>>>(
        eta, phi, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
        l->num_lattice_site_var, ( s->cu_s ).block, dir );
    cuda_n_block_PRECISION_boundary_op_minus_naive<<<nr_threads / threads_per_cublock, threads_per_cublock,
                                                     tot_shared_mem, streams[stream_id]>>>(
        eta, phi, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block, DD_blocks_to_compute_gpu,
        l->num_lattice_site_var, ( s->cu_s ).block, dir );
  }
}

/**
 * Schur complement of the finest-level odd-even operator on GPU vectors in the componentwise layout: out_e =
 * (D_ee - D_eo D_oo^-1 D_oe) in_e (half-precision operator data when cuda_half_ops_PRECISION allows it).
 *
 * @param out output (GPU, componentwise)
 * @param in input (GPU, componentwise)
 * @param op operator
 * @param l level
 */
void cuda_apply_schur_complement_PRECISION( cuda_vector_PRECISION out, cuda_vector_PRECISION in,
                                            operator_PRECISION_struct *op, level_struct *l ) {

  // labels for certain vectors, and assignments for in/out in a CUDA sense
  cuda_vector_PRECISION tmp0 = op->buffer_gpu[0], tmp1 = op->buffer_gpu[1];

  cudaStream_t stream = CU_STREAM_PER_THREAD;
  cudaStream_t *const streams = &stream;

  // sizes of local vectors, totals as no threading within here
  int start_even = 0;
  int end_even = op->num_even_sites * l->num_lattice_site_var;
  int start_odd = op->num_even_sites * l->num_lattice_site_var;
  // size of the clover term per lattice site
  unsigned int css = clover_site_size( l->num_lattice_site_var, l->depth );

  // set the whole tmp0 to zero
  // set GPU buffer to zero, to be used later in the intermediate steps of this Schur
  // complement
  cuda_vector_PRECISION_define( tmp0, make_cu_cmplx_PRECISION( 0, 0 ), 0, l->inner_vector_size, l, _CUDA_SYNC, 0,
                                streams );

  // out_e = Dee * in_e
  PROF_PRECISION_START_UNTHREADED( _SC );
  cuda_op_diag_ee_PRECISION( out, in, op, 0, op->num_even_sites, l );
  PROF_PRECISION_STOP_UNTHREADED( _SC, 1 );

  // tmp0_o = tmp0_o + Doe * in_e .. but note now tmp0_o is zero right before this call
  PROF_PRECISION_START_UNTHREADED( _NC );
  cuda_hopping_term_PRECISION( tmp0, in, op, _ODD_SITES, l );
  PROF_PRECISION_STOP_UNTHREADED( _NC, 0 );

  // tmp1_o = Dooinv * tmp0_o
  PROF_PRECISION_START_UNTHREADED( _SC );
  cuda_op_diag_oo_inv_PRECISION( tmp1 + start_odd, tmp0 + start_odd, op, op->num_even_sites, op->num_odd_sites, l );
  PROF_PRECISION_STOP_UNTHREADED( _SC, 0 );

  // tmp0_e = tmp0_e + Deo * tmp1_o .. but note how tmp0_e is zero right before this call
  PROF_PRECISION_START_UNTHREADED( _NC );
  cuda_hopping_term_PRECISION( tmp0, tmp1, op, _EVEN_SITES, l );
  PROF_PRECISION_STOP_UNTHREADED( _NC, 1 );

  // out_e = out_e + tmp0_e
  cuda_vector_PRECISION_minus( out, out, tmp0, start_even, end_even, l, _CUDA_SYNC, 0, streams );
}

/**
 * Schur complement of the finest-level odd-even operator on host vectors: copy and reordering to the
 * componentwise layout on the GPU, cuda_apply_schur_complement_PRECISION, reordering and copy back.
 *
 * @param out output (host)
 * @param in input (host)
 * @param op operator
 * @param l level
 * @param threading thread information
 */
extern "C" void cuda_apply_schur_complement_PRECISION_vectorwrapper( vector_PRECISION out, vector_PRECISION in,
                                                                     operator_PRECISION_struct *op, level_struct *l,
                                                                     struct Thread *threading ) {

  START_MASTER( threading )

  // CUDA stream, only one as only the master thread is in charge of this
  cudaStream_t stream = CU_STREAM_PER_THREAD;
  cudaStream_t *const streams = &stream;

  // labels for certain vectors, and assignments for in/out in a CUDA sense; the host vectors in
  // the lexicographic layout are staged in the componentwise buffer that is free at that moment:
  // the input in out_componentwise_gpu before the operator, the output in in_componentwise_gpu after it
  cuda_vector_PRECISION in_gpu, in_componentwise_gpu, out_gpu, out_componentwise_gpu;
  in_componentwise_gpu = op->x_componentwise_gpu;
  out_componentwise_gpu = op->w_componentwise_gpu;
  in_gpu = out_componentwise_gpu;
  out_gpu = in_componentwise_gpu;

  // copy from CPU to GPU the input vector
  cuda_vector_PRECISION_copy( in_gpu, in, 0, l->num_inner_lattice_sites * l->num_lattice_site_var, l, _H2D, _CUDA_SYNC,
                              0, streams );

  // re-order the input vector in component-wise ordering
  uint gridSize = minGridSizeForN( op->num_even_sites, diracDefaultBlockSize );
  reorderArrayByComponent<<<gridSize, diracDefaultBlockSize>>>( in_componentwise_gpu, in_gpu, l->num_lattice_site_var,
                                                                op->num_even_sites );
  gridSize = minGridSizeForN( op->num_odd_sites, diracDefaultBlockSize );
  reorderArrayByComponent<<<gridSize, diracDefaultBlockSize>>>(
      in_componentwise_gpu + l->num_lattice_site_var * op->num_even_sites,
      in_gpu + l->num_lattice_site_var * op->num_even_sites, l->num_lattice_site_var, op->num_odd_sites );
  cuda_safe_call( cudaDeviceSynchronize() );

  cuda_apply_schur_complement_PRECISION( out_componentwise_gpu, in_componentwise_gpu, op, l );

  // re-order the output back to chuck-wise ordering
  gridSize = minGridSizeForN( op->num_even_sites, diracDefaultBlockSize );
  reorderArrayByChunks<<<gridSize, diracDefaultBlockSize>>>( out_gpu, out_componentwise_gpu, l->num_lattice_site_var,
                                                             op->num_even_sites );
  gridSize = minGridSizeForN( op->num_odd_sites, diracDefaultBlockSize );
  reorderArrayByChunks<<<gridSize, diracDefaultBlockSize>>>( out_gpu + l->num_lattice_site_var * op->num_even_sites,
                                                             out_componentwise_gpu +
                                                                 l->num_lattice_site_var * op->num_even_sites,
                                                             l->num_lattice_site_var, op->num_odd_sites );
  cuda_safe_call( cudaDeviceSynchronize() );

  cuda_vector_PRECISION_copy( out, out_gpu, 0, l->inner_vector_size, l, _D2H, _CUDA_SYNC, 0, streams );

  END_MASTER( threading )
  SYNC_CORES( threading )
}

/**
 * eta -= hopping term (D_eo or D_oe) of the finest-level odd-even operator on GPU vectors in the
 * componentwise layout: projections, exchange of the boundaries, gather
 * (cuda_hopping_project/gather_componentwise kernels, half-precision links when allowed).
 *
 * @param eta output (GPU, componentwise), updated
 * @param phi input (GPU, componentwise)
 * @param op operator
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param l level
 */
void cuda_hopping_term_PRECISION( cuda_vector_PRECISION eta, cuda_vector_PRECISION phi, operator_PRECISION_struct *op,
                                  const int amount, level_struct *l ) {

  RangeHandleType profilingRangeOperator = startProfilingRange( "hopping_term_PRECISION (CUDA)" );

  int start_even, end_even, start_odd, end_odd;

  start_even = 0;
  end_even = op->num_even_sites;
  start_odd = op->num_even_sites;
  end_odd = op->num_even_sites + op->num_odd_sites;

  if ( amount != _EVEN_SITES && amount != _ODD_SITES ) {
    error0( "This function accepts _EVEN_SITES or _ODD_SITES only for amount\n" );
  }

  // zeroing to suppress warnings
  int start = 0, end = 0, minus_dir_param = 0, plus_dir_param = 0;
  if ( amount == _EVEN_SITES ) {
    start = start_odd, end = end_odd;
    minus_dir_param = _ODD_SITES;
    plus_dir_param = _EVEN_SITES;
  } else if ( amount == _ODD_SITES ) {
    start = start_even, end = end_even;
    minus_dir_param = _EVEN_SITES;
    plus_dir_param = _ODD_SITES;
  }
  int num_oe_sites = end - start;
  constexpr size_t blockSize = diracCommonBlockSize;
  uint gridSize = minGridSizeForN( num_oe_sites, blockSize );
  // links and prn/prp buffers in half precision (solve phase, -DCUDA_HALF_OPERATORS)?
  const int half_ops = cuda_half_ops_PRECISION( op, l );
  const int ghost_offset = half_ops ? CUDA_HOPPING_HALF_CHUNK : op->cuda_c.offset;

  // fused hopping term: one projection kernel over the source parity, ghost exchange of the
  // prn/prp buffers, one gather kernel over the target parity
  cuda_hopping_args_PRECISION args;
  args.prn[0] = op->prnT_gpu;
  args.prn[1] = op->prnZ_gpu;
  args.prn[2] = op->prnY_gpu;
  args.prn[3] = op->prnX_gpu;
  args.prp[0] = op->prpT_gpu;
  args.prp[1] = op->prpZ_gpu;
  args.prp[2] = op->prpY_gpu;
  args.prp[3] = op->prpX_gpu;
  args.D[0] = op->Ds_componentwise_gpu[T] + 9 * start;
  args.D[1] = op->Ds_componentwise_gpu[Z] + 9 * start;
  args.D[2] = op->Ds_componentwise_gpu[Y] + 9 * start;
  args.D[3] = op->Ds_componentwise_gpu[X] + 9 * start;
  for ( int mu = 0; mu < 4; mu++ ) {
    args.Dh[mu] = half_ops ? ( (__half2 const *)op->Ds_half_gpu[mu] ) + 9 * start : NULL;
    args.Dh_scale[mu] = op->Ds_half_scale[mu];
  }
  if ( half_ops ) {
    cuda_hopping_project_componentwise_half_PRECISION<<<gridSize, blockSize>>>(
        args, phi + 12 * start, op->neighbor_table_gpu + 4 * start, start, num_oe_sites );
  } else {
    cuda_hopping_project_componentwise_PRECISION<<<gridSize, blockSize>>>(
        args, phi + 12 * start, op->neighbor_table_gpu + 4 * start, start, num_oe_sites );
  }
  cuda_safe_call( cudaDeviceSynchronize() );

  cuda_ghost_sendrecv_offset_PRECISION( op->prnT_gpu, T, -1, &( op->cuda_c ), minus_dir_param, l, ghost_offset );
  cuda_ghost_sendrecv_offset_PRECISION( op->prnZ_gpu, Z, -1, &( op->cuda_c ), minus_dir_param, l, ghost_offset );
  cuda_ghost_sendrecv_offset_PRECISION( op->prnY_gpu, Y, -1, &( op->cuda_c ), minus_dir_param, l, ghost_offset );
  cuda_ghost_sendrecv_offset_PRECISION( op->prnX_gpu, X, -1, &( op->cuda_c ), minus_dir_param, l, ghost_offset );
  cuda_ghost_sendrecv_offset_PRECISION( op->prpT_gpu, T, +1, &( op->cuda_c ), plus_dir_param, l, ghost_offset );
  cuda_ghost_sendrecv_offset_PRECISION( op->prpZ_gpu, Z, +1, &( op->cuda_c ), plus_dir_param, l, ghost_offset );
  cuda_ghost_sendrecv_offset_PRECISION( op->prpY_gpu, Y, +1, &( op->cuda_c ), plus_dir_param, l, ghost_offset );
  cuda_ghost_sendrecv_offset_PRECISION( op->prpX_gpu, X, +1, &( op->cuda_c ), plus_dir_param, l, ghost_offset );

  cuda_ghost_wait_offset_PRECISION( op->prnT_gpu, T, -1, &( op->cuda_c ), minus_dir_param, l, ghost_offset );
  cuda_ghost_wait_offset_PRECISION( op->prnZ_gpu, Z, -1, &( op->cuda_c ), minus_dir_param, l, ghost_offset );
  cuda_ghost_wait_offset_PRECISION( op->prnY_gpu, Y, -1, &( op->cuda_c ), minus_dir_param, l, ghost_offset );
  cuda_ghost_wait_offset_PRECISION( op->prnX_gpu, X, -1, &( op->cuda_c ), minus_dir_param, l, ghost_offset );
  cuda_ghost_wait_offset_PRECISION( op->prpT_gpu, T, +1, &( op->cuda_c ), plus_dir_param, l, ghost_offset );
  cuda_ghost_wait_offset_PRECISION( op->prpZ_gpu, Z, +1, &( op->cuda_c ), plus_dir_param, l, ghost_offset );
  cuda_ghost_wait_offset_PRECISION( op->prpY_gpu, Y, +1, &( op->cuda_c ), plus_dir_param, l, ghost_offset );
  cuda_ghost_wait_offset_PRECISION( op->prpX_gpu, X, +1, &( op->cuda_c ), plus_dir_param, l, ghost_offset );
  cuda_safe_call( cudaDeviceSynchronize() );

  if ( amount == _EVEN_SITES ) {
    start = start_even, end = end_even;
  } else if ( amount == _ODD_SITES ) {
    start = start_odd, end = end_odd;
  }
  num_oe_sites = end - start;
  gridSize = minGridSizeForN( num_oe_sites, blockSize );
  args.D[0] = op->Ds_componentwise_gpu[T] + 9 * start;
  args.D[1] = op->Ds_componentwise_gpu[Z] + 9 * start;
  args.D[2] = op->Ds_componentwise_gpu[Y] + 9 * start;
  args.D[3] = op->Ds_componentwise_gpu[X] + 9 * start;
  for ( int mu = 0; mu < 4; mu++ ) {
    args.Dh[mu] = half_ops ? ( (__half2 const *)op->Ds_half_gpu[mu] ) + 9 * start : NULL;
    args.Dh_scale[mu] = op->Ds_half_scale[mu];
  }
  if ( half_ops ) {
    cuda_hopping_gather_componentwise_half_PRECISION<<<gridSize, blockSize>>>(
        eta + 12 * start, args, op->neighbor_table_gpu + 4 * start, start, num_oe_sites );
  } else {
    cuda_hopping_gather_componentwise_PRECISION<<<gridSize, blockSize>>>(
        eta + 12 * start, args, op->neighbor_table_gpu + 4 * start, start, num_oe_sites );
  }
  cuda_safe_call( cudaDeviceSynchronize() );

  endProfilingRange( profilingRangeOperator );
}

/**
 * Initializes the GPU pointers of the odd-even operator of the finest level (l->oe_op_PRECISION).
 *
 * @param in host operator (not used)
 * @param l level
 */
extern "C" void cuda_oddeven_setup_PRECISION_init( operator_double_struct *in, level_struct *l ) {
  operator_PRECISION_struct *op = &( l->oe_op_PRECISION );

  op->prpT_gpu = NULL;
  op->prpX_gpu = NULL;
  op->prpY_gpu = NULL;
  op->prpZ_gpu = NULL;
  op->prnT_gpu = NULL;
  op->prnX_gpu = NULL;
  op->prnY_gpu = NULL;
  op->prnZ_gpu = NULL;

  op->x_componentwise_gpu = NULL;
  op->w_componentwise_gpu = NULL;

  op->clover_componentwise_gpu = NULL;
  if ( g.method == 4 ) { op->clover_componentwise_gpu_oo_copy = NULL; }
}

/**
 * Allocates the GPU data of the odd-even operator of the finest level: links and clover term (componentwise
 * layout; for method 4 also a copy of D_oo before its inversion), neighbor table, projection buffers, work
 * vectors and communication buffers.
 *
 * @param in host operator (not used)
 * @param l level
 */
extern "C" void cuda_oddeven_setup_PRECISION_alloc( operator_double_struct *in, level_struct *l ) {

  /*********************************************************************************
* Reorder data layouts and index tables to allow for odd even preconditioning.
*********************************************************************************/
  int mu, le[4], N[4];
  operator_PRECISION_struct *op = &( l->oe_op_PRECISION );

  for ( mu = 0; mu < 4; mu++ ) {
    le[mu] = l->local_lattice[mu];
    N[mu] = le[mu] + 1;
  }

  CUDA_MALLOC( op->neighbor_table_gpu, int, 5 * N[T] * N[Z] * N[Y] * N[X] );

  size_t pbs = projection_buffer_size( l->num_lattice_site_var, l->num_lattice_sites );
  CUDA_MALLOC( op->prpT_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_MALLOC( op->prpZ_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_MALLOC( op->prpY_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_MALLOC( op->prpX_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_MALLOC( op->prnT_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_MALLOC( op->prnZ_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_MALLOC( op->prnY_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_MALLOC( op->prnX_gpu, cu_cmplx_PRECISION, pbs );

  CUDA_MALLOC( op->w_componentwise_gpu, cu_cmplx_PRECISION, l->inner_vector_size );
  CUDA_MALLOC( op->x_componentwise_gpu, cu_cmplx_PRECISION, l->inner_vector_size );

  CUDA_MALLOC( op->buffer_gpu[0], cu_cmplx_PRECISION, l->inner_vector_size );
  CUDA_MALLOC( op->buffer_gpu[1], cu_cmplx_PRECISION, l->inner_vector_size );

  unsigned int css = clover_site_size( l->num_lattice_site_var, l->depth );
  CUDA_MALLOC( op->clover_componentwise_gpu, cu_cmplx_PRECISION, css * l->num_inner_lattice_sites );

  for ( mu = 0; mu < 4; mu++ ) {
    CUDA_MALLOC( op->Ds_componentwise_gpu[mu], cu_cmplx_PRECISION, 9 * l->num_inner_lattice_sites );
  }
  CUDA_MALLOC( op->D_gpu, cu_cmplx_PRECISION, 4 * 9 * l->num_inner_lattice_sites );
}

/**
 * Fills the GPU data of the odd-even operator of the finest level from the host operator: reordering of the
 * links, the clover term and D_oo^-1 into the componentwise odd-even layout, neighbor and boundary tables.
 *
 * @param in host operator
 * @param l level
 */
extern "C" void cuda_oddeven_setup_PRECISION_setup( operator_double_struct *in, level_struct *l ) {
  int mu, length[2];
  operator_PRECISION_struct *op = &( l->oe_op_PRECISION );
  cudaStream_t stream = CU_STREAM_PER_THREAD;
  cudaStream_t *const streams = &stream;

  cuda_ghost_alloc_PRECISION( 0, &( op->cuda_c ), l );

  for ( mu = 0; mu < 8; mu++ ) { op->cuda_c.num_boundary_sites[mu] = op->c.num_boundary_sites[mu]; }
  for ( mu = 0; mu < 8; mu++ ) { op->cuda_c.num_odd_boundary_sites[mu] = op->c.num_odd_boundary_sites[mu]; }
  for ( mu = 0; mu < 8; mu++ ) { op->cuda_c.num_even_boundary_sites[mu] = op->c.num_even_boundary_sites[mu]; }

  for ( mu = 0; mu < 4; mu++ ) {
    length[0] = ( op->cuda_c.num_boundary_sites[2 * mu] );
    length[1] = ( op->cuda_c.num_boundary_sites[2 * mu + 1] );

    // can these alloc lines be moved to a better place?
    CUDA_MALLOC( op->cuda_c.boundary_table_gpu[2 * mu], int, length[0] );
    CUDA_MALLOC( op->cuda_c.boundary_table_gpu[2 * mu + 1], int, length[1] );

    cuda_safe_call( cudaMemcpy( op->cuda_c.boundary_table_gpu[2 * mu], op->c.boundary_table[2 * mu],
                                length[0] * sizeof( int ), cudaMemcpyHostToDevice ) );
    cuda_safe_call( cudaMemcpy( op->cuda_c.boundary_table_gpu[2 * mu + 1], op->c.boundary_table[2 * mu + 1],
                                length[0] * sizeof( int ), cudaMemcpyHostToDevice ) );
  }

  // re-arranging neighbor-coupling matrix data
  {
    cuda_vector_PRECISION_copy( op->D_gpu, op->D, 0, 36 * l->num_inner_lattice_sites, l, _H2D, _CUDA_SYNC, 0, streams );

    constexpr uint blockSizex = 128;
    uint gridSizex = minGridSizeForN( l->num_inner_lattice_sites, blockSizex );
    gridSizex = minGridSizeForN( 9 * l->num_inner_lattice_sites / 2, blockSizex );

    // even part
    for ( mu = 0; mu < 4; mu++ ) {
      reorderArrayWithGapsByComponent<<<gridSizex, blockSizex>>>( op->Ds_componentwise_gpu[mu], op->D_gpu + ( 9 * mu ),
                                                                  9, 3 * 9, op->num_even_sites );
    }

    // odd part
    for ( mu = 0; mu < 4; mu++ ) {
      reorderArrayWithGapsByComponent<<<gridSizex, blockSizex>>>(
          ( op->Ds_componentwise_gpu[mu] + 9 * op->num_even_sites ),
          ( op->D_gpu + 36 * op->num_even_sites ) + ( 9 * mu ), 9, 3 * 9, op->num_odd_sites );
    }
    cuda_safe_call( cudaDeviceSynchronize() );
  }

  unsigned int css = clover_site_size( l->num_lattice_site_var, l->depth );

  cuda_vector_PRECISION_copy( op->clover_gpu, op->clover, 0, l->num_inner_lattice_sites * css, l, _H2D, _CUDA_SYNC, 0,
                              streams );

  if ( g.method == 4 ) {
    cuda_vector_PRECISION_copy( op->clover_gpu_oo_copy, op->clover_oo_copy, 0, op->num_odd_sites * css, l, _H2D,
                                _CUDA_SYNC, 0, streams );
  }

  uint gridSize = minGridSizeForN( op->num_even_sites, 128 );
  reorderArrayByComponent<<<gridSize, 128>>>( op->clover_componentwise_gpu, op->clover_gpu, css, op->num_even_sites );

  gridSize = minGridSizeForN( op->num_odd_sites, 128 );
  reorderArrayByComponent<<<gridSize, 128>>>( op->clover_componentwise_gpu + css * op->num_even_sites,
                                              op->clover_gpu + css * op->num_even_sites, css, op->num_odd_sites );

  if ( g.method == 4 ) {
    // can this alloc be moved to a better place?
    if ( g.method == 4 ) {
      CUDA_MALLOC( op->clover_componentwise_gpu_oo_copy, cu_cmplx_PRECISION, css * op->num_odd_sites );
    }

    gridSize = minGridSizeForN( op->num_odd_sites, 128 );
    reorderArrayByComponent<<<gridSize, 128>>>( op->clover_componentwise_gpu_oo_copy, op->clover_gpu_oo_copy, css,
                                                op->num_odd_sites );
  }

  cuda_safe_call( cudaDeviceSynchronize() );
  cuda_half_ops_PRECISION_invalidate( op );
}

/**
 * Frees the GPU data of the odd-even operator of the finest level.
 *
 * @param l level
 */
extern "C" void cuda_oddeven_setup_PRECISION_free( level_struct *l ) {

  int mu, le[4], N[4], length[2];
  operator_PRECISION_struct *op = &( l->oe_op_PRECISION );

  for ( mu = 0; mu < 4; mu++ ) {
    le[mu] = l->local_lattice[mu];
    N[mu] = le[mu] + 1;
  }

  CUDA_FREE( op->neighbor_table_gpu, int, 5 * N[T] * N[Z] * N[Y] * N[X] );

  size_t pbs = projection_buffer_size( l->num_lattice_site_var, l->num_lattice_sites );
  CUDA_FREE( op->prpT_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_FREE( op->prpZ_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_FREE( op->prpY_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_FREE( op->prpX_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_FREE( op->prnT_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_FREE( op->prnZ_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_FREE( op->prnY_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_FREE( op->prnX_gpu, cu_cmplx_PRECISION, pbs );

  for ( mu = 0; mu < 4; mu++ ) {
    CUDA_FREE( op->Ds_componentwise_gpu[mu], cu_cmplx_PRECISION, 9 * l->num_inner_lattice_sites );
  }
  CUDA_FREE( op->D_gpu, cu_cmplx_PRECISION, 4 * 9 * l->num_inner_lattice_sites );

  cuda_ghost_free_PRECISION( &( op->cuda_c ), l );

  //offset = c->offset;
  for ( mu = 0; mu < 4; mu++ ) {
    length[0] = ( op->cuda_c.num_boundary_sites[2 * mu] );
    length[1] = ( op->cuda_c.num_boundary_sites[2 * mu + 1] );

    CUDA_FREE( op->cuda_c.boundary_table_gpu[2 * mu], int, length[0] );
    CUDA_FREE( op->cuda_c.boundary_table_gpu[2 * mu + 1], int, length[1] );
  }

  CUDA_FREE( op->w_componentwise_gpu, cu_cmplx_PRECISION, l->inner_vector_size );
  CUDA_FREE( op->x_componentwise_gpu, cu_cmplx_PRECISION, l->inner_vector_size );

  CUDA_FREE( op->buffer_gpu[0], cu_cmplx_PRECISION, l->inner_vector_size );
  CUDA_FREE( op->buffer_gpu[1], cu_cmplx_PRECISION, l->inner_vector_size );

  unsigned int css = clover_site_size( l->num_lattice_site_var, l->depth );
  CUDA_FREE( op->clover_componentwise_gpu, cu_cmplx_PRECISION, css * l->num_inner_lattice_sites );
  if ( g.method == 4 ) {
    CUDA_FREE( op->clover_componentwise_gpu_oo_copy, cu_cmplx_PRECISION, css * op->num_odd_sites );
  }
}

/**
 * Odd-even smoother of the finest level on GPU vectors (componentwise, odd-even ordering): x_o = D_oo^-1
 * b_o, b_e -= D_eo x_o, GMRES (or Richardson) on the Schur complement for x_e, x_o = D_oo^-1 (b_o - D_oe
 * x_e). The half-precision operator and Arnoldi basis are allowed inside (g.cuda_half_smoother).
 *
 * @param p solver structure
 * @param op operator
 * @param l level
 * @param threading thread information
 */
void cuda_solve_oddeven_PRECISION( gmres_PRECISION_struct *p, operator_PRECISION_struct *op, level_struct *l,
                                   struct Thread *threading ) {

  // labels for certain vectors, and assignments for in/out in a CUDA sense
  cuda_vector_PRECISION tmp = op->buffer_gpu[0];

  cudaStream_t stream = CU_STREAM_PER_THREAD;
  cudaStream_t *const streams = &stream;

  // labels for certain vectors, and assignments for in/out in a CUDA sense
  // these are componentwise by default
  cuda_vector_PRECISION b, x;
  b = p->b_componentwise_gpu;
  x = p->x_componentwise_gpu;

  // sizes of local vectors, totals as no threading within here
  int start_odd, end_odd;
  start_odd = op->num_even_sites * l->num_lattice_site_var;
  end_odd = l->inner_vector_size;
  // size of the clover term per lattice site
  unsigned int css = clover_site_size( l->num_lattice_site_var, l->depth );

  // half-precision operators allowed from here to the end (-DCUDA_HALF_OPERATORS, solve phase only);
  // the residual computed by the callers before this function stays in single precision
  g.cuda_half_smoother = 1;

  // odd to even
  PROF_PRECISION_START_UNTHREADED( _SC );
  cuda_op_diag_oo_inv_PRECISION( tmp + start_odd, b + start_odd, op, op->num_even_sites, op->num_odd_sites, l );
  PROF_PRECISION_STOP_UNTHREADED( _SC, 0 );

  cuda_vector_PRECISION_scale( tmp, tmp, make_cu_cmplx_PRECISION( -1.0, 0.0 ), start_odd, end_odd - start_odd, l,
                               _CUDA_SYNC, 0, streams );

  PROF_PRECISION_START_UNTHREADED( _NC );
  cuda_hopping_term_PRECISION( b, tmp, op, _EVEN_SITES, l );
  PROF_PRECISION_STOP_UNTHREADED( _NC, 0 );

  if ( g.method == 4 ) {
#if defined( GCR_SMOOTHER ) || defined( RICHARDSON_SMOOTHER )
    // restricting GCR and Richardson to be used as smoothers at the finest level only
#ifdef GCR_SMOOTHER
    if ( p->use_gcr == 1 && l->depth == 0 ) {
      error0( "GCR smoother on GPUs has not been constructed\n" );
      //fgcr_PRECISION( p, l, threading );
#else
    if ( p->use_richardson == 1 ) {
      cuda_richardson_PRECISION( p, l, threading );
#endif
    } else {
      //error0("GMRES smoother on GPUs has not been constructed\n");
      //fgmres_PRECISION( p, l, threading );
      cuda_fgmres_PRECISION( p, l, threading );
    }
#else
    //error0("GMRES smoother on GPUs has not been constructed\n");
    //fgmres_PRECISION( p, l, threading );
    cuda_fgmres_PRECISION( p, l, threading );
#endif
  } else if ( g.method == 5 ) {
    error0( "Smoother for method=5 on GPUs has not been constructed\n" );
    //bicgstab_PRECISION( p, l, threading );
  }

  cuda_op_diag_oo_inv_PRECISION( x + start_odd, b + start_odd, op, op->num_even_sites, op->num_odd_sites, l );

  // even to odd
  cuda_vector_PRECISION_define( tmp, make_cu_cmplx_PRECISION( 0, 0 ), start_odd, end_odd - start_odd, l, _CUDA_SYNC, 0,
                                streams );

  PROF_PRECISION_START_UNTHREADED( _NC );
  cuda_hopping_term_PRECISION( tmp, x, op, _ODD_SITES, l );
  PROF_PRECISION_STOP_UNTHREADED( _NC, 1 );

  PROF_PRECISION_START_UNTHREADED( _SC );
  cuda_op_diag_oo_inv_PRECISION( b + start_odd, tmp + start_odd, op, op->num_even_sites, op->num_odd_sites, l );
  PROF_PRECISION_STOP_UNTHREADED( _SC, 1 );

  cuda_vector_PRECISION_minus( x, x, b, start_odd, end_odd - start_odd, l, _CUDA_SYNC, 0, streams );

  g.cuda_half_smoother = 0;
}

// this is the full Dirac operator in odd-even ordering, based on the Schur complement components

void cuda_apply_oe_op_PRECISION( cuda_vector_PRECISION out, cuda_vector_PRECISION in, operator_PRECISION_struct *op,
                                 level_struct *l );

/**
 * block ordering (site by site, as the host vectors of the finest level) -> odd-even ordering,
 * component-wise within the even and within the odd sites (as reorderArrayByComponent)
 *
 * @param out output (GPU), odd-even componentwise
 * @param in input (GPU), block ordering
 * @param perm site permutation, block ordering -> odd-even ordering (GPU)
 * @param n_sites number of sites
 * @param n_even number of even sites
 * @param nsv number of variables per site
 */
__global__ void cuda_block_to_oddeven_componentwise_PRECISION( cu_cmplx_PRECISION *out, const cu_cmplx_PRECISION *in,
                                                               const int *perm, int n_sites, int n_even, int nsv ) {
  int m = blockIdx.x * blockDim.x + threadIdx.x;
  if ( m >= n_sites ) return;
  int k = perm[m];
  size_t stride = ( k < n_even ) ? (size_t)n_even : (size_t)( n_sites - n_even );
  cu_cmplx_PRECISION *dst = ( k < n_even ) ? out + k : out + (size_t)n_even * nsv + ( k - n_even );
  const cu_cmplx_PRECISION *src = in + (size_t)m * nsv;
  for ( int c = 0; c < nsv; c++ ) dst[c * stride] = src[c];
}

/**
 * phi (block ordering) += x (odd-even ordering, component-wise)
 *
 * @param phi vector (GPU), block ordering, updated
 * @param x vector (GPU), odd-even componentwise ordering
 * @param perm site permutation, block ordering -> odd-even ordering (GPU)
 * @param n_sites number of sites
 * @param n_even number of even sites
 * @param nsv number of variables per site
 */
__global__ void cuda_add_oddeven_componentwise_to_block_PRECISION( cu_cmplx_PRECISION *phi, const cu_cmplx_PRECISION *x,
                                                                   const int *perm, int n_sites, int n_even, int nsv ) {
  int m = blockIdx.x * blockDim.x + threadIdx.x;
  if ( m >= n_sites ) return;
  int k = perm[m];
  size_t stride = ( k < n_even ) ? (size_t)n_even : (size_t)( n_sites - n_even );
  const cu_cmplx_PRECISION *src = ( k < n_even ) ? x + k : x + (size_t)n_even * nsv + ( k - n_even );
  cu_cmplx_PRECISION *dst = phi + (size_t)m * nsv;
  for ( int c = 0; c < nsv; c++ ) {
    cu_cmplx_PRECISION a = dst[c], b = src[c * stride];
    dst[c] = make_cu_cmplx_PRECISION( a.x + b.x, a.y + b.y );
  }
}


/**
 * Depth-0 smoother with phi and eta already on the GPU: phi is the result of the last interpolation
 * (l->is_PRECISION.phi_gpu) and eta the input of the last restriction (l->is_PRECISION.eta_gpu), see
 * cuda_interpolation_generic.cu. Checks that the copies on the GPU belong to these host vectors; the tags
 * are consumed in any case, as the smoother changes phi. Called by all threads at the beginning of the
 * depth-0 odd-even smoother. Returns 1 if cuda_solve_oddeven_PRECISION_resident can be used, 0 otherwise.
 *
 * @param phi input (GPU), already shifted to the block
 * @param eta output (GPU), already shifted to the block
 * @param res _RES or _NO_RES (whether the residual eta - D phi is formed)
 * @param l level
 * @param threading thread information
 */
extern "C" int cuda_smoother_resident_PRECISION_check( vector_PRECISION phi, vector_PRECISION eta, int res,
                                                       level_struct *l, struct Thread *threading ) {

  interpolation_PRECISION_struct *is = &( l->is_PRECISION );
  int use =
      ( l->depth == 0 && res == _RES && is->op_gpu != NULL && is->phi_gpu_host == phi && is->eta_gpu_host == eta );

  // every thread has read the tags before the master resets them
  SYNC_CORES( threading )
  START_MASTER( threading )
  if ( !use && is->eta_host_stale == eta ) {
    // eta was given to the restriction only on the GPU (outer FGMRES on the GPU), and the smoother
    // runs on the host vectors: bring it to the host
    cuda_safe_call( cudaMemcpy( eta, is->eta_gpu, (size_t)l->inner_vector_size * sizeof( cu_cmplx_PRECISION ),
                                cudaMemcpyDeviceToHost ) );
  }
  if ( !use && is->phi_host_stale == phi ) {
    // same for the result of the interpolation (defer_phi_copy)
    cuda_safe_call( cudaMemcpy( phi, is->phi_gpu, (size_t)l->inner_vector_size * sizeof( cu_cmplx_PRECISION ),
                                cudaMemcpyDeviceToHost ) );
  }
  is->eta_host_stale = NULL;
  is->phi_host_stale = NULL;
  is->phi_gpu_host = NULL;
  is->eta_gpu_host = NULL;
  END_MASTER( threading )
  SYNC_CORES( threading )

  return use;
}


/**
 * Depth-0 smoother phi <- phi + M^-1 ( eta - D phi ), entirely on the GPU, with phi and eta already there
 * (see cuda_smoother_resident_PRECISION_check): as cuda_solve_oddeven_PRECISION_vectorwrapper with
 * initial_guess_zero = _RES, but the reordering to the odd-even ordering and back is done on the GPU instead
 * of block_to_oddeven_PRECISION and oddeven_to_block_PRECISION on the CPU, b and x are not copied to the
 * GPU, and phi is copied to the host once at the end.
 *
 * @param phi input (GPU), already shifted to the block
 * @param p solver structure
 * @param op operator
 * @param l level
 * @param threading thread information
 */
extern "C" void cuda_solve_oddeven_PRECISION_resident( vector_PRECISION phi, gmres_PRECISION_struct *p,
                                                       operator_PRECISION_struct *op, level_struct *l,
                                                       struct Thread *threading ) {

#ifdef RICHARDSON_SMOOTHER
  if ( p->richardson_update_omega == 1 ) {
    richardson_update_omega_PRECISION( p, l, threading );
    START_MASTER( threading )
    p->richardson_update_omega = 0;
    END_MASTER( threading )
  }
#endif

  START_MASTER( threading )

  interpolation_PRECISION_struct *is = &( l->is_PRECISION );
  cudaStream_t stream = CU_STREAM_PER_THREAD;
  cudaStream_t *const streams = &stream;
  const int n_sites = l->num_inner_lattice_sites, nsv = l->num_lattice_site_var, n_even = op->num_even_sites;
  const uint block = diracDefaultBlockSize;
  const uint grid = minGridSizeForN( n_sites, block );

  // block site -> odd-even site, the mapping of block_to_oddeven_PRECISION
  if ( is->oe_perm_gpu == NULL ) {
    const int *tt_oe = l->oe_op_PRECISION.translation_table, *tt_b = l->s_PRECISION.op.translation_table;
    int *perm = (int *)malloc( n_sites * sizeof( int ) );
    if ( perm == NULL ) {
      fprintf( stderr, "cuda_solve_oddeven_PRECISION_resident: host allocation failed\n" );
      MPI_Abort( MPI_COMM_WORLD, 1 );
    }
    for ( int i = 0; i < n_sites; i++ ) perm[tt_b[i]] = tt_oe[i];
    cuda_safe_call( cudaMalloc( (void **)&( is->oe_perm_gpu ), n_sites * sizeof( int ) ) );
    cuda_safe_call( cudaMemcpy( is->oe_perm_gpu, perm, n_sites * sizeof( int ), cudaMemcpyHostToDevice ) );
    free( perm );
  }

  // b = eta and x = phi, in the odd-even component-wise ordering
  cuda_block_to_oddeven_componentwise_PRECISION<<<grid, block>>>( p->b_componentwise_gpu, is->eta_gpu, is->oe_perm_gpu,
                                                                  n_sites, n_even, nsv );
  cuda_block_to_oddeven_componentwise_PRECISION<<<grid, block>>>( p->x_componentwise_gpu, is->phi_gpu, is->oe_perm_gpu,
                                                                  n_sites, n_even, nsv );
  cuda_check_error( _SOFT_CHECK );
  cuda_safe_call( cudaDeviceSynchronize() );

  // residual b = eta - D phi, with the full Dirac operator in odd-even ordering
  cuda_apply_oe_op_PRECISION( p->w_componentwise_gpu, p->x_componentwise_gpu, op, l );
  cuda_vector_PRECISION_minus( p->b_componentwise_gpu, p->b_componentwise_gpu, p->w_componentwise_gpu, 0,
                               l->num_inner_lattice_sites * l->num_lattice_site_var, l, _CUDA_SYNC, 0, streams );
  p->initial_guess_zero = _NO_RES;

  // x = M^-1 b (Schur complement, GMRES or Richardson, reconstruction of the odd sites)
  cuda_solve_oddeven_PRECISION( p, op, l, threading );

  // phi += x on the GPU, then one copy of phi to the host (none if the caller reads it from phi_gpu)
  cuda_add_oddeven_componentwise_to_block_PRECISION<<<grid, block>>>( is->phi_gpu, p->x_componentwise_gpu,
                                                                      is->oe_perm_gpu, n_sites, n_even, nsv );
  cuda_check_error( _SOFT_CHECK );
  if ( is->keep_phi_on_gpu ) {
    cuda_safe_call( cudaDeviceSynchronize() );
    is->phi_result_host = phi;
  } else {
    cuda_safe_call( cudaMemcpy( phi, is->phi_gpu, (size_t)l->inner_vector_size * sizeof( cu_cmplx_PRECISION ),
                                cudaMemcpyDeviceToHost ) );
  }

  END_MASTER( threading )
  SYNC_CORES( threading )
}


/**
 * Full finest-level operator in odd-even ordering on GPU vectors: out_e = D_ee in_e + D_eo in_o, out_o =
 * D_oe in_e + D_oo in_o (D_oo from its single-precision copy, since this operator computes the residual
 * before the smoother, outside the half-precision window).
 *
 * @param out output vector (GPU)
 * @param in input vector (GPU)
 * @param op operator
 * @param l level
 */
void cuda_apply_oe_op_PRECISION( cuda_vector_PRECISION out, cuda_vector_PRECISION in, operator_PRECISION_struct *op,
                                 level_struct *l ) {

  // what we do in this function :

  // out_e  = Dee*in_e + Deo*in_o
  // out_o  = Doe*in_e + Doo*in_o

  cuda_vector_PRECISION tmp0 = op->buffer_gpu[0], tmp1 = op->buffer_gpu[1];

  cudaStream_t stream = CU_STREAM_PER_THREAD;
  cudaStream_t *const streams = &stream;

  // sizes of local vectors, totals as no threading within here
  int start_even = 0;
  int start_odd;
  start_odd = op->num_even_sites * l->num_lattice_site_var;
  // size of the clover term per lattice site
  unsigned int css = clover_site_size( l->num_lattice_site_var, l->depth );

  // set the whole tmp1 to zero
  // set GPU buffer to zero, to be used later in the intermediate steps
  cuda_vector_PRECISION_define( tmp1, make_cu_cmplx_PRECISION( 0, 0 ), 0, l->inner_vector_size, l, _CUDA_SYNC, 0,
                                streams );

  // FIRST : out_e  = Dee*in_e + Deo*in_o

  // even to even : tmp0_e = Dee * in_e
  PROF_PRECISION_START_UNTHREADED( _SC );
  cuda_op_diag_ee_PRECISION( tmp0, in, op, 0, op->num_even_sites, l );
  PROF_PRECISION_STOP_UNTHREADED( _SC, 1 );
  // tmp1_e = tmp1_e + Deo * in_o .. but note how tmp1_e is zero right before this call
  PROF_PRECISION_START_UNTHREADED( _NC );
  cuda_hopping_term_PRECISION( tmp1, in, op, _EVEN_SITES, l );
  PROF_PRECISION_STOP_UNTHREADED( _NC, 1 );
  cuda_vector_PRECISION_saxpy( out, tmp0, tmp1, make_cu_cmplx_PRECISION( 1.0, 0.0 ), start_even,
                               op->num_even_sites * l->num_lattice_site_var, l, _CUDA_SYNC, 0, streams );

  // SECOND : out_o  = Doe*in_e + Doo*in_o

  // odd to odd : tmp0_o = Doo * in_o
  PROF_PRECISION_START_UNTHREADED( _SC );
  // D_oo is kept (not inverted) only in the single-precision copy: this operator computes the
  // residual before the smoother, outside the half-precision window
  {
    constexpr size_t blockSize = 128;
    const size_t gridSize = minGridSizeForN( op->num_odd_sites, blockSize );
    cuda_site_diag_ee_componentwise_PRECISION<<<gridSize, blockSize>>>(
        tmp0 + start_odd, in + start_odd, op->clover_componentwise_gpu_oo_copy, op->num_odd_sites );
    cuda_safe_call( cudaDeviceSynchronize() );
  }
  PROF_PRECISION_STOP_UNTHREADED( _SC, 0 );
  // tmp1_o = tmp1_o + Doe * in_e .. but note how tmp1_o is zero right before this call
  PROF_PRECISION_START_UNTHREADED( _NC );
  cuda_hopping_term_PRECISION( tmp1, in, op, _ODD_SITES, l );
  PROF_PRECISION_STOP_UNTHREADED( _NC, 0 );
  cuda_vector_PRECISION_saxpy( out + start_odd, tmp0 + start_odd, tmp1 + start_odd, make_cu_cmplx_PRECISION( 1.0, 0.0 ),
                               0, op->num_odd_sites * l->num_lattice_site_var, l, _CUDA_SYNC, 0, streams );
}

/**
 * Odd-even smoother of the finest level on host vectors: reordering to the odd-even ordering (CPU),
 * residual, copies to the GPU, cuda_solve_oddeven_PRECISION, copy back and update of the host solution.
 *
 * @param p solver structure
 * @param op operator
 * @param l level
 * @param threading thread information
 */
extern "C" void cuda_solve_oddeven_PRECISION_vectorwrapper( gmres_PRECISION_struct *p, operator_PRECISION_struct *op,
                                                            level_struct *l, struct Thread *threading ) {

#ifdef RICHARDSON_SMOOTHER
  if ( p->richardson_update_omega == 1 ) {
    richardson_update_omega_PRECISION( p, l, threading );
    START_MASTER( threading )
    p->richardson_update_omega = 0;
    END_MASTER( threading )
  }
#endif

  START_MASTER( threading )

  // CUDA stream, only one as only the master thread is in charge of this
  cudaStream_t stream = CU_STREAM_PER_THREAD;
  cudaStream_t *const streams = &stream;

  // labels for certain vectors, and assignments for in/out in a CUDA sense
  cuda_vector_PRECISION b_gpu, b_componentwise_gpu, x_gpu, x_componentwise_gpu, w_componentwise_gpu;
  b_gpu = p->b_gpu;
  b_componentwise_gpu = p->b_componentwise_gpu;
  x_gpu = p->x_gpu;
  x_componentwise_gpu = p->x_componentwise_gpu;
  w_componentwise_gpu = p->w_componentwise_gpu;

  // copy from CPU to GPU the input vector
  cuda_vector_PRECISION_copy( b_gpu, p->b, 0, l->num_inner_lattice_sites * l->num_lattice_site_var, l, _H2D, _CUDA_SYNC,
                              0, streams );
  // if there's a residual to be computed, we need to transfer x too
  if ( p->initial_guess_zero == _RES ) {
    cuda_vector_PRECISION_copy( x_gpu, p->x, 0, l->num_inner_lattice_sites * l->num_lattice_site_var, l, _H2D,
                                _CUDA_SYNC, 0, streams );
  }

  // re-order the input vector in component-wise ordering
  uint gridSize = minGridSizeForN( op->num_even_sites, diracDefaultBlockSize );
  reorderArrayByComponent<<<gridSize, diracDefaultBlockSize>>>( b_componentwise_gpu, b_gpu, l->num_lattice_site_var,
                                                                op->num_even_sites );
  gridSize = minGridSizeForN( op->num_odd_sites, diracDefaultBlockSize );
  reorderArrayByComponent<<<gridSize, diracDefaultBlockSize>>>(
      b_componentwise_gpu + l->num_lattice_site_var * op->num_even_sites,
      b_gpu + l->num_lattice_site_var * op->num_even_sites, l->num_lattice_site_var, op->num_odd_sites );

  // if there's a residual to be computed, we need to reorder x too
  if ( p->initial_guess_zero == _RES ) {
    gridSize = minGridSizeForN( op->num_even_sites, diracDefaultBlockSize );
    reorderArrayByComponent<<<gridSize, diracDefaultBlockSize>>>( x_componentwise_gpu, x_gpu, l->num_lattice_site_var,
                                                                  op->num_even_sites );
    gridSize = minGridSizeForN( op->num_odd_sites, diracDefaultBlockSize );
    reorderArrayByComponent<<<gridSize, diracDefaultBlockSize>>>(
        x_componentwise_gpu + l->num_lattice_site_var * op->num_even_sites,
        x_gpu + l->num_lattice_site_var * op->num_even_sites, l->num_lattice_site_var, op->num_odd_sites );
  }

  cuda_safe_call( cudaDeviceSynchronize() );

  if ( p->initial_guess_zero == _RES ) {
    // compute the residual and store it in b_componentwise_gpu

    // first, apply the full Dirac operator, but in odd-even ordering
    cuda_apply_oe_op_PRECISION( w_componentwise_gpu, x_componentwise_gpu, op, l );

    // then, do the subtraction
    cuda_vector_PRECISION_minus( b_componentwise_gpu, b_componentwise_gpu, w_componentwise_gpu, 0,
                                 l->num_inner_lattice_sites * l->num_lattice_site_var, l, _CUDA_SYNC, 0, streams );
  }

  // if p->initial_guess_zero==_RES, then set it to _NO_RES as it has served
  // its purpose and we have computed the residual and given it to b
  if ( p->initial_guess_zero == _RES ) { p->initial_guess_zero = _NO_RES; }

  cuda_solve_oddeven_PRECISION( p, op, l, threading );

  // re-order the output back to chunk-wise ordering
  gridSize = minGridSizeForN( op->num_even_sites, diracDefaultBlockSize );
  reorderArrayByChunks<<<gridSize, diracDefaultBlockSize>>>( x_gpu, x_componentwise_gpu, l->num_lattice_site_var,
                                                             op->num_even_sites );
  gridSize = minGridSizeForN( op->num_odd_sites, diracDefaultBlockSize );
  reorderArrayByChunks<<<gridSize, diracDefaultBlockSize>>>(
      x_gpu + l->num_lattice_site_var * op->num_even_sites,
      x_componentwise_gpu + l->num_lattice_site_var * op->num_even_sites, l->num_lattice_site_var, op->num_odd_sites );
  cuda_safe_call( cudaDeviceSynchronize() );

  cuda_vector_PRECISION_copy( p->x, x_gpu, 0, l->inner_vector_size, l, _D2H, _CUDA_SYNC, 0, streams );

  END_MASTER( threading )
  SYNC_CORES( threading )
}

#endif
