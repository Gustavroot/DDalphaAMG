/**
 * @file
 * Wilson-Dirac operator with clover term on the GPU: whole finest level (componentwise layout) and
 * domain-decomposition blocks of the Schwarz smoother.
 */
#include <mpi.h>

extern "C"{

  #define IMPORT_FROM_EXTERN_C
  #include "main.h"
  #undef IMPORT_FROM_EXTERN_C

  #include "profiling.h"
  #include "operator.h"
}

#include "cuda_miscellaneous.h"
#include "cuda_dirac_kernels_PRECISION.h"
#include "cuda_dirac_kernels_componentwise_PRECISION.h"
#include "cuda_complex_cxx.h"
#include "cuda_ghost_PRECISION.h"
#include "cuda_half_ops_PRECISION.h"
#include "cuda_componentwise.h"
#ifdef CUDA_OPT

constexpr uint diracDefaultBlockSize = 128;

__constant__ cu_cmplx_PRECISION gamma_info_vals_PRECISION[16];
__constant__ int gamma_info_coo_PRECISION[16];


/**
 * Copies two GPU vectors of length l->vector_size to the host (synchronous).
 *
 * @param out host output, copy of out_gpu
 * @param out_gpu GPU vector
 * @param in host output, copy of in_gpu
 * @param in_gpu GPU vector
 * @param l level
 */
extern "C" void copy_2_cpu_PRECISION_v3( vector_PRECISION out, cuda_vector_PRECISION out_gpu, vector_PRECISION in, cuda_vector_PRECISION in_gpu, level_struct *l){
  cudaStream_t *streams_gmres = (l->p_PRECISION).streams;

  cuda_vector_PRECISION_copy( (void*)out, (void*)out_gpu, 0, l->inner_vector_size, l, _D2H, _CUDA_SYNC,
                              0, streams_gmres );
  cuda_vector_PRECISION_copy( (void*)in, (void*)in_gpu, 0, l->inner_vector_size, l, _D2H, _CUDA_SYNC,
                              0, streams_gmres );
}


/**
 * Hopping term of the blocks in direction ext_dir for one site, 6 threads per site: the spin projection of
 * the neighbor, the multiplication with the link (or its adjoint) and the accumulation into eta, through the
 * shared buffer buf.
 *
 * @param eta output of the block (GPU), already shifted to the block
 * @param phi input of the block (GPU), already shifted
 * @param start first entry of the block
 * @param s Schwarz structure
 * @param idx thread index
 * @param buf shared-memory buffer
 * @param ext_dir direction of the hopping term (0..3)
 */
__forceinline__ __device__ void
_cuda_block_d_plus_clover_PRECISION_6threads_naive(		cu_cmplx_PRECISION *eta, cu_cmplx_PRECISION *phi, int start,
                                                                schwarz_PRECISION_struct_on_gpu *s, int idx,
                                                                cu_cmplx_PRECISION *buf, int ext_dir ){

  int dir, k=0, j=0, i=0, **index = s->index, *ind, *neighbor = s->op.neighbor_table, loc_ind=idx%6,
      spin, w, *gamma_coo, idx_in_cublock = idx%blockDim.x;
  cu_cmplx_PRECISION *gamma_val, *buf1, *buf2, *buf3, *buf4;

  buf += (idx_in_cublock/6)*24;
  buf1 = buf + 0*6;
  buf2 = buf + 1*6;
  buf3 = buf + 2*6;
  buf4 = buf + 3*6;

  //TODO: implement a dynamic way of loading s->op.D into __shared__

  cu_config_PRECISION* D = s->op.D + (start/12)*36;
  cu_config_PRECISION* D_pt;

  cu_cmplx_PRECISION *leta, *lphi; //eta and phi are already shifted by 'start'

  // TODO: is there a reason for this not to be integrated with extra_dir ?
  dir = ext_dir;

  ind = index[dir];

  i = idx/6;
  k = ind[i];
  j = neighbor[4*k+dir];
  D_pt = D + 36*k + 9*dir;

  // already added <start> to the original input spinors
  lphi = phi;
  leta = eta;

  spin = (loc_ind/3)*2;
  //with this setup, gamma_val[0] gives spins 0 and 1, and gamma_val[1] spins 2 and 3
  //gamma_val = s->gamma_info_vals + dir*4 + spin;
  //gamma_coo = s->gamma_info_coo  + dir*4 + spin;
  gamma_val = gamma_info_vals_PRECISION + dir*4 + spin;
  gamma_coo = gamma_info_coo_PRECISION  + dir*4 + spin;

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


/**
 * gamma_val and gamma_coo are both loaded into shared memory for this kernel . Hopping term of the blocks in
 * direction ext_dir (one CUDA thread per 6 entries of a site).
 *
 * @param out output (GPU)
 * @param in input (GPU)
 * @param s Schwarz structure
 * @param thread_id thread id
 * @param csw clover coefficient
 * @param nr_threads_per_DD_block number of threads per domain-decomposition block
 * @param DD_blocks_to_compute indices of the domain-decomposition blocks to compute
 * @param num_latt_site_var number of variables per lattice site
 * @param block block structure
 * @param ext_dir direction of the hopping term (0..3)
 */
__global__ void
cuda_block_d_plus_clover_PRECISION_6threads_naive(		cu_cmplx_PRECISION* out, cu_cmplx_PRECISION* in,
                                                                schwarz_PRECISION_struct_on_gpu *s, int thread_id,
                                                                double csw, int nr_threads_per_DD_block, int* DD_blocks_to_compute,
                                                                int num_latt_site_var, block_struct* block, int ext_dir ){

  int idx, DD_block_id, block_id, start;
  idx = threadIdx.x + blockDim.x * blockIdx.x;

  cu_cmplx_PRECISION *shared_data_loc, *tmp_loc;

  // not really a DD block id, but rather a linear counting of a grouping (per DD block) of CUDA threads
  DD_block_id = idx/nr_threads_per_DD_block;

  // offsetting idx to make it zero at the beginning of the threads living within a DD block
  idx = idx%nr_threads_per_DD_block;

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

  //if(idx < 6*nr_block_even_sites){
    tmp_loc[threadIdx.x + 0*blockDim.x] = make_cu_cmplx_PRECISION(0.0,0.0);
    tmp_loc[threadIdx.x + 1*blockDim.x] = make_cu_cmplx_PRECISION(0.0,0.0);
    tmp_loc[threadIdx.x + 2*blockDim.x] = make_cu_cmplx_PRECISION(0.0,0.0);
    tmp_loc[threadIdx.x + 3*blockDim.x] = make_cu_cmplx_PRECISION(0.0,0.0);
  //} //even

  _cuda_block_d_plus_clover_PRECISION_6threads_naive(out, in, start, s, idx, tmp_loc, ext_dir);
}


/**
 * eta = D phi on the given domain-decomposition blocks (self coupling and the hopping terms inside the
 * blocks), on a stream.
 *
 * @param eta output vector
 * @param phi input vector
 * @param nr_DD_blocks_to_compute number of blocks to compute
 * @param s Schwarz structure
 * @param l level
 * @param threading thread information
 * @param stream_id index of the CUDA stream
 * @param streams CUDA streams
 * @param color color of the blocks (not used)
 * @param DD_blocks_to_compute_gpu indices of the blocks to compute (GPU)
 * @param DD_blocks_to_compute_cpu indices of the blocks to compute (host)
 */
extern "C" void
cuda_block_d_plus_clover_PRECISION(				cuda_vector_PRECISION eta, cuda_vector_PRECISION phi,
	                                                        int nr_DD_blocks_to_compute, schwarz_PRECISION_struct *s,
	                                                        level_struct *l, struct Thread *threading, int stream_id,
	                                                        cudaStream_t *streams, int color, int* DD_blocks_to_compute_gpu,
	                                                        int* DD_blocks_to_compute_cpu ){

  if( nr_DD_blocks_to_compute==0 ){ return; }

  int threads_per_cublock, nr_threads, nr_threads_per_DD_block, dir, n = s->num_block_sites;
  size_t tot_shared_mem;

  // clover term
  if ( g.csw == 0.0 ) {
    threads_per_cublock = 96;

    nr_threads = n;
    nr_threads *= l->num_lattice_site_var;
    nr_threads *= nr_DD_blocks_to_compute;

    nr_threads_per_DD_block = nr_threads / nr_DD_blocks_to_compute;

    tot_shared_mem = 0;

    cuda_clover_diag_PRECISION<<< nr_threads/threads_per_cublock, threads_per_cublock,
                                  tot_shared_mem, streams[stream_id]
                              >>>
                              ( eta, phi, s->s_on_gpu, g.my_rank, nr_threads_per_DD_block,
                                DD_blocks_to_compute_gpu, l->num_lattice_site_var, (s->cu_s).block );

  } else {
    threads_per_cublock = 96;

    // diag_oo inv
    nr_threads = n; // nr sites per DD block
    nr_threads = nr_threads*(12/2); // threads per site
    nr_threads = nr_threads*nr_DD_blocks_to_compute; // nr of DD blocks to compute
    nr_threads_per_DD_block = nr_threads/nr_DD_blocks_to_compute;
    tot_shared_mem = 2*(2*threads_per_cublock)*sizeof(cu_cmplx_PRECISION) +
                     1*42*(threads_per_cublock/6)*sizeof(cu_config_PRECISION);

    cuda_block_site_clover_PRECISION<<< nr_threads/threads_per_cublock, threads_per_cublock,
                                  tot_shared_mem, streams[stream_id]
                              >>>
                              ( eta, phi, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block,
                                DD_blocks_to_compute_gpu, l->num_lattice_site_var, (s->cu_s).block );
  }

  threads_per_cublock = 96;
  tot_shared_mem = 1*(2*threads_per_cublock)*sizeof(cu_cmplx_PRECISION) + 16*sizeof(cu_cmplx_PRECISION) + 16*sizeof(int);
  for( dir=0; dir<4; dir++ ){
    nr_threads = s->dir_length[dir];
    nr_threads = nr_threads*(12/2);
    nr_threads = nr_threads*nr_DD_blocks_to_compute;
    nr_threads_per_DD_block = nr_threads/nr_DD_blocks_to_compute;
    cuda_block_hopping_term_PRECISION_plus_6threads_naive<<< nr_threads/threads_per_cublock, threads_per_cublock,
                                                             tot_shared_mem, streams[stream_id]
                                                         >>>
                                                         ( eta, phi, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block,
                                                           DD_blocks_to_compute_gpu, l->num_lattice_site_var, (s->cu_s).block,
                                                           dir, _FULL_SYSTEM );
    cuda_block_hopping_term_PRECISION_minus_6threads_naive<<< nr_threads/threads_per_cublock, threads_per_cublock,
                                                              tot_shared_mem, streams[stream_id]
                                                          >>>
                                                          ( eta, phi, s->s_on_gpu, g.my_rank, g.csw, nr_threads_per_DD_block,
                                                            DD_blocks_to_compute_gpu, l->num_lattice_site_var, (s->cu_s).block,
                                                            dir, _FULL_SYSTEM );
  }
}

/** \brief Calculates the self-coupling term eta = D_sc phi.
 * 
 *  Vectors must be in componentwise ordering.
 * 
 *  \param[out]   eta           eta in eta = D_sc phi.
 *  \param[in]    phi           psi in eta = D_sc phi.
 *  \param[in]    clover        D_sc in eta = D_sc phi.
 *  \param[in]    num_sites     Number of lattice sites.
 *  \param[in]    l             The level_struct being passed around everywhere.
 */
extern "C" void _cuda_clover_PRECISION(cuda_vector_PRECISION eta, cuda_vector_PRECISION phi,
                                       cuda_config_PRECISION clover, int num_sites,
                                       level_struct *l) {
  constexpr size_t blockSize = 128;

  PROF_PRECISION_START_UNTHREADED( _SC );
  const size_t gridSize = minGridSizeForN(num_sites, blockSize);
  cuda_site_clover_PRECISION<<< gridSize, blockSize>>>(eta, phi, clover, num_sites);
  cuda_safe_call(cudaDeviceSynchronize());
  PROF_PRECISION_STOP_UNTHREADED( _SC, 1);
}


/**
 * eta = D phi for the whole finest level on GPU vectors in the componentwise layout: self coupling, spin
 * projection and communication of the boundaries, hopping terms (half-precision copies of the operator when
 * cuda_half_ops_PRECISION allows it).
 *
 * @param eta output vector
 * @param phi input vector
 * @param op operator
 * @param l level
 * @param threading thread information
 */
void cuda_d_plus_clover_PRECISION(
  cuda_vector_PRECISION eta, cuda_vector_PRECISION phi,
  operator_PRECISION_struct *op, level_struct *l, struct Thread *threading ) {
  RangeHandleType profilingRangeOperator = startProfilingRange("d_plus_clover_PRECISION (CUDA)");

  // There is no need to deal with multiple streams, so the default stream (per thread) is used.
  // It shall be handled as though being an array of streams of size 1.
  cudaStream_t stream = CU_STREAM_PER_THREAD;
  cudaStream_t* const streams = &stream;

  constexpr size_t blockSize = diracCommonBlockSize;
  const size_t gridSize = minGridSizeForN(l->num_inner_lattice_sites, blockSize);
  // links and prn/prp buffers in half precision (solve phase, -DCUDA_HALF_OPERATORS)?
  const int half_ops = cuda_half_ops_PRECISION(op, l);
  const int ghost_offset = half_ops ? CUDA_HOPPING_HALF_CHUNK : op->cuda_c.offset;

  const auto pbs = projection_buffer_size(l->num_lattice_site_var, l->num_lattice_sites);
  auto shift = to_cuda_cmplx_PRECISION(op->shift);

  // Apply Clover term
  if ( g.csw == 0.0 ) {
    cuda_vector_PRECISION_scale(eta, phi, shift, 0, l->inner_vector_size, l, _CUDA_SYNC, 0, streams);
  } else {
    PROF_PRECISION_START_UNTHREADED( _SC );
    cuda_op_clover_PRECISION(eta, phi, op, 0, l->num_inner_lattice_sites, l);
    PROF_PRECISION_STOP_UNTHREADED( _SC, 1 );
  }

  PROF_PRECISION_START_UNTHREADED( _NC );

  // fused hopping term: one projection kernel, ghost exchange of the prn/prp buffers,
  // one gather kernel
  cuda_hopping_args_PRECISION args;
  args.prn[0] = op->prnT_gpu; args.prn[1] = op->prnZ_gpu; args.prn[2] = op->prnY_gpu; args.prn[3] = op->prnX_gpu;
  args.prp[0] = op->prpT_gpu; args.prp[1] = op->prpZ_gpu; args.prp[2] = op->prpY_gpu; args.prp[3] = op->prpX_gpu;
  args.D[0] = op->Ds_componentwise_gpu[T]; args.D[1] = op->Ds_componentwise_gpu[Z];
  args.D[2] = op->Ds_componentwise_gpu[Y]; args.D[3] = op->Ds_componentwise_gpu[X];
  for ( int mu=0; mu<4; mu++ ) {
    args.Dh[mu] = half_ops ? ((__half2 const*) op->Ds_half_gpu[mu]) : NULL;
    args.Dh_scale[mu] = op->Ds_half_scale[mu];
  }
  if ( half_ops ) {
    cuda_hopping_project_componentwise_half_PRECISION<<<gridSize, blockSize>>>( args, phi, op->neighbor_table_gpu,
                                                                           0, l->num_inner_lattice_sites );
  } else {
    cuda_hopping_project_componentwise_PRECISION<<<gridSize, blockSize>>>( args, phi, op->neighbor_table_gpu,
                                                                           0, l->num_inner_lattice_sites );
  }
  cuda_safe_call(cudaDeviceSynchronize());

  cuda_ghost_sendrecv_offset_PRECISION(op->prnT_gpu, T, -1, &(op->cuda_c), _FULL_SYSTEM, l, ghost_offset);
  cuda_ghost_sendrecv_offset_PRECISION(op->prnZ_gpu, Z, -1, &(op->cuda_c), _FULL_SYSTEM, l, ghost_offset);
  cuda_ghost_sendrecv_offset_PRECISION(op->prnY_gpu, Y, -1, &(op->cuda_c), _FULL_SYSTEM, l, ghost_offset);
  cuda_ghost_sendrecv_offset_PRECISION(op->prnX_gpu, X, -1, &(op->cuda_c), _FULL_SYSTEM, l, ghost_offset);
  cuda_ghost_sendrecv_offset_PRECISION(op->prpT_gpu, T, +1, &(op->cuda_c), _FULL_SYSTEM, l, ghost_offset);
  cuda_ghost_sendrecv_offset_PRECISION(op->prpZ_gpu, Z, +1, &(op->cuda_c), _FULL_SYSTEM, l, ghost_offset);
  cuda_ghost_sendrecv_offset_PRECISION(op->prpY_gpu, Y, +1, &(op->cuda_c), _FULL_SYSTEM, l, ghost_offset);
  cuda_ghost_sendrecv_offset_PRECISION(op->prpX_gpu, X, +1, &(op->cuda_c), _FULL_SYSTEM, l, ghost_offset);

  cuda_ghost_wait_offset_PRECISION(op->prnT_gpu, T, -1, &(op->cuda_c), _FULL_SYSTEM, l, ghost_offset);
  cuda_ghost_wait_offset_PRECISION(op->prnZ_gpu, Z, -1, &(op->cuda_c), _FULL_SYSTEM, l, ghost_offset);
  cuda_ghost_wait_offset_PRECISION(op->prnY_gpu, Y, -1, &(op->cuda_c), _FULL_SYSTEM, l, ghost_offset);
  cuda_ghost_wait_offset_PRECISION(op->prnX_gpu, X, -1, &(op->cuda_c), _FULL_SYSTEM, l, ghost_offset);
  cuda_ghost_wait_offset_PRECISION(op->prpT_gpu, T, +1, &(op->cuda_c), _FULL_SYSTEM, l, ghost_offset);
  cuda_ghost_wait_offset_PRECISION(op->prpZ_gpu, Z, +1, &(op->cuda_c), _FULL_SYSTEM, l, ghost_offset);
  cuda_ghost_wait_offset_PRECISION(op->prpY_gpu, Y, +1, &(op->cuda_c), _FULL_SYSTEM, l, ghost_offset);
  cuda_ghost_wait_offset_PRECISION(op->prpX_gpu, X, +1, &(op->cuda_c), _FULL_SYSTEM, l, ghost_offset);
  cuda_safe_call(cudaDeviceSynchronize());

  if ( half_ops ) {
    cuda_hopping_gather_componentwise_half_PRECISION<<<gridSize, blockSize>>>( eta, args, op->neighbor_table_gpu,
                                                                          0, l->num_inner_lattice_sites );
  } else {
    cuda_hopping_gather_componentwise_PRECISION<<<gridSize, blockSize>>>( eta, args, op->neighbor_table_gpu,
                                                                          0, l->num_inner_lattice_sites );
  }
  cuda_safe_call(cudaDeviceSynchronize());

  PROF_PRECISION_STOP_UNTHREADED( _NC, 1 );
  endProfilingRange(profilingRangeOperator);
}


/**
 * eta = D phi for host vectors in the lexicographic layout (finest level only): copy to the GPU, reordering
 * into the componentwise layout, cuda_d_plus_clover_PRECISION, reordering back and copy to the host.
 *
 * @param eta output vector
 * @param phi input vector
 * @param op operator
 * @param l level
 * @param threading thread information
 */
extern "C" void cuda_d_plus_clover_PRECISION_vectorwrapper(vector_PRECISION eta, complex_PRECISION const *phi, operator_PRECISION_struct *op,
                                         level_struct *l, struct Thread *threading){
  // Performance is achieved through GPU acceleration and not multi-threading.
  START_UNTHREADED_FUNCTION(threading)
  if (l->depth != 0) {
    // It is not properly tested that this integrates properly with the way memory is allocated
    // in coarser grids. Also the interactions with the other CUDA AMG code is not yet properly
    // tested.
    error0("cuda_d_plus_clover_PRECISION_vectorwrapper may only be called from the finest level.");
  }
  // the host vectors in the lexicographic layout are staged in the componentwise buffer that is
  // free at that moment: phi in w before the operator, eta in x after it
  cuda_vector_PRECISION eta_componentwise_gpu, phi_componentwise_gpu;
  eta_componentwise_gpu = op->w_componentwise_gpu;
  phi_componentwise_gpu = op->x_componentwise_gpu;
  cudaStream_t stream = CU_STREAM_PER_THREAD;
  cudaStream_t* const streams = &stream;
  
  cuda_vector_PRECISION_copy(eta_componentwise_gpu, phi, 0, l->inner_vector_size, l, _H2D, _CUDA_SYNC, 0, streams);
  const uint gridSize = minGridSizeForN(l->num_inner_lattice_sites, diracDefaultBlockSize);
  reorderArrayByComponent<<<gridSize, diracDefaultBlockSize>>>(
    phi_componentwise_gpu, eta_componentwise_gpu, l->num_lattice_site_var, l->num_inner_lattice_sites);
  cuda_safe_call(cudaDeviceSynchronize());

  cuda_d_plus_clover_PRECISION(eta_componentwise_gpu, phi_componentwise_gpu, op, l, threading);

  reorderArrayByChunks<<<gridSize, diracDefaultBlockSize>>>(
    phi_componentwise_gpu, eta_componentwise_gpu, l->num_lattice_site_var, l->num_inner_lattice_sites);
  // implicit device synchronize
  cuda_vector_PRECISION_copy(eta, phi_componentwise_gpu, 0, l->inner_vector_size, l, _D2H, _CUDA_SYNC, 0, streams);
  END_UNTHREADED_FUNCTION(threading)
}
#endif
