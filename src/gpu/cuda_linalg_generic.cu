/**
 * @file
 * Vector operations and global inner products on GPU vectors, including the half-precision Arnoldi basis of
 * the depth-0 GPU smoother (-DCUDA_HALF_OPERATORS).
 */
#include <mpi.h>

extern "C" {

#define IMPORT_FROM_EXTERN_C
#include "main.h"
#undef IMPORT_FROM_EXTERN_C
}

#ifdef CUDA_OPT

//#include "global_defs.h"

// this macro is used to determine the number of threads per
// CUDA block for dot products offloaded to GPUs
#define imin( a, b ) ( a < b ? a : b )
// IMPORTANT : if changed, change also in src/linsolve_generic.c
static const int threadsPerBlockDP = 256;


/**
 * Copies size_of_copy entries from position start between host and GPU vectors (or between GPU vectors),
 * synchronously or on a stream. Aborts on a wrong direction or synchronization type.
 *
 * @param out destination
 * @param in source
 * @param start first entry
 * @param size_of_copy number of entries
 * @param l level
 * @param memcpy_kind _H2D, _D2H or _D2D
 * @param cuda_async_type _CUDA_SYNC or _CUDA_ASYNC
 * @param stream_id index of the CUDA stream in streams
 * @param streams CUDA streams
 */
extern "C" void cuda_vector_PRECISION_copy( void *out, void const *in, int start, int size_of_copy, level_struct *l,
                                            int memcpy_kind, int cuda_async_type, int stream_id,
                                            cudaStream_t *streams ) {

  switch ( memcpy_kind ) {

    case _H2D:

      if ( cuda_async_type == _CUDA_ASYNC ) {
        cuda_safe_call( cudaMemcpyAsync( (cuda_vector_PRECISION)( out ) + start, (vector_PRECISION)( in ) + start,
                                         size_of_copy * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice,
                                         streams[stream_id] ) );
      } else if ( cuda_async_type == _CUDA_SYNC ) {
        cuda_safe_call( cudaMemcpy( (cuda_vector_PRECISION)( out ) + start, (vector_PRECISION)( in ) + start,
                                    size_of_copy * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );
      } else {
        if ( g.my_rank == 0 ) {
          printf( "Wrong option for cuda_async_type in call to cuda_vector_PRECISION_copy(...).\n" );
        }
        MPI_Abort( MPI_COMM_WORLD, 51 );
      }
      break;

    case _D2H:

      if ( cuda_async_type == _CUDA_ASYNC ) {
        cuda_safe_call( cudaMemcpyAsync( (vector_PRECISION)( out ) + start, (cuda_vector_PRECISION)( in ) + start,
                                         size_of_copy * sizeof( cu_cmplx_PRECISION ), cudaMemcpyDeviceToHost,
                                         streams[stream_id] ) );
      } else if ( cuda_async_type == _CUDA_SYNC ) {
        cuda_safe_call( cudaMemcpy( (vector_PRECISION)( out ) + start, (cuda_vector_PRECISION)( in ) + start,
                                    size_of_copy * sizeof( cu_cmplx_PRECISION ), cudaMemcpyDeviceToHost ) );
      } else {
        if ( g.my_rank == 0 ) {
          printf( "Wrong option for cuda_async_type in call to cuda_vector_PRECISION_copy(...).\n" );
        }
        MPI_Abort( MPI_COMM_WORLD, 51 );
      }
      break;

    case _D2D:

      if ( cuda_async_type == _CUDA_ASYNC ) {
        //cuda_safe_call( cudaMemcpyAsync((vector_PRECISION)(out) + start, (cuda_vector_PRECISION)(in) + start,
        // size_of_copy*sizeof(cu_cmplx_PRECISION), cudaMemcpyDeviceToHost, streams[stream_id]) );
        cuda_safe_call( cudaMemcpyAsync( (cuda_vector_PRECISION)( out ) + start, (cuda_vector_PRECISION)( in ) + start,
                                         size_of_copy * sizeof( cu_cmplx_PRECISION ), cudaMemcpyDeviceToDevice,
                                         streams[stream_id] ) );
      } else if ( cuda_async_type == _CUDA_SYNC ) {
        //cuda_safe_call( cudaMemcpy((vector_PRECISION)(out) + start, (cuda_vector_PRECISION)(in) + start,
        // size_of_copy*sizeof(cu_cmplx_PRECISION), cudaMemcpyDeviceToHost) );
        cuda_safe_call( cudaMemcpy( (cuda_vector_PRECISION)( out ) + start, (cuda_vector_PRECISION)( in ) + start,
                                    size_of_copy * sizeof( cu_cmplx_PRECISION ), cudaMemcpyDeviceToDevice ) );
      } else {
        if ( g.my_rank == 0 ) {
          printf( "Wrong option for cuda_async_type in call to cuda_vector_PRECISION_copy(...).\n" );
        }
        MPI_Abort( MPI_COMM_WORLD, 51 );
      }
      break;

    // In case the direction of copy is not one of {H2D, D2H, D2D}
    default:
      if ( g.my_rank == 0 ) { printf( "Incorrect copy direction of CUDA vector.\n" ); }
      MPI_Abort( MPI_COMM_WORLD, 51 );
  }
}

// launch configuration of the elementwise vector kernels: 256 threads per block and a grid-stride
// loop over at most 1024 blocks (one element per thread with 32-thread blocks left the GPU limited
// by the block scheduling: 5-30% of the DRAM bandwidth for define, scale, saxpy and minus)
static constexpr int cuda_vector_block_size = 256;
/**
 * Launch configuration of the elementwise vector kernels: 256 threads per block and a grid-stride loop over
 * at most 1024 blocks (one element per thread with 32-thread blocks left the GPU limited by the block
 * scheduling: 5-30% of the DRAM bandwidth for define, scale, saxpy and minus).
 *
 * @param length number of entries
 * @return number of blocks
 */
static inline int cuda_vector_grid_size( int length ) {
  int nr_blocks = ( length + cuda_vector_block_size - 1 ) / cuda_vector_block_size;
  return nr_blocks < 1 ? 1 : ( nr_blocks > 1024 ? 1024 : nr_blocks );
}

/**
 * z = x - y (grid-stride loop).
 *
 * @param z output vector (GPU)
 * @param x first input vector (GPU)
 * @param y second input vector (GPU)
 * @param length number of entries
 */
__global__ void _cuda_vector_PRECISION_minus( cuda_vector_PRECISION z, cuda_vector_PRECISION x, cuda_vector_PRECISION y,
                                              int length ) {
  for ( int idx = threadIdx.x + blockDim.x * blockIdx.x; idx < length; idx += blockDim.x * gridDim.x )
    z[idx] = cu_csub_PRECISION( x[idx], y[idx] );
}

/**
 * z = x - y on the entries start..start+length-1 of GPU vectors.
 *
 * @param z output vector (GPU)
 * @param x first input vector (GPU)
 * @param y second input vector (GPU)
 * @param start first entry
 * @param length number of entries
 * @param l level
 * @param sync_type _CUDA_SYNC (synchronize the device afterwards) or _CUDA_ASYNC
 * @param stream_id index of the CUDA stream in streams
 * @param streams CUDA streams
 */
extern "C" void cuda_vector_PRECISION_minus( cuda_vector_PRECISION z, cuda_vector_PRECISION x, cuda_vector_PRECISION y,
                                             int start, int length, level_struct *l, int sync_type, int stream_id,
                                             cudaStream_t *streams ) {

  if ( length <= 0 ) return;
  _cuda_vector_PRECISION_minus<<<cuda_vector_grid_size( length ), cuda_vector_block_size, 0, streams[stream_id]>>>(
      z + start, x + start, y + start, length );

  if ( sync_type == _CUDA_SYNC ) { cuda_safe_call( cudaDeviceSynchronize() ); }
}

/**
 * z = x + alpha y (grid-stride loop).
 *
 * @param z output vector (GPU)
 * @param x first input vector (GPU)
 * @param y second input vector (GPU)
 * @param alpha factor
 * @param length number of entries
 */
__global__ void _cuda_vector_PRECISION_saxpy( cuda_vector_PRECISION z, cuda_vector_PRECISION x, cuda_vector_PRECISION y,
                                              cu_cmplx_PRECISION alpha, int length ) {
  for ( int idx = threadIdx.x + blockDim.x * blockIdx.x; idx < length; idx += blockDim.x * gridDim.x )
    z[idx] = cu_cadd_PRECISION( x[idx], cu_cmul_PRECISION( alpha, y[idx] ) );
}

/**
 * z = x + alpha y on the entries start..start+length-1 of GPU vectors.
 *
 * @param z output vector (GPU)
 * @param x first input vector (GPU)
 * @param y second input vector (GPU)
 * @param alpha factor
 * @param start first entry
 * @param length number of entries
 * @param l level
 * @param sync_type _CUDA_SYNC (synchronize the device afterwards) or _CUDA_ASYNC
 * @param stream_id index of the CUDA stream in streams
 * @param streams CUDA streams
 */
extern "C" void cuda_vector_PRECISION_saxpy( cuda_vector_PRECISION z, cuda_vector_PRECISION x, cuda_vector_PRECISION y,
                                             cu_cmplx_PRECISION alpha, int start, int length, level_struct *l,
                                             int sync_type, int stream_id, cudaStream_t *streams ) {

  if ( length <= 0 ) return;

  PROF_PRECISION_START( _LA8 );

  _cuda_vector_PRECISION_saxpy<<<cuda_vector_grid_size( length ), cuda_vector_block_size, 0, streams[stream_id]>>>(
      z + start, x + start, y + start, alpha, length );

  if ( sync_type == _CUDA_SYNC ) { cuda_safe_call( cudaDeviceSynchronize() ); }

  PROF_PRECISION_STOP( _LA8, (double)( length ) / (double)l->inner_vector_size );
}

typedef struct {
  cu_cmplx_PRECISION *v[CUDA_MULTI_SAXPY_MAX];
  cu_cmplx_PRECISION alpha[CUDA_MULTI_SAXPY_MAX];
} multi_saxpy_args_PRECISION;

/**
 * z = z + sum_i alpha_i v_i for the n vectors of args (grid-stride loop).
 *
 * @param z output vector (GPU)
 * @param args vectors and factors (at most CUDA_MULTI_SAXPY_MAX)
 * @param n number of vectors
 * @param length number of entries
 */
__global__ void _cuda_vector_PRECISION_multi_saxpy( cuda_vector_PRECISION z, multi_saxpy_args_PRECISION args, int n,
                                                    int length ) {
  for ( int k = threadIdx.x + blockDim.x * blockIdx.x; k < length; k += blockDim.x * gridDim.x ) {
    cu_cmplx_PRECISION acc = z[k];
    for ( int i = 0; i < n; i++ ) acc = cu_cadd_PRECISION( acc, cu_cmul_PRECISION( args.alpha[i], args.v[i][k] ) );
    z[k] = acc;
  }
}

/**
 * z = z + sum_i alpha[i] V[i] for i < n, on [start, start+length): one pass over z instead of n calls of
 * cuda_vector_PRECISION_saxpy (each with its own kernel and synchronisation)
 *
 * @param z output vector (GPU), updated
 * @param V input vectors (GPU)
 * @param alpha factors (host)
 * @param n number of vectors
 * @param start first index
 * @param length number of entries
 * @param l level
 * @param sync_type _CUDA_SYNC (synchronize the device afterwards) or _CUDA_ASYNC
 * @param stream_id index of the CUDA stream in streams
 * @param streams CUDA streams
 */
extern "C" void cuda_vector_PRECISION_multi_saxpy( cuda_vector_PRECISION z, cuda_vector_PRECISION *V,
                                                   cu_cmplx_PRECISION *alpha, int n, int start, int length,
                                                   level_struct *l, int sync_type, int stream_id,
                                                   cudaStream_t *streams ) {

  const int threads_per_cublock = 256;
  const int nr_blocks = imin( 1024, ( length + threads_per_cublock - 1 ) / threads_per_cublock );

  PROF_PRECISION_START( _LA8 );

  for ( int i0 = 0; i0 < n; i0 += CUDA_MULTI_SAXPY_MAX ) {
    multi_saxpy_args_PRECISION args;
    int m = imin( CUDA_MULTI_SAXPY_MAX, n - i0 );
    for ( int i = 0; i < m; i++ ) {
      args.v[i] = V[i0 + i] + start;
      args.alpha[i] = alpha[i0 + i];
    }
    _cuda_vector_PRECISION_multi_saxpy<<<nr_blocks, threads_per_cublock, 0, streams[stream_id]>>>( z + start, args, m,
                                                                                                   length );
  }
  cuda_check_error( _SOFT_CHECK );

  if ( sync_type == _CUDA_SYNC ) { cuda_safe_call( cudaDeviceSynchronize() ); }

  PROF_PRECISION_STOP( _LA8, (double)( n ) * (double)( length ) / (double)l->inner_vector_size );
}

/**
 * Partial sums of conj(a) b: one per block (shared-memory reduction, threadsPerBlockDP threads per block).
 *
 * @param a first vector (GPU)
 * @param b second vector (GPU)
 * @param c output: one partial sum per block
 * @param N number of entries
 */
__global__ void _cuda_process_partial_inner_product_PRECISION( cuda_vector_PRECISION a, cuda_vector_PRECISION b,
                                                               cu_cmplx_PRECISION *c, int N ) {

  // partially taken from https://github.com/jiekebo/CUDA-By-Example/blob/master/5-dotproduct.cu

  __shared__ cu_cmplx_PRECISION cache[threadsPerBlockDP];
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  int cacheIndex = threadIdx.x;

  cu_cmplx_PRECISION temp = make_cu_cmplx_PRECISION( 0.0, 0.0 );
  while ( tid < N ) {
    temp = cu_cadd_PRECISION( temp, cu_cmul_PRECISION( cu_conj_PRECISION( a[tid] ), b[tid] ) );
    tid += blockDim.x * gridDim.x;
  }

  // set the cache values
  cache[cacheIndex] = temp;

  // synchronize threads in this block
  __syncthreads();

  // for reductions, threadsPerBlock must be a power of 2
  // because of the following code
  int i = blockDim.x / 2;
  while ( i != 0 ) {
    if ( cacheIndex < i ) {
      //cache[cacheIndex] += cache[cacheIndex + i];
      cache[cacheIndex] = cu_cadd_PRECISION( cache[cacheIndex], cache[cacheIndex + i] );
    }
    __syncthreads();
    i /= 2;
  }

  if ( cacheIndex == 0 ) { c[blockIdx.x] = cache[0]; }
}

/**
 * Global inner products result[i] = V[i]^dagger psi, i = 0..n-1, over the entries start..end-1 of GPU
 * vectors and over the processes of the level: partial sums per block on the GPU, one copy of all of them to
 * the host, sums and MPI_Allreduce on the host.
 *
 * @param V vectors (GPU)
 * @param psi vector (GPU)
 * @param result output: the n inner products
 * @param n number of vectors
 * @param start first entry
 * @param end entry after the last
 * @param p solver structure
 * @param l level
 * @param threading thread information
 */
void cuda_global_inner_product_PRECISION( cuda_vector_PRECISION *V, cuda_vector_PRECISION psi,
                                          complex_PRECISION *result, int n, int start, int end,
                                          gmres_PRECISION_struct *p, level_struct *l, struct Thread *threading ) {

  // as many blocks as the partial-sum buffers allow (see the allocation in linsolve_generic.c)
  const int N = end - start;
  const int blocksPerGrid = imin( p->gpu_dotprods_memsize, ( N + threadsPerBlockDP - 1 ) / threadsPerBlockDP );

  cudaStream_t stream = CU_STREAM_PER_THREAD;
  cudaStream_t *const streams = &stream;

  vector_PRECISION *partial_sums = p->gpu_dotprods_partial_sums;
  cuda_vector_PRECISION *dev_partial_sums = p->gpu_dotprods_dev_partial_sums;
  vector_PRECISION global_sums = p->gpu_dotprods_global_sums;

  for ( int i = 0; i < n; i++ ) {
    _cuda_process_partial_inner_product_PRECISION<<<blocksPerGrid, threadsPerBlockDP>>>( V[i] + start, psi + start,
                                                                                         dev_partial_sums[i], N );
  }
  cuda_safe_call( cudaDeviceSynchronize() );

  // one copy for all the partial sums (dev_partial_sums[i] = dev_partial_sums[0] + i*gpu_dotprods_memsize)
  cuda_vector_PRECISION_copy( partial_sums[0], dev_partial_sums[0], 0, n * p->gpu_dotprods_memsize, l, _D2H, _CUDA_SYNC,
                              0, streams );

  for ( int i = 0; i < n; i++ ) {
    result[i] = 0.0;
    for ( int j = 0; j < blocksPerGrid; j++ ) { result[i] += partial_sums[i][j]; }
  }

  // FIXME ? ( is g.num_processes the best way to go here? )
  if ( g.num_processes > 1 ) {
    MPI_Allreduce( result, global_sums, n, MPI_COMPLEX_PRECISION, MPI_SUM,
                   ( l->depth == 0 ) ? g.comm_cart : l->gs_PRECISION.level_comm );
    for ( int i = 0; i < n; i++ ) { result[i] = global_sums[i]; }
  }
}


#ifdef CUDA_HALF_OPERATORS
// ---------------------------------------------------------------------------------------------
// Half-precision Arnoldi basis of the depth-0 GPU smoother: Vh[i] = s V[i] in __half2, with
// s = sqrt(global vector length) capped at 4096, so that the entries of the unit basis vectors are
// O(1) (and at most 4096, far below the half range, if a vector is localized). Arithmetic in float.
// The inner products <V_i, w>, the Gram-Schmidt update and x = x + V y read the half basis; the new
// basis vector is written in float (input of the next Schur complement application) and in half by
// the same kernel. Active in the solve together with the half-precision smoother operators.
// ---------------------------------------------------------------------------------------------
#include <cuda_fp16.h>

/**
 * Half-precision Arnoldi basis of the depth-0 GPU smoother: Vh[i] = s V[i] in __half2, with s = sqrt(global
 * vector length) capped at 4096, so that the entries of the unit basis vectors are O(1) (and at most 4096,
 * far below the half range, if a vector is localized). Arithmetic in float. The inner products <V_i, w>, the
 * Gram-Schmidt update and x = x + V y read the half basis; the new basis vector is written in float (input
 * of the next Schur complement application) and in half by the same kernel. Active in the solve together
 * with the half-precision smoother operators. This function returns the scale s.
 *
 * @param local_length local vector length
 * @return the scale s
 */
extern "C" float cuda_half_krylov_scale_PRECISION( int local_length ) {
  const double s = sqrt( (double)local_length * g.num_processes );
  return (float)( s < 4096.0 ? s : 4096.0 );
}

/**
 * Tells whether the GMRES of the depth-0 GPU smoother uses its half-precision basis: single precision, depth
 * 0, basis allocated, solve phase with the half-precision smoother.
 *
 * @param p solver structure
 * @param l level
 * @return 1 if the half-precision basis is used
 */
extern "C" int cuda_half_krylov_PRECISION( gmres_PRECISION_struct *p, level_struct *l ) {
  return sizeof( PRECISION ) == sizeof( float ) && l->depth == 0 && p->Vh_gpu != NULL && g.cuda_half_solve &&
      g.cuda_half_smoother;
}

/**
 * Pointer to the i-th vector of the half-precision basis of the solver.
 *
 * @param p solver structure
 * @param i index of the basis vector
 * @return pointer to Vh_i (__half2)
 */
extern "C" void *cuda_half_krylov_vector_PRECISION( gmres_PRECISION_struct *p, int i ) {
  return (void *)( ( (__half2 *)p->Vh_gpu ) + (size_t)i * p->gpu_syst_size );
}

/**
 * v = alpha w (float) and vh = s alpha w (half)
 *
 * @param v float output
 * @param vh half-precision output
 * @param w input vector (GPU)
 * @param alpha factor
 * @param s scale of the half-precision basis
 * @param length number of entries
 */
static __global__ void _cuda_vector_PRECISION_scale_to_half( cuda_vector_PRECISION v, __half2 *vh,
                                                             cuda_vector_PRECISION w, PRECISION alpha, float s,
                                                             int length ) {
  for ( int k = threadIdx.x + blockDim.x * blockIdx.x; k < length; k += blockDim.x * gridDim.x ) {
    cu_cmplx_PRECISION x = w[k];
    x.x *= alpha;
    x.y *= alpha;
    v[k] = x;
    vh[k] = __floats2half2_rn( s * (float)x.x, s * (float)x.y );
  }
}

typedef struct {
  __half2 const *v[CUDA_MULTI_SAXPY_MAX];
  cu_cmplx_PRECISION alpha[CUDA_MULTI_SAXPY_MAX];
} multi_saxpy_half_args_PRECISION;

/**
 * z = (overwrite ? 0 : z) + sum_i alpha_i vh_i / s
 *
 * @param z output vector (GPU)
 * @param args half-precision vectors and factors
 * @param n number of vectors
 * @param overwrite 1: z is overwritten, 0: z is updated
 * @param inv_s 1/s, inverse scale of the basis
 * @param length number of entries
 */
static __global__ void _cuda_vector_PRECISION_multi_saxpy_half( cuda_vector_PRECISION z,
                                                                multi_saxpy_half_args_PRECISION args, int n,
                                                                int overwrite, float inv_s, int length ) {
  for ( int k = threadIdx.x + blockDim.x * blockIdx.x; k < length; k += blockDim.x * gridDim.x ) {
    cu_cmplx_PRECISION acc = overwrite ? make_cu_cmplx_PRECISION( 0.0, 0.0 ) : z[k];
    for ( int i = 0; i < n; i++ ) {
      const float2 f = __half22float2( args.v[i][k] );
      acc = cu_cadd_PRECISION(
          acc, cu_cmul_PRECISION( args.alpha[i], make_cu_cmplx_PRECISION( inv_s * f.x, inv_s * f.y ) ) );
    }
    z[k] = acc;
  }
}

/**
 * partial sums of conj(a) b with a in half (as _cuda_process_partial_inner_product_PRECISION)
 *
 * @param a first vector (GPU)
 * @param b second vector (GPU)
 * @param c output: one partial sum per block
 * @param N number of entries
 */
static __global__ void _cuda_process_partial_inner_product_half_PRECISION( __half2 const *a, cuda_vector_PRECISION b,
                                                                           cu_cmplx_PRECISION *c, int N ) {
  __shared__ cu_cmplx_PRECISION cache[threadsPerBlockDP];
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  const int cacheIndex = threadIdx.x;
  cu_cmplx_PRECISION temp = make_cu_cmplx_PRECISION( 0.0, 0.0 );
  while ( tid < N ) {
    const float2 f = __half22float2( a[tid] );
    temp = cu_cadd_PRECISION( temp, cu_cmul_PRECISION( make_cu_cmplx_PRECISION( f.x, -f.y ), b[tid] ) );
    tid += blockDim.x * gridDim.x;
  }
  cache[cacheIndex] = temp;
  __syncthreads();
  for ( int i = blockDim.x / 2; i != 0; i /= 2 ) {
    if ( cacheIndex < i ) cache[cacheIndex] = cu_cadd_PRECISION( cache[cacheIndex], cache[cacheIndex + i] );
    __syncthreads();
  }
  if ( cacheIndex == 0 ) c[blockIdx.x] = cache[0];
}

/**
 * v = alpha w (float) and vh = s alpha w (half) on the entries start..start+length-1, with one kernel;
 * synchronizes the device.
 *
 * @param v float output
 * @param vh half-precision output
 * @param w input vector (GPU)
 * @param alpha factor
 * @param s scale of the half-precision basis
 * @param start first entry
 * @param length number of entries
 * @param l level
 */
extern "C" void cuda_vector_PRECISION_scale_to_half( cuda_vector_PRECISION v, void *vh, cuda_vector_PRECISION w,
                                                     PRECISION alpha, float s, int start, int length,
                                                     level_struct *l ) {
  const int threads = 256, blocks = imin( 1024, ( length + threads - 1 ) / threads );
  _cuda_vector_PRECISION_scale_to_half<<<blocks, threads>>>( v + start, ( (__half2 *)vh ) + start, w + start, alpha, s,
                                                             length );
  cuda_safe_call( cudaDeviceSynchronize() );
}

/**
 * z = (overwrite ? 0 : z) + inv_s sum_i alpha_i Vh[i] on the entries start..start+length-1 (half-precision
 * basis vectors); synchronizes the device.
 *
 * @param z output vector (GPU)
 * @param Vh half-precision basis vectors (GPU)
 * @param alpha factors (host)
 * @param n number of vectors
 * @param overwrite 1: z is overwritten, 0: z is updated
 * @param inv_s 1/s, inverse scale of the basis
 * @param start first index
 * @param length number of entries
 * @param l level
 */
extern "C" void cuda_vector_PRECISION_multi_saxpy_half( cuda_vector_PRECISION z, void **Vh, cu_cmplx_PRECISION *alpha,
                                                        int n, int overwrite, float inv_s, int start, int length,
                                                        level_struct *l ) {
  const int threads = 256, blocks = imin( 1024, ( length + threads - 1 ) / threads );
  for ( int i0 = 0; i0 < n; i0 += CUDA_MULTI_SAXPY_MAX ) {
    multi_saxpy_half_args_PRECISION args;
    const int m = imin( CUDA_MULTI_SAXPY_MAX, n - i0 );
    for ( int i = 0; i < m; i++ ) {
      args.v[i] = ( (__half2 const *)Vh[i0 + i] ) + start;
      args.alpha[i] = alpha[i0 + i];
    }
    _cuda_vector_PRECISION_multi_saxpy_half<<<blocks, threads>>>( z + start, args, m, overwrite && i0 == 0, inv_s,
                                                                  length );
  }
  cuda_safe_call( cudaDeviceSynchronize() );
}

/**
 * as cuda_global_inner_product_PRECISION, with V[i] = Vh[i] / s
 *
 * @param Vh half-precision basis vectors (GPU)
 * @param psi vector (GPU)
 * @param result output: the n inner products
 * @param n number of vectors
 * @param start first entry
 * @param end entry after the last
 * @param s scale of the half-precision basis
 * @param p solver structure
 * @param l level
 * @param threading thread information
 */
extern "C" void cuda_global_inner_product_half_PRECISION( void **Vh, cuda_vector_PRECISION psi,
                                                          complex_PRECISION *result, int n, int start, int end, float s,
                                                          gmres_PRECISION_struct *p, level_struct *l,
                                                          struct Thread *threading ) {
  const int N = end - start;
  const int blocksPerGrid = imin( p->gpu_dotprods_memsize, ( N + threadsPerBlockDP - 1 ) / threadsPerBlockDP );
  cudaStream_t stream = CU_STREAM_PER_THREAD;
  cudaStream_t *const streams = &stream;
  vector_PRECISION *partial_sums = p->gpu_dotprods_partial_sums;
  cuda_vector_PRECISION *dev_partial_sums = p->gpu_dotprods_dev_partial_sums;
  vector_PRECISION global_sums = p->gpu_dotprods_global_sums;
  for ( int i = 0; i < n; i++ )
    _cuda_process_partial_inner_product_half_PRECISION<<<blocksPerGrid, threadsPerBlockDP>>>(
        ( (__half2 const *)Vh[i] ) + start, psi + start, dev_partial_sums[i], N );
  cuda_safe_call( cudaDeviceSynchronize() );
  cuda_vector_PRECISION_copy( partial_sums[0], dev_partial_sums[0], 0, n * p->gpu_dotprods_memsize, l, _D2H, _CUDA_SYNC,
                              0, streams );
  for ( int i = 0; i < n; i++ ) {
    result[i] = 0.0;
    for ( int k = 0; k < blocksPerGrid; k++ ) result[i] += partial_sums[i][k];
    result[i] /= s;
  }
  if ( g.num_processes > 1 ) {
    MPI_Allreduce( result, global_sums, n, MPI_COMPLEX_PRECISION, MPI_SUM,
                   ( l->depth == 0 ) ? g.comm_cart : l->gs_PRECISION.level_comm );
    for ( int i = 0; i < n; i++ ) result[i] = global_sums[i];
  }
}
#endif

/**
 * Global inner products of host vectors on the GPU: the vectors are copied to temporary GPU buffers and
 * cuda_global_inner_product_PRECISION is called (master thread; called by all threads).
 *
 * @param V host vectors
 * @param psi host vector
 * @param result output: the n inner products
 * @param n number of vectors
 * @param start first entry
 * @param end entry after the last
 * @param p solver structure
 * @param l level
 * @param threading thread information
 */
extern "C" void cuda_global_inner_product_PRECISION_vectorwrapper( vector_PRECISION *V, vector_PRECISION psi,
                                                                   complex_PRECISION *result, int n, int start, int end,
                                                                   gmres_PRECISION_struct *p, level_struct *l,
                                                                   struct Thread *threading ) {

  START_MASTER( threading )

  // CUDA stream, only one as only the master thread is in charge of this
  cudaStream_t stream = CU_STREAM_PER_THREAD;
  cudaStream_t *const streams = &stream;

  cuda_vector_PRECISION *V_gpu = NULL;
  cuda_vector_PRECISION psi_gpu = NULL;

  // allocate input GPU vectors
  MALLOC( V_gpu, cuda_vector_PRECISION, n );
  V_gpu[0] = NULL;
  CUDA_MALLOC( V_gpu[0], cu_cmplx_PRECISION, n * end );
  for ( int i = 1; i < n; i++ ) { V_gpu[i] = V_gpu[0] + i * end; }
  CUDA_MALLOC( psi_gpu, cu_cmplx_PRECISION, end );

  // copy input data to GPUs
  for ( int i = 0; i < n; i++ ) {
    cuda_vector_PRECISION_copy( V_gpu[i], V[i], start, end - start, l, _H2D, _CUDA_SYNC, 0, streams );
  }
  cuda_vector_PRECISION_copy( psi_gpu, psi, start, end - start, l, _H2D, _CUDA_SYNC, 0, streams );

  // offload the dot product to the GPUs
  cuda_global_inner_product_PRECISION( V_gpu, psi_gpu, result, n, start, end, p, l, threading );

  // release the allocated buffer data
  CUDA_FREE( psi_gpu, cu_cmplx_PRECISION, end );
  CUDA_FREE( V_gpu[0], cu_cmplx_PRECISION, n * end );
  FREE( V_gpu, cuda_vector_PRECISION, n );

  END_MASTER( threading )
  SYNC_CORES( threading )
}

#endif
