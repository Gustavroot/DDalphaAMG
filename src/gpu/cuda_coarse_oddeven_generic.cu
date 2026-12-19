/**
 * @file
 * Coarse levels (depth > 0, except the coarsest) on the GPU: odd-even operator, coarse operator and odd-even
 * GMRES smoother.
 *
 * The data are copies of the vectorized couplings of the CPU code; the layout and the kernels are described
 * in the comments at the top of the CUDA_OPT section of this file. With -DCUDA_HALF_COARSE_OPERATORS the
 * smoother reads half-precision copies of the couplings and keeps a half-precision Arnoldi basis during the
 * solve phase. With -DCUDA_FINEST_ONLY no coarse operator is copied to the GPU and the coarse levels stay on
 * the CPU.
 */
#include <mpi.h>
#include <cublas_v2.h>
#include <complex>
#include <vector>
#include <algorithm>

extern "C" {

#define IMPORT_FROM_EXTERN_C
#include "main.h"
#undef IMPORT_FROM_EXTERN_C
}

#include <cuda_fp16.h>
#include "cuda_ghost_PRECISION.h"
// blocks of the partial inner products of the half-precision coarse GMRES basis (-DCUDA_HALF_COARSE_OPERATORS)
#define COARSE_HALF_DOT_BLOCKS 64

#ifdef CUDA_OPT

// Odd-even operator of a coarse level (depth > 0) on the GPU.
//
// The data are copies of the ones used by the CPU code with VECTORIZE_COARSE_OPERATOR_PRECISION
// (see coarse_oddeven_setup_PRECISION_set_couplings): per site, D_vectorized holds the four links
// U_mu(x), D_transformed_vectorized the four links of the backward couplings, and clover_vectorized
// the self coupling on the even sites and its inverse on the odd sites. Each one is a dense
// n x n complex matrix (n = l->num_lattice_site_var), stored column by column: the real parts of
// column j at A[2*j*lda + i] and its imaginary parts at A[(2*j+1)*lda + i], i = 0..n-1, with
// lda = n rounded up to a multiple of SIMD_LENGTH_PRECISION (see cgemv and cgenmv in sse_blas_vectorized.h).
//
// The kernels compute each row of a matrix-vector product with one thread: the threads of a site read
// the same entries of the vector and consecutive entries of each column of the matrix (the hopping
// kernel uses one block per site, see cuda_coarse_hopping_kernel_PRECISION).

static constexpr int coarse_oe_block_size = 128;


// With -DCUDA_HALF_COARSE_OPERATORS the coarse odd-even smoother (cuda_coarse_solve_odd_even_PRECISION)
// reads, during the solve phase only, half-precision copies of D_vectorized, D_transformed_vectorized
// and clover_vectorized: same layout, __half instead of float, with one scale per n x n matrix
// (value = scale * stored value, scale = largest |entry| of the matrix). The vectors and all the
// arithmetic stay in single precision. The kernels are templates on the storage type T (float or
// __half); with float storage the scales are not read.

/**
 * Loads a single-precision coupling as PRECISION.
 *
 * @param a pointer to the entry
 * @return the value
 */
__device__ static __forceinline__ PRECISION cuda_coarse_load_PRECISION( const OPERATOR_TYPE_PRECISION *a ) {
  return *a;
}
/**
 * Loads a half-precision coupling as PRECISION.
 *
 * @param a pointer to the entry
 * @return the value
 */
__device__ static __forceinline__ PRECISION cuda_coarse_load_PRECISION( const __half *a ) {
  return __half2float( *a );
}

/**
 * Scale of matrix m: 1 for float storage, scale[m] for __half storage (specialization).
 *
 * @param scale scales of the half-precision matrices (one per n x n matrix)
 * @param m index of the matrix
 * @return the scale
 */
template <typename T>
__device__ static __forceinline__ PRECISION cuda_coarse_scale_PRECISION( const float *scale, size_t m ) {
  return 1;
}
template <> __device__ __forceinline__ PRECISION cuda_coarse_scale_PRECISION<__half>( const float *scale, size_t m ) {
  return scale[m];
}

// columns loaded together by cuda_coarse_vectorized_row_PRECISION
static constexpr int coarse_row_batch = 8;

/**
 * i-th row of A*x, A in the vectorized layout (without the scale of A). The self-coupling and boundary
 * kernels run few threads (one per row), so a column loop that waits for each load is limited by the memory
 * latency: the entries of coarse_row_batch columns are loaded first and then accumulated, in the same order
 * (j = 0..n-1) and with the same operations as one column at a time.
 *
 * @param A matrix in the vectorized layout (column j: real parts at A[2*j*lda+i], imaginary parts at
 *          A[(2*j+1)*lda+i])
 * @param lda leading dimension of the vectorized layout (n rounded up to a multiple of
 *            SIMD_LENGTH_PRECISION)
 * @param x input vector
 * @param n number of columns
 * @param i row
 * @return the i-th entry of A x
 */
template <typename T>
__device__ static __forceinline__ cu_cmplx_PRECISION cuda_coarse_vectorized_row_PRECISION( const T *A, int lda,
                                                                                           const cu_cmplx_PRECISION *x,
                                                                                           int n, int i ) {
  PRECISION re = 0, im = 0;
  int j = 0;
  for ( ; j + coarse_row_batch <= n; j += coarse_row_batch ) {
    PRECISION a_re[coarse_row_batch], a_im[coarse_row_batch];
    cu_cmplx_PRECISION xj[coarse_row_batch];
#pragma unroll
    for ( int q = 0; q < coarse_row_batch; q++ ) {
      a_re[q] = cuda_coarse_load_PRECISION( A + 2 * ( j + q ) * lda + i );
      a_im[q] = cuda_coarse_load_PRECISION( A + ( 2 * ( j + q ) + 1 ) * lda + i );
      xj[q] = x[j + q];
    }
#pragma unroll
    for ( int q = 0; q < coarse_row_batch; q++ ) {
      re += a_re[q] * xj[q].x - a_im[q] * xj[q].y;
      im += a_re[q] * xj[q].y + a_im[q] * xj[q].x;
    }
  }
  for ( ; j < n; j++ ) {
    PRECISION a_re = cuda_coarse_load_PRECISION( A + 2 * j * lda + i ),
              a_im = cuda_coarse_load_PRECISION( A + ( 2 * j + 1 ) * lda + i );
    cu_cmplx_PRECISION xj = x[j];
    re += a_re * xj.x - a_im * xj.y;
    im += a_re * xj.y + a_im * xj.x;
  }
  return make_cu_cmplx_PRECISION( re, im );
}


/**
 * y_s = A_s x_s on the sites s = start..start+num_sites-1 (as coarse_self_couplings_PRECISION_vectorized)
 *
 * @param y output vector
 * @param x input vector
 * @param clover self couplings (clover_vectorized or its half-precision copy)
 * @param scale scales of the half-precision matrices (one per n x n matrix)
 * @param start first site
 * @param num_sites number of sites
 * @param n number of rows (l->num_lattice_site_var)
 * @param lda leading dimension of the vectorized layout (n rounded up to a multiple of
 *            SIMD_LENGTH_PRECISION)
 */
template <typename T>
__global__ void cuda_coarse_self_couplings_kernel_PRECISION( cu_cmplx_PRECISION *y, const cu_cmplx_PRECISION *x,
                                                             const T *clover, const float *scale, int start,
                                                             int num_sites, int n, int lda ) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if ( idx >= num_sites * n ) return;
  int s = start + idx / n, i = idx % n;
  cu_cmplx_PRECISION v =
      cuda_coarse_vectorized_row_PRECISION( clover + (size_t)s * 2 * n * lda, lda, x + (size_t)s * n, n, i );
  PRECISION f = cuda_coarse_scale_PRECISION<T>( scale, s );
  y[s * n + i] = make_cu_cmplx_PRECISION( f * v.x, f * v.y );
}


/**
 * backward couplings of the sites start..start+num_sites-1 whose forward neighbor is a ghost site:
 * out_{x+mu} += factor * Dt_mu(x) in_x (first part of coarse_pn_hopping_term_PRECISION_vectorized)
 *
 * @param out output vector (GPU)
 * @param in input vector (GPU)
 * @param Dt backward couplings (D_transformed_vectorized or its half-precision copy)
 * @param Dt_scale scales of Dt (half precision only)
 * @param fw forward neighbor table on the GPU (5 entries per site: the site and its 4 forward neighbors)
 * @param start first site
 * @param num_sites number of sites
 * @param num_inner_sites number of inner sites (higher indices are ghost sites)
 * @param n number of rows (l->num_lattice_site_var)
 * @param lda leading dimension of the vectorized layout (n rounded up to a multiple of
 *            SIMD_LENGTH_PRECISION)
 * @param factor factor of the hopping term (-1 or +1)
 */
template <typename T>
__global__ void cuda_coarse_hopping_boundary_kernel_PRECISION( cu_cmplx_PRECISION *out, const cu_cmplx_PRECISION *in,
                                                               const T *Dt, const float *Dt_scale, const int *fw,
                                                               int start, int num_sites, int num_inner_sites, int n,
                                                               int lda, PRECISION factor ) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if ( idx >= num_sites * 4 * n ) return;
  int k = start + idx / ( 4 * n ), mu = ( idx / n ) % 4, i = idx % n;
  int nb = fw[5 * k + 1 + mu];
  if ( nb < num_inner_sites ) return;
  int s = fw[5 * k];
  size_t link_offset = (size_t)2 * n * lda;
  cu_cmplx_PRECISION v =
      cuda_coarse_vectorized_row_PRECISION( Dt + ( 4 * (size_t)s + mu ) * link_offset, lda, in + (size_t)s * n, n, i );
  PRECISION f = factor * cuda_coarse_scale_PRECISION<T>( Dt_scale, 4 * (size_t)s + mu );
  cu_cmplx_PRECISION *o = out + (size_t)nb * n + i;
  o->x += f * v.x;
  o->y += f * v.y;
}


// R consecutive entries of a column of A (vectorized layout) starting at A[k], converted to PRECISION:
// one 8-byte load for float with R = 2 and for __half with R = 4 (k a multiple of R)
template <typename T, int R> struct cuda_coarse_load_rows_PRECISION {
  __device__ static __forceinline__ void load( const T *A, size_t k, PRECISION *v ) {
#pragma unroll
    for ( int r = 0; r < R; r++ ) v[r] = cuda_coarse_load_PRECISION( A + k + r );
  }
};
template <> struct cuda_coarse_load_rows_PRECISION<float, 2> {
  __device__ static __forceinline__ void load( const float *A, size_t k, PRECISION *v ) {
    float2 a = *reinterpret_cast<const float2 *>( A + k );
    v[0] = a.x;
    v[1] = a.y;
  }
};
template <> struct cuda_coarse_load_rows_PRECISION<__half, 4> {
  __device__ static __forceinline__ void load( const __half *A, size_t k, PRECISION *v ) {
    uint2 u = *reinterpret_cast<const uint2 *>( A + k );
    float2 a = __half22float2( *reinterpret_cast<const __half2 *>( &u.x ) ),
           b = __half22float2( *reinterpret_cast<const __half2 *>( &u.y ) );
    v[0] = a.x;
    v[1] = a.y;
    v[2] = b.x;
    v[3] = b.y;
  }
};

/**
 * rows i0..i0+R-1 of A*x restricted to the columns j0..j1-1, A in the vectorized layout (without the scale
 * of A)
 *
 * @param A matrix in the vectorized layout (column j: real parts at A[2*j*lda+i], imaginary parts at
 *          A[(2*j+1)*lda+i])
 * @param lda leading dimension of the vectorized layout (n rounded up to a multiple of
 *            SIMD_LENGTH_PRECISION)
 * @param x input vector
 * @param j0 first column
 * @param j1 column after the last
 * @param i0 first row
 * @param re real parts of the R rows (output)
 * @param im imaginary parts of the R rows (output)
 */
template <typename T, int R>
__device__ static __forceinline__ void
cuda_coarse_vectorized_rows_PRECISION( const T *A, int lda, const cu_cmplx_PRECISION *x, int j0, int j1, int i0,
                                       PRECISION *re, PRECISION *im ) {
#pragma unroll
  for ( int r = 0; r < R; r++ ) {
    re[r] = 0;
    im[r] = 0;
  }
#pragma unroll 4
  for ( int j = j0; j < j1; j++ ) {
    PRECISION a_re[R], a_im[R];
    cuda_coarse_load_rows_PRECISION<T, R>::load( A, (size_t)2 * j * lda + i0, a_re );
    cuda_coarse_load_rows_PRECISION<T, R>::load( A, (size_t)( 2 * j + 1 ) * lda + i0, a_im );
    cu_cmplx_PRECISION xj = x[j];
#pragma unroll
    for ( int r = 0; r < R; r++ ) {
      re[r] += a_re[r] * xj.x - a_im[r] * xj.y;
      im[r] += a_re[r] * xj.y + a_im[r] * xj.x;
    }
  }
}


/**
 * out_x += factor * ( sum_mu Dt_mu(x-mu) in_{x-mu} [x-mu inner site] + sum_mu D_mu(x) in_{x+mu} ) on the
 * sites start..start+num_sites-1 (second part of coarse_pn_hopping_term_PRECISION_vectorized). One block per
 * site. The work of the site, 8 links x n rows x n columns, is spread over the threads of the block: each
 * thread computes R consecutive rows of one link (one 8-byte load per column) over one of K chunks of the
 * columns; the 8*K partial rows are summed in shared memory in a fixed order. The kernel is limited by the
 * number of loads in flight rather than by the bytes read, so the best (R, K) depends on the storage type
 * (cuda_coarse_hopping_launch_PRECISION).
 *
 * @param out output vector (GPU)
 * @param in input vector (GPU)
 * @param D forward couplings (D_vectorized or its half-precision copy)
 * @param Dt backward couplings (D_transformed_vectorized or its half-precision copy)
 * @param D_scale scales of D (half precision only)
 * @param Dt_scale scales of Dt (half precision only)
 * @param fw forward neighbor table on the GPU (5 entries per site: the site and its 4 forward neighbors)
 * @param bw backward neighbor table on the GPU (5 entries per site)
 * @param start first site
 * @param num_sites number of sites
 * @param num_inner_sites number of inner sites (higher indices are ghost sites)
 * @param n number of rows (l->num_lattice_site_var)
 * @param lda leading dimension of the vectorized layout (n rounded up to a multiple of
 *            SIMD_LENGTH_PRECISION)
 * @param factor factor of the hopping term (-1 or +1)
 */
template <typename T, int R, int K>
__global__ void cuda_coarse_hopping_kernel_PRECISION( cu_cmplx_PRECISION *out, const cu_cmplx_PRECISION *in, const T *D,
                                                      const T *Dt, const float *D_scale, const float *Dt_scale,
                                                      const int *fw, const int *bw, int start, int num_sites,
                                                      int num_inner_sites, int n, int lda, PRECISION factor ) {
  extern __shared__ unsigned char cuda_coarse_hopping_smem_PRECISION[];
  cu_cmplx_PRECISION *part = (cu_cmplx_PRECISION *)cuda_coarse_hopping_smem_PRECISION; // 8*K*n entries
  int k = start + blockIdx.x;
  int s = fw[5 * k];
  int ng = n / R, nk = ( n + K - 1 ) / K;
  size_t link_offset = (size_t)2 * n * lda;
  for ( int t = threadIdx.x; t < 8 * K * ng; t += blockDim.x ) {
    int ig = t % ng, kc = ( t / ng ) % K, term = t / ( ng * K ), i0 = ig * R, mu = term % 4;
    int j0 = kc * nk, j1 = min( n, j0 + nk );
    PRECISION re[R], im[R], f = 0;
#pragma unroll
    for ( int r = 0; r < R; r++ ) {
      re[r] = 0;
      im[r] = 0;
    }
    if ( term < 4 ) {
      // backward coupling from the inner site x-mu (the terms from ghost sites are added by
      // cuda_ghost_wait_PRECISION)
      int b = bw[5 * k + 1 + mu];
      if ( b < num_inner_sites ) {
        cuda_coarse_vectorized_rows_PRECISION<T, R>( Dt + ( 4 * (size_t)b + mu ) * link_offset, lda, in + (size_t)b * n,
                                                     j0, j1, i0, re, im );
        f = cuda_coarse_scale_PRECISION<T>( Dt_scale, 4 * (size_t)b + mu );
      }
    } else {
      cuda_coarse_vectorized_rows_PRECISION<T, R>( D + ( 4 * (size_t)s + mu ) * link_offset, lda,
                                                   in + (size_t)fw[5 * k + 1 + mu] * n, j0, j1, i0, re, im );
      f = cuda_coarse_scale_PRECISION<T>( D_scale, 4 * (size_t)s + mu );
    }
#pragma unroll
    for ( int r = 0; r < R; r++ )
      part[( term * K + kc ) * n + i0 + r] = make_cu_cmplx_PRECISION( f * re[r], f * im[r] );
  }
  __syncthreads();
  for ( int i = threadIdx.x; i < n; i += blockDim.x ) {
    PRECISION re = 0, im = 0;
    for ( int q = 0; q < 8 * K; q++ ) {
      re += part[q * n + i].x;
      im += part[q * n + i].y;
    }
    cu_cmplx_PRECISION *o = out + (size_t)s * n + i;
    o->x += factor * re;
    o->y += factor * im;
  }
}


/**
 * half-precision copy of num_mat n x n matrices in the vectorized layout (one block per matrix): scale[m] =
 * largest |entry| of matrix m (1 if it is zero), dst = src/scale[m]
 *
 * @param dst half-precision output
 * @param scale scales of the half-precision matrices (one per n x n matrix)
 * @param src single-precision input
 * @param mat_size number of entries of one matrix (2*n*lda)
 */
__global__ void cuda_coarse_to_half_kernel_PRECISION( __half *dst, float *scale, const OPERATOR_TYPE_PRECISION *src,
                                                      size_t mat_size ) {
  __shared__ float red[256];
  const OPERATOR_TYPE_PRECISION *a = src + blockIdx.x * mat_size;
  __half *d = dst + blockIdx.x * mat_size;
  float m = 0;
  for ( size_t t = threadIdx.x; t < mat_size; t += blockDim.x ) m = fmaxf( m, fabsf( (float)a[t] ) );
  red[threadIdx.x] = m;
  __syncthreads();
  for ( int w = blockDim.x / 2; w > 0; w /= 2 ) {
    if ( threadIdx.x < w ) red[threadIdx.x] = fmaxf( red[threadIdx.x], red[threadIdx.x + w] );
    __syncthreads();
  }
  float sc = red[0] > 0 ? red[0] : 1.0f;
  if ( threadIdx.x == 0 ) scale[blockIdx.x] = sc;
  for ( size_t t = threadIdx.x; t < mat_size; t += blockDim.x ) d[t] = __float2half_rn( (float)a[t] / sc );
}


/**
 * Leading dimension of the vectorized coarse couplings: l->num_lattice_site_var rounded up to a multiple of
 * SIMD_LENGTH_PRECISION.
 *
 * @param l level
 * @return the leading dimension
 */
static inline int cuda_coarse_oddeven_lda_PRECISION( level_struct *l ) {
#ifdef VECTORIZE_COARSE_OPERATOR_PRECISION
  return SIMD_LENGTH_PRECISION * ( ( l->num_lattice_site_var + SIMD_LENGTH_PRECISION - 1 ) / SIMD_LENGTH_PRECISION );
#else
  return l->num_lattice_site_var;
#endif
}


/**
 * Number of blocks of coarse_oe_block_size threads for num_threads threads.
 *
 * @param num_threads number of threads needed
 * @return number of blocks
 */
static inline unsigned int cuda_coarse_oddeven_grid_PRECISION( size_t num_threads ) {
  return (unsigned int)( ( num_threads + coarse_oe_block_size - 1 ) / coarse_oe_block_size );
}


/**
 * launch of cuda_coarse_hopping_kernel_PRECISION on the sites start..start+num_sites-1. (R, K) timed at
 * depth 1 of 64x32^3 on GH200 (us per call, one parity): float (1,1) 120, (2,1) 89, (4,1) 126, (4,2) 98;
 * __half (1,1) 132, (2,1) 81, (4,1) 104, (4,2) 67, (4,4) 72. Without the alignment of the vector loads (n or
 * lda not a multiple of R) one row per thread.
 *
 * @param out output vector (GPU)
 * @param in input vector (GPU)
 * @param D forward couplings (D_vectorized or its half-precision copy)
 * @param Dt backward couplings (D_transformed_vectorized or its half-precision copy)
 * @param D_scale scales of D (half precision only)
 * @param Dt_scale scales of Dt (half precision only)
 * @param op operator
 * @param start first site
 * @param num_sites number of sites
 * @param l level
 * @param factor factor of the hopping term (-1 or +1)
 */
template <typename T, int R, int K>
static void cuda_coarse_hopping_launch_PRECISION( cu_cmplx_PRECISION *out, const cu_cmplx_PRECISION *in, const T *D,
                                                  const T *Dt, const float *D_scale, const float *Dt_scale,
                                                  operator_PRECISION_struct *op, int start, int num_sites,
                                                  level_struct *l, PRECISION factor ) {
  int n = l->num_lattice_site_var, lda = cuda_coarse_oddeven_lda_PRECISION( l );
  if ( n % R != 0 || lda % R != 0 ) {
    cuda_coarse_hopping_launch_PRECISION<T, 1, 1>( out, in, D, Dt, D_scale, Dt_scale, op, start, num_sites, l, factor );
    return;
  }
  int threads = 32 * ( ( 8 * K * ( n / R ) + 31 ) / 32 );
  if ( threads > 1024 ) threads = 1024;
  cuda_coarse_hopping_kernel_PRECISION<T, R, K>
      <<<num_sites, threads, (size_t)8 * K * n * sizeof( cu_cmplx_PRECISION )>>>(
          out, in, D, Dt, D_scale, Dt_scale, op->neighbor_fw_gpu, op->neighbor_bw_gpu, start, num_sites,
          l->num_inner_lattice_sites, n, lda, factor );
}


/**
 * Frees the half-precision copies of the couplings of op (-DCUDA_HALF_COARSE_OPERATORS) and marks them
 * invalid.
 *
 * @param op operator
 * @param l level
 */
static void cuda_coarse_half_PRECISION_free( operator_PRECISION_struct *op, level_struct *l ) {
  size_t n = l->num_inner_lattice_sites,
         offset_v = (size_t)2 * l->num_lattice_site_var * cuda_coarse_oddeven_lda_PRECISION( l );
  if ( op->coarse_half_D_gpu != NULL ) {
    CUDA_FREE( op->coarse_half_D_gpu, __half, 4 * offset_v * n );
    CUDA_FREE( op->coarse_half_Dt_gpu, __half, 4 * offset_v * n );
    CUDA_FREE( op->coarse_half_clover_gpu, __half, offset_v * n );
    CUDA_FREE( op->coarse_half_D_scale_gpu, float, 4 * n );
    CUDA_FREE( op->coarse_half_Dt_scale_gpu, float, 4 * n );
    CUDA_FREE( op->coarse_half_clover_scale_gpu, float, n );
  }
  op->coarse_half_valid = 0;
}

/**
 * Tells whether the couplings of op are to be read from their half-precision copies: only with
 * -DCUDA_HALF_COARSE_OPERATORS, in single precision, inside the coarse odd-even smoother
 * (g.cuda_half_coarse_smoother) during the solve phase (g.cuda_half_solve). The copies are built here at the
 * first use after an update of the float couplings (cuda_coarse_operator_PRECISION_op_to_gpu).
 *
 * @param op operator
 * @param l level
 * @return 1 if the half-precision copies are used, 0 otherwise
 */
static int cuda_coarse_half_PRECISION( operator_PRECISION_struct *op, level_struct *l ) {
#ifdef CUDA_HALF_COARSE_OPERATORS
  if ( sizeof( OPERATOR_TYPE_PRECISION ) != sizeof( float ) || !g.cuda_half_solve || !g.cuda_half_coarse_smoother )
    return 0;
  if ( op->coarse_half_valid ) return 1;
  size_t n = l->num_inner_lattice_sites,
         offset_v = (size_t)2 * l->num_lattice_site_var * cuda_coarse_oddeven_lda_PRECISION( l );
  if ( op->coarse_half_D_gpu == NULL ) {
    CUDA_MALLOC( op->coarse_half_D_gpu, __half, 4 * offset_v * n );
    CUDA_MALLOC( op->coarse_half_Dt_gpu, __half, 4 * offset_v * n );
    CUDA_MALLOC( op->coarse_half_clover_gpu, __half, offset_v * n );
    CUDA_MALLOC( op->coarse_half_D_scale_gpu, float, 4 * n );
    CUDA_MALLOC( op->coarse_half_Dt_scale_gpu, float, 4 * n );
    CUDA_MALLOC( op->coarse_half_clover_scale_gpu, float, n );
  }
  cuda_coarse_to_half_kernel_PRECISION<<<4 * n, 256>>>( (__half *)op->coarse_half_D_gpu, op->coarse_half_D_scale_gpu,
                                                        op->D_vectorized_gpu, offset_v );
  cuda_coarse_to_half_kernel_PRECISION<<<4 * n, 256>>>( (__half *)op->coarse_half_Dt_gpu, op->coarse_half_Dt_scale_gpu,
                                                        op->D_transformed_vectorized_gpu, offset_v );
  cuda_coarse_to_half_kernel_PRECISION<<<n, 256>>>(
      (__half *)op->coarse_half_clover_gpu, op->coarse_half_clover_scale_gpu, op->clover_vectorized_gpu, offset_v );
  cuda_safe_call( cudaGetLastError() );
  op->coarse_half_valid = 1;
  return 1;
#else
  return 0;
#endif
}


/**
 * Tells whether a coarse operator has a GPU copy (depth > 0, not the coarsest level, allocated by
 * cuda_coarse_operator_PRECISION_alloc).
 *
 * @param op operator
 * @param l level
 * @return 1 if on the GPU
 */
extern "C" int cuda_coarse_operator_on_gpu_PRECISION( operator_PRECISION_struct *op, level_struct *l ) {
#ifdef VECTORIZE_COARSE_OPERATOR_PRECISION
  return ( l->depth > 0 && l->level > 0 && op->D_vectorized_gpu != NULL );
#else
  return 0;
#endif
}


/**
 * Tells whether the odd-even operator of a coarse level is on the GPU.
 *
 * @param l level
 * @return 1 if on the GPU
 */
extern "C" int cuda_coarse_oddeven_on_gpu_PRECISION( level_struct *l ) {
  return cuda_coarse_operator_on_gpu_PRECISION( &( l->oe_op_PRECISION ), l );
}


/**
 * Allocates the GPU copy of a coarse operator in the vectorized layout (l->oe_op_PRECISION or
 * l->s_PRECISION.op): couplings of the inner sites, neighbor tables, ghost exchange as in op->c, four
 * vectors. Nothing on the finest and on the coarsest level, with -DRICHARDSON_SMOOTHER (the GPU code has
 * only the GMRES smoother) or with -DCUDA_FINEST_ONLY.
 *
 * @param op operator
 * @param l level
 */
extern "C" void cuda_coarse_operator_PRECISION_alloc( operator_PRECISION_struct *op, level_struct *l ) {
#ifdef VECTORIZE_COARSE_OPERATOR_PRECISION
  if ( l->depth == 0 || l->level == 0 ) return;
#ifdef RICHARDSON_SMOOTHER
  // with the Richardson smoother the coarse levels stay on the CPU: their GPU code has only the
  // GMRES smoother, while the CPU code uses Richardson at all depths (use_richardson, vcycle)
  return;
#endif
#ifdef CUDA_FINEST_ONLY
  // -DCUDA_FINEST_ONLY: only the finest level on the GPU, the coarse levels stay on the CPU
  // (no GPU copy of their operators, so cuda_coarse_*_on_gpu_PRECISION return 0)
  return;
#endif

  int n = l->num_inner_lattice_sites, lda = cuda_coarse_oddeven_lda_PRECISION( l );
  size_t offset_v = (size_t)2 * l->num_lattice_site_var * lda;

  CUDA_MALLOC( op->D_vectorized_gpu, OPERATOR_TYPE_PRECISION, 4 * offset_v * n );
  CUDA_MALLOC( op->D_transformed_vectorized_gpu, OPERATOR_TYPE_PRECISION, 4 * offset_v * n );
  CUDA_MALLOC( op->clover_vectorized_gpu, OPERATOR_TYPE_PRECISION, offset_v * n );
  CUDA_MALLOC( op->neighbor_fw_gpu, int, 5 * n );
  CUDA_MALLOC( op->neighbor_bw_gpu, int, 5 * n );
  CUDA_MALLOC( op->coarse_in_gpu, cu_cmplx_PRECISION, l->vector_size );
  CUDA_MALLOC( op->coarse_out_gpu, cu_cmplx_PRECISION, l->vector_size );
  CUDA_MALLOC( op->buffer_gpu[0], cu_cmplx_PRECISION, l->vector_size );
  CUDA_MALLOC( op->buffer_gpu[1], cu_cmplx_PRECISION, l->vector_size );

  // neighbor tables (fixed)
  cuda_safe_call(
      cudaMemcpy( op->neighbor_fw_gpu, op->neighbor_table, 5 * n * sizeof( int ), cudaMemcpyHostToDevice ) );
  cuda_safe_call(
      cudaMemcpy( op->neighbor_bw_gpu, op->backward_neighbor_table, 5 * n * sizeof( int ), cudaMemcpyHostToDevice ) );

  // communication: same ghost layout as op->c
  cuda_ghost_alloc_PRECISION( 0, &( op->cuda_c ), l );
  for ( int i = 0; i < 8; i++ ) {
    op->cuda_c.comm_start[i] = op->c.comm_start[i];
    op->cuda_c.num_boundary_sites[i] = op->c.num_boundary_sites[i];
    op->cuda_c.num_even_boundary_sites[i] = op->c.num_even_boundary_sites[i];
    op->cuda_c.num_odd_boundary_sites[i] = op->c.num_odd_boundary_sites[i];
  }
  op->cuda_c.comm = op->c.comm;
  for ( int mu = 0; mu < 4; mu++ ) {
    int bs = 1;
    for ( int nu = 0; nu < 4; nu++ )
      if ( nu != mu ) bs *= l->local_lattice[nu];
    CUDA_MALLOC( op->cuda_c.boundary_table_gpu[2 * mu], int, bs );
    cuda_safe_call( cudaMemcpy( op->cuda_c.boundary_table_gpu[2 * mu], op->c.boundary_table[2 * mu], bs * sizeof( int ),
                                cudaMemcpyHostToDevice ) );
    if ( op->c.boundary_table[2 * mu + 1] == op->c.boundary_table[2 * mu] ) {
      // same table in both directions (odd-even operator)
      op->cuda_c.boundary_table_gpu[2 * mu + 1] = op->cuda_c.boundary_table_gpu[2 * mu];
    } else {
      CUDA_MALLOC( op->cuda_c.boundary_table_gpu[2 * mu + 1], int, bs );
      cuda_safe_call( cudaMemcpy( op->cuda_c.boundary_table_gpu[2 * mu + 1], op->c.boundary_table[2 * mu + 1],
                                  bs * sizeof( int ), cudaMemcpyHostToDevice ) );
    }
  }

  cuda_coarse_operator_PRECISION_op_to_gpu( op, l );
#endif
}


/**
 * Copies the couplings of a coarse operator to its GPU copy (after each setup or update of the couplings)
 * and invalidates the half-precision copies.
 *
 * @param op operator
 * @param l level
 */
extern "C" void cuda_coarse_operator_PRECISION_op_to_gpu( operator_PRECISION_struct *op, level_struct *l ) {
#ifdef VECTORIZE_COARSE_OPERATOR_PRECISION
  if ( op->D_vectorized_gpu == NULL ) return;

  int n = l->num_inner_lattice_sites, lda = cuda_coarse_oddeven_lda_PRECISION( l );
  size_t offset_v = (size_t)2 * l->num_lattice_site_var * lda;

  cuda_safe_call( cudaMemcpy( op->D_vectorized_gpu, op->D_vectorized,
                              4 * offset_v * n * sizeof( OPERATOR_TYPE_PRECISION ), cudaMemcpyHostToDevice ) );
  cuda_safe_call( cudaMemcpy( op->D_transformed_vectorized_gpu, op->D_transformed_vectorized,
                              4 * offset_v * n * sizeof( OPERATOR_TYPE_PRECISION ), cudaMemcpyHostToDevice ) );
  cuda_safe_call( cudaMemcpy( op->clover_vectorized_gpu, op->clover_vectorized,
                              offset_v * n * sizeof( OPERATOR_TYPE_PRECISION ), cudaMemcpyHostToDevice ) );
  op->coarse_half_valid = 0; // the half-precision copies are rebuilt at their next use
#endif
}


/**
 * Frees the GPU copy of a coarse operator allocated by cuda_coarse_operator_PRECISION_alloc (nothing
 * otherwise).
 *
 * @param op operator
 * @param l level
 */
extern "C" void cuda_coarse_operator_PRECISION_free( operator_PRECISION_struct *op, level_struct *l ) {
#ifdef VECTORIZE_COARSE_OPERATOR_PRECISION
  // only the operators allocated by cuda_coarse_operator_PRECISION_alloc
  if ( l->depth == 0 || l->level == 0 || op->D_vectorized_gpu == NULL ) return;

  int n = l->num_inner_lattice_sites, lda = cuda_coarse_oddeven_lda_PRECISION( l );
  size_t offset_v = (size_t)2 * l->num_lattice_site_var * lda;

  CUDA_FREE( op->D_vectorized_gpu, OPERATOR_TYPE_PRECISION, 4 * offset_v * n );
  CUDA_FREE( op->D_transformed_vectorized_gpu, OPERATOR_TYPE_PRECISION, 4 * offset_v * n );
  CUDA_FREE( op->clover_vectorized_gpu, OPERATOR_TYPE_PRECISION, offset_v * n );
  CUDA_FREE( op->neighbor_fw_gpu, int, 5 * n );
  CUDA_FREE( op->neighbor_bw_gpu, int, 5 * n );
  CUDA_FREE( op->coarse_in_gpu, cu_cmplx_PRECISION, l->vector_size );
  CUDA_FREE( op->coarse_out_gpu, cu_cmplx_PRECISION, l->vector_size );
  CUDA_FREE( op->buffer_gpu[0], cu_cmplx_PRECISION, l->vector_size );
  CUDA_FREE( op->buffer_gpu[1], cu_cmplx_PRECISION, l->vector_size );
  cuda_coarse_half_PRECISION_free( op, l );
  if ( op->gmres_V_gpu != NULL ) {
    CUDA_FREE( op->gmres_V_gpu, cu_cmplx_PRECISION, (size_t)op->gmres_V_cols * l->vector_size );
    CUDA_FREE( op->gmres_h_gpu, cu_cmplx_PRECISION, op->gmres_V_cols );
#ifdef CUDA_HALF_COARSE_OPERATORS
    if ( op->gmres_Vh_gpu != NULL ) {
      CUDA_FREE( op->gmres_Vh_gpu, unsigned int, (size_t)op->gmres_V_cols * l->vector_size );
      CUDA_FREE( op->gmres_part_gpu, cu_cmplx_PRECISION, (size_t)op->gmres_V_cols * COARSE_HALF_DOT_BLOCKS );
      op->gmres_Vh_gpu = NULL;
    }
#endif
    op->gmres_V_cols = 0;
  }
  if ( op->gmres_b_gpu != NULL ) {
    CUDA_FREE( op->gmres_b_gpu, cu_cmplx_PRECISION, l->vector_size );
    CUDA_FREE( op->gmres_x_gpu, cu_cmplx_PRECISION, l->vector_size );
    CUDA_FREE( op->gmres_r_gpu, cu_cmplx_PRECISION, l->vector_size );
  }

  cuda_ghost_free_PRECISION( &( op->cuda_c ), l );
  for ( int mu = 0; mu < 4; mu++ ) {
    int bs = 1;
    for ( int nu = 0; nu < 4; nu++ )
      if ( nu != mu ) bs *= l->local_lattice[nu];
    if ( op->cuda_c.boundary_table_gpu[2 * mu + 1] != op->cuda_c.boundary_table_gpu[2 * mu] )
      CUDA_FREE( op->cuda_c.boundary_table_gpu[2 * mu + 1], int, bs );
    op->cuda_c.boundary_table_gpu[2 * mu + 1] = NULL;
    CUDA_FREE( op->cuda_c.boundary_table_gpu[2 * mu], int, bs );
  }
#endif
}


/**
 * Allocates the GPU copy of the odd-even operator of a coarse level.
 *
 * @param l level
 */
extern "C" void cuda_coarse_oddeven_PRECISION_alloc( level_struct *l ) {
  cuda_coarse_operator_PRECISION_alloc( &( l->oe_op_PRECISION ), l );
}


/**
 * Copies the couplings of the odd-even operator of a coarse level to the GPU.
 *
 * @param l level
 */
extern "C" void cuda_coarse_oddeven_PRECISION_op_to_gpu( level_struct *l ) {
  cuda_coarse_operator_PRECISION_op_to_gpu( &( l->oe_op_PRECISION ), l );
}


/**
 * Frees the GPU copy of the odd-even operator of a coarse level.
 *
 * @param l level
 */
extern "C" void cuda_coarse_oddeven_PRECISION_free( level_struct *l ) {
  cuda_coarse_operator_PRECISION_free( &( l->oe_op_PRECISION ), l );
}


/**
 * y = A x on the sites start..end-1, with A = clover_vectorized: the self coupling on the even sites
 * (coarse_diag_ee_PRECISION) and its inverse on the odd sites (coarse_diag_oo_inv_PRECISION)
 *
 * @param y output vector
 * @param x input vector
 * @param start first site
 * @param end site after the last
 * @param op operator
 * @param l level
 */
extern "C" void cuda_coarse_self_couplings_PRECISION( cuda_vector_PRECISION y, cuda_vector_PRECISION x, int start,
                                                      int end, operator_PRECISION_struct *op, level_struct *l ) {
  int n = l->num_lattice_site_var, num_sites = end - start;
  if ( num_sites <= 0 ) return;
  if ( cuda_coarse_half_PRECISION( op, l ) ) {
    cuda_coarse_self_couplings_kernel_PRECISION<__half>
        <<<cuda_coarse_oddeven_grid_PRECISION( (size_t)num_sites * n ), coarse_oe_block_size>>>(
            y, x, (const __half *)op->coarse_half_clover_gpu, op->coarse_half_clover_scale_gpu, start, num_sites, n,
            cuda_coarse_oddeven_lda_PRECISION( l ) );
  } else {
    cuda_coarse_self_couplings_kernel_PRECISION<OPERATOR_TYPE_PRECISION>
        <<<cuda_coarse_oddeven_grid_PRECISION( (size_t)num_sites * n ), coarse_oe_block_size>>>(
            y, x, op->clover_vectorized_gpu, NULL, start, num_sites, n, cuda_coarse_oddeven_lda_PRECISION( l ) );
  }
  // no synchronization: the next kernels, copies and cuBLAS calls are ordered on the same (default)
  // stream, and the ghost exchange synchronizes before handing GPU buffers to MPI
  cuda_safe_call( cudaGetLastError() );
}


/**
 * as coarse_pn_hopping_term_PRECISION_vectorized: sign = +1 is coarse_hopping_term_PRECISION (out -= hopping
 * term), sign = -1 is coarse_n_hopping_term_PRECISION (out += hopping term); amount = _EVEN_SITES or
 * _ODD_SITES are the sites of out that are computed (odd-even operator), _FULL_SYSTEM all the sites
 * (coarse_hopping_term_PRECISION( ..., _FULL_SYSTEM, ... ), any operator)
 *
 * @param out output vector (GPU)
 * @param in input vector (GPU)
 * @param op operator
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param sign sign of the term (+1 or -1)
 * @param l level
 */
extern "C" void cuda_coarse_pn_hopping_term_PRECISION( cuda_vector_PRECISION out, cuda_vector_PRECISION in,
                                                       operator_PRECISION_struct *op, const int amount, int sign,
                                                       level_struct *l ) {
  int n = l->num_lattice_site_var, lda = cuda_coarse_oddeven_lda_PRECISION( l ),
      num_inner_sites = l->num_inner_lattice_sites, start, num_sites, plus_dir_param = _FULL_SYSTEM,
      minus_dir_param = _FULL_SYSTEM;
  PRECISION factor = ( sign == +1 ) ? -1.0 : 1.0;
  int comm = ( l->num_processes > 1 && op->c.comm );
  int half = cuda_coarse_half_PRECISION( op, l );

  if ( amount == _EVEN_SITES ) {
    minus_dir_param = _ODD_SITES;
    plus_dir_param = _EVEN_SITES;
  } else if ( amount == _ODD_SITES ) {
    minus_dir_param = _EVEN_SITES;
    plus_dir_param = _ODD_SITES;
  }

  if ( comm ) {
    // ghost sites of out = 0 (ordered on the default stream before the boundary kernel)
    cuda_safe_call( cudaMemsetAsync( out + l->inner_vector_size, 0,
                                     ( l->vector_size - l->inner_vector_size ) * sizeof( cu_cmplx_PRECISION ) ) );
    // boundary sites of in packed for the four directions (one kernel); sent after the synchronization below
    cuda_ghost_pack_dirs_PRECISION( in, &( op->cuda_c ), minus_dir_param, l );

    // backward couplings into the forward ghost sites of out, from the sites of the other parity
    if ( amount == _EVEN_SITES ) {
      start = op->num_even_sites;
      num_sites = op->num_odd_sites;
    } else if ( amount == _ODD_SITES ) {
      start = 0;
      num_sites = op->num_even_sites;
    } else {
      start = 0;
      num_sites = num_inner_sites;
    }
    if ( num_sites > 0 ) {
      const unsigned int grid = cuda_coarse_oddeven_grid_PRECISION( (size_t)num_sites * 4 * n );
      if ( half )
        cuda_coarse_hopping_boundary_kernel_PRECISION<__half><<<grid, coarse_oe_block_size>>>(
            out, in, (const __half *)op->coarse_half_Dt_gpu, op->coarse_half_Dt_scale_gpu, op->neighbor_fw_gpu, start,
            num_sites, num_inner_sites, n, lda, factor );
      else
        cuda_coarse_hopping_boundary_kernel_PRECISION<OPERATOR_TYPE_PRECISION>
            <<<grid, coarse_oe_block_size>>>( out, in, op->D_transformed_vectorized_gpu, NULL, op->neighbor_fw_gpu,
                                              start, num_sites, num_inner_sites, n, lda, factor );
      cuda_safe_call( cudaGetLastError() );
    }
    // one synchronization for the packed boundary sites of in and the ghost sites of out, which are
    // then sent right away (MPI_Isend from the GPU buffers)
    cuda_safe_call( cudaDeviceSynchronize() );

    for ( int mu = 0; mu < 4; mu++ )
      cuda_ghost_sendrecv_packed_PRECISION( in, mu, &( op->cuda_c ), minus_dir_param, l );
    for ( int mu = 0; mu < 4; mu++ ) cuda_ghost_sendrecv_PRECISION( out, mu, +1, &( op->cuda_c ), plus_dir_param, l );
    for ( int mu = 0; mu < 4; mu++ ) cuda_ghost_wait_PRECISION( in, mu, -1, &( op->cuda_c ), minus_dir_param, l );
  }

  if ( amount == _EVEN_SITES ) {
    start = 0;
    num_sites = op->num_even_sites;
  } else if ( amount == _ODD_SITES ) {
    start = op->num_even_sites;
    num_sites = op->num_odd_sites;
  } else {
    start = 0;
    num_sites = num_inner_sites;
  }
  if ( num_sites > 0 ) {
    if ( half )
      cuda_coarse_hopping_launch_PRECISION<__half, 4, 2>(
          out, in, (const __half *)op->coarse_half_D_gpu, (const __half *)op->coarse_half_Dt_gpu,
          op->coarse_half_D_scale_gpu, op->coarse_half_Dt_scale_gpu, op, start, num_sites, l, factor );
    else
      cuda_coarse_hopping_launch_PRECISION<OPERATOR_TYPE_PRECISION, 2, 1>( out, in, op->D_vectorized_gpu,
                                                                           op->D_transformed_vectorized_gpu, NULL, NULL,
                                                                           op, start, num_sites, l, factor );
    cuda_safe_call( cudaGetLastError() );
  }
  // no synchronization: the backward couplings received from the neighbors are added to out by a
  // kernel on the same stream (cuda_ghost_wait_PRECISION), after the hopping kernel

  if ( comm ) {
    // adds the backward couplings computed by the neighbors (cuda_ghost_wait_PRECISION, depth > 0)
    for ( int mu = 0; mu < 4; mu++ ) cuda_ghost_wait_PRECISION( out, mu, +1, &( op->cuda_c ), plus_dir_param, l );
  }
}


/**
 * out_e = ( D_ee - D_eo D_oo^{-1} D_oe ) in_e, as coarse_apply_schur_complement_PRECISION (only the even
 * sites of in are read and only the even sites of out are written)
 *
 * @param out output vector (GPU)
 * @param in input vector (GPU)
 * @param op operator
 * @param l level
 */
extern "C" void cuda_coarse_apply_schur_complement_PRECISION( cuda_vector_PRECISION out, cuda_vector_PRECISION in,
                                                              operator_PRECISION_struct *op, level_struct *l ) {
  cuda_vector_PRECISION tmp0 = op->buffer_gpu[0], tmp1 = op->buffer_gpu[1];
  int n = l->num_lattice_site_var, n_even = op->num_even_sites, n_odd = op->num_odd_sites;

  // out_e = D_ee in_e
  cuda_coarse_self_couplings_PRECISION( out, in, 0, n_even, op, l );
  // tmp0_o = - D_oe in_e
  cuda_safe_call( cudaMemsetAsync( tmp0 + (size_t)n_even * n, 0, (size_t)n_odd * n * sizeof( cu_cmplx_PRECISION ) ) );
  cuda_coarse_pn_hopping_term_PRECISION( tmp0, in, op, _ODD_SITES, +1, l );
  // tmp1_o = D_oo^{-1} tmp0_o
  cuda_coarse_self_couplings_PRECISION( tmp1, tmp0, n_even, n_even + n_odd, op, l );
  // out_e += D_eo tmp1_o
  cuda_coarse_pn_hopping_term_PRECISION( out, tmp1, op, _EVEN_SITES, -1, l );
}


/**
 * Schur complement of a coarse odd-even operator on host vectors: copy of the even sites of in to the GPU,
 * cuda_coarse_apply_schur_complement_PRECISION, copy back. Called by all threads.
 *
 * @param out output vector (GPU)
 * @param in input vector (GPU)
 * @param op operator
 * @param l level
 * @param threading thread information
 */
extern "C" void cuda_coarse_apply_schur_complement_PRECISION_vectorwrapper( vector_PRECISION out, vector_PRECISION in,
                                                                            operator_PRECISION_struct *op,
                                                                            level_struct *l,
                                                                            struct Thread *threading ) {
  size_t even_size = (size_t)op->num_even_sites * l->num_lattice_site_var;

  SYNC_CORES( threading )
  START_MASTER( threading )
  cuda_safe_call(
      cudaMemcpy( op->coarse_in_gpu, in, even_size * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );
  cuda_coarse_apply_schur_complement_PRECISION( op->coarse_out_gpu, op->coarse_in_gpu, op, l );
  cuda_safe_call(
      cudaMemcpy( out, op->coarse_out_gpu, even_size * sizeof( cu_cmplx_PRECISION ), cudaMemcpyDeviceToHost ) );
  END_MASTER( threading )
  SYNC_MASTER_TO_ALL( threading )
}

/**
 * eta = D phi on all the inner sites, as apply_coarse_operator_PRECISION (vectorized layout)
 *
 * @param eta output vector
 * @param phi input vector
 * @param op operator
 * @param l level
 */
extern "C" void cuda_apply_coarse_operator_PRECISION( cuda_vector_PRECISION eta, cuda_vector_PRECISION phi,
                                                      operator_PRECISION_struct *op, level_struct *l ) {
  cuda_coarse_self_couplings_PRECISION( eta, phi, 0, l->num_inner_lattice_sites, op, l );
  cuda_coarse_pn_hopping_term_PRECISION( eta, phi, op, _FULL_SYSTEM, +1, l );
}


/**
 * Coarse operator on host vectors: copy of phi to the GPU, cuda_apply_coarse_operator_PRECISION, copy back.
 * Called by all threads.
 *
 * @param eta output vector
 * @param phi input vector
 * @param op operator
 * @param l level
 * @param threading thread information
 */
extern "C" void cuda_apply_coarse_operator_PRECISION_vectorwrapper( vector_PRECISION eta, vector_PRECISION phi,
                                                                    operator_PRECISION_struct *op, level_struct *l,
                                                                    struct Thread *threading ) {
  size_t size = (size_t)l->inner_vector_size;

  SYNC_CORES( threading )
  START_MASTER( threading )
  cuda_safe_call( cudaMemcpy( op->coarse_in_gpu, phi, size * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );
  cuda_apply_coarse_operator_PRECISION( op->coarse_out_gpu, op->coarse_in_gpu, op, l );
  cuda_safe_call( cudaMemcpy( eta, op->coarse_out_gpu, size * sizeof( cu_cmplx_PRECISION ), cudaMemcpyDeviceToHost ) );
  END_MASTER( threading )
  SYNC_MASTER_TO_ALL( threading )
}

/**
 * first step of coarse_solve_odd_even_PRECISION on GPU vectors (one thread): x_o = D_oo^{-1} b_o, then b_e =
 * b_e + (coarse_n_hopping_term) x_o
 *
 * @param x solution (GPU vector)
 * @param b right-hand side (GPU vector)
 * @param op operator
 * @param l level
 */
extern "C" void cuda_coarse_solve_odd_even_prepare_PRECISION( cuda_vector_PRECISION x, cuda_vector_PRECISION b,
                                                              operator_PRECISION_struct *op, level_struct *l ) {
  cuda_coarse_self_couplings_PRECISION( x, b, op->num_even_sites, op->num_even_sites + op->num_odd_sites, op, l );
  cuda_coarse_pn_hopping_term_PRECISION( b, x, op, _EVEN_SITES, -1, l );
}


/**
 * last step of coarse_solve_odd_even_PRECISION on GPU vectors (one thread): b_o = b_o +
 * (coarse_n_hopping_term) x_e, then x_o = D_oo^{-1} b_o
 *
 * @param x solution (GPU vector)
 * @param b right-hand side (GPU vector)
 * @param op operator
 * @param l level
 */
extern "C" void cuda_coarse_solve_odd_even_finish_PRECISION( cuda_vector_PRECISION x, cuda_vector_PRECISION b,
                                                             operator_PRECISION_struct *op, level_struct *l ) {
  cuda_coarse_pn_hopping_term_PRECISION( b, x, op, _ODD_SITES, -1, l );
  cuda_coarse_self_couplings_PRECISION( x, b, op->num_even_sites, op->num_even_sites + op->num_odd_sites, op, l );
}


#define CUBLAS_CHECK_COARSE( call )                                                                                    \
  do {                                                                                                                 \
    cublasStatus_t st_ = ( call );                                                                                     \
    if ( st_ != CUBLAS_STATUS_SUCCESS ) {                                                                              \
      fprintf( stderr, "cuBLAS error %d at %s:%d\n", (int)st_, __FILE__, __LINE__ );                                   \
      MPI_Abort( MPI_COMM_WORLD, 1 );                                                                                  \
    }                                                                                                                  \
  } while ( 0 )

/**
 * cuBLAS calls for both precisions (overloads, so that this generic file works for float and double)  y =
 * alpha op(A) x + beta y (cublasCgemv).
 *
 * @param h cuBLAS handle
 * @param t operation (CUBLAS_OP_N, CUBLAS_OP_C, ...)
 * @param m number of rows of A
 * @param n number of columns of A
 * @param alpha scalar factor
 * @param A matrix in the vectorized layout (column j: real parts at A[2*j*lda+i], imaginary parts at
 *          A[(2*j+1)*lda+i])
 * @param lda leading dimension of the vectorized layout (n rounded up to a multiple of
 *            SIMD_LENGTH_PRECISION)
 * @param x input vector
 * @param beta scalar factor of y
 * @param y output vector
 * @return cuBLAS status
 */
static inline cublasStatus_t coarse_blas_gemv( cublasHandle_t h, cublasOperation_t t, int m, int n,
                                               const cuFloatComplex *alpha, const cuFloatComplex *A, int lda,
                                               const cuFloatComplex *x, const cuFloatComplex *beta,
                                               cuFloatComplex *y ) {
  return cublasCgemv( h, t, m, n, alpha, A, lda, x, 1, beta, y, 1 );
}
/**
 * y = alpha op(A) x + beta y (cublasZgemv).
 *
 * @param h cuBLAS handle
 * @param t operation (CUBLAS_OP_N, CUBLAS_OP_C, ...)
 * @param m number of rows of A
 * @param n number of columns of A
 * @param alpha scalar factor
 * @param A matrix in the vectorized layout (column j: real parts at A[2*j*lda+i], imaginary parts at
 *          A[(2*j+1)*lda+i])
 * @param lda leading dimension of the vectorized layout (n rounded up to a multiple of
 *            SIMD_LENGTH_PRECISION)
 * @param x input vector
 * @param beta scalar factor of y
 * @param y output vector
 * @return cuBLAS status
 */
static inline cublasStatus_t coarse_blas_gemv( cublasHandle_t h, cublasOperation_t t, int m, int n,
                                               const cuDoubleComplex *alpha, const cuDoubleComplex *A, int lda,
                                               const cuDoubleComplex *x, const cuDoubleComplex *beta,
                                               cuDoubleComplex *y ) {
  return cublasZgemv( h, t, m, n, alpha, A, lda, x, 1, beta, y, 1 );
}
/**
 * 2-norm of x (cublasScnrm2).
 *
 * @param h cuBLAS handle
 * @param n number of entries
 * @param x input vector
 * @param r result
 * @return cuBLAS status
 */
static inline cublasStatus_t coarse_blas_nrm2( cublasHandle_t h, int n, const cuFloatComplex *x, float *r ) {
  return cublasScnrm2( h, n, x, 1, r );
}
/**
 * 2-norm of x (cublasDznrm2).
 *
 * @param h cuBLAS handle
 * @param n number of entries
 * @param x input vector
 * @param r result
 * @return cuBLAS status
 */
static inline cublasStatus_t coarse_blas_nrm2( cublasHandle_t h, int n, const cuDoubleComplex *x, double *r ) {
  return cublasDznrm2( h, n, x, 1, r );
}
/**
 * x = a x with real a (cublasCsscal).
 *
 * @param h cuBLAS handle
 * @param n number of entries
 * @param a pointer to the entry
 * @param x input vector
 * @return cuBLAS status
 */
static inline cublasStatus_t coarse_blas_rscal( cublasHandle_t h, int n, float a, cuFloatComplex *x ) {
  return cublasCsscal( h, n, &a, x, 1 );
}
/**
 * x = a x with real a (cublasZdscal).
 *
 * @param h cuBLAS handle
 * @param n number of entries
 * @param a pointer to the entry
 * @param x input vector
 * @return cuBLAS status
 */
static inline cublasStatus_t coarse_blas_rscal( cublasHandle_t h, int n, double a, cuDoubleComplex *x ) {
  return cublasZdscal( h, n, &a, x, 1 );
}
/**
 * y = x (cublasCcopy).
 *
 * @param h cuBLAS handle
 * @param n number of entries
 * @param x input vector
 * @param y output vector
 * @return cuBLAS status
 */
static inline cublasStatus_t coarse_blas_copy( cublasHandle_t h, int n, const cuFloatComplex *x, cuFloatComplex *y ) {
  return cublasCcopy( h, n, x, 1, y, 1 );
}
/**
 * y = x (cublasZcopy).
 *
 * @param h cuBLAS handle
 * @param n number of entries
 * @param x input vector
 * @param y output vector
 * @return cuBLAS status
 */
static inline cublasStatus_t coarse_blas_copy( cublasHandle_t h, int n, const cuDoubleComplex *x, cuDoubleComplex *y ) {
  return cublasZcopy( h, n, x, 1, y, 1 );
}
/**
 * y = a x + y (cublasCaxpy).
 *
 * @param h cuBLAS handle
 * @param n number of entries
 * @param a pointer to the entry
 * @param x input vector
 * @param y output vector
 * @return cuBLAS status
 */
static inline cublasStatus_t coarse_blas_axpy( cublasHandle_t h, int n, const cuFloatComplex *a,
                                               const cuFloatComplex *x, cuFloatComplex *y ) {
  return cublasCaxpy( h, n, a, x, 1, y, 1 );
}
/**
 * y = a x + y (cublasZaxpy).
 *
 * @param h cuBLAS handle
 * @param n number of entries
 * @param a pointer to the entry
 * @param x input vector
 * @param y output vector
 * @return cuBLAS status
 */
static inline cublasStatus_t coarse_blas_axpy( cublasHandle_t h, int n, const cuDoubleComplex *a,
                                               const cuDoubleComplex *x, cuDoubleComplex *y ) {
  return cublasZaxpy( h, n, a, x, 1, y, 1 );
}

static cublasHandle_t coarse_cublas_PRECISION = NULL;


#ifdef CUDA_HALF_COARSE_OPERATORS
// ---------------------------------------------------------------------------------------------
// Half-precision Arnoldi basis of the coarse GPU smoother (cuda_coarse_gmres_PRECISION): Vh_i = s v_i in
// __half2, s = sqrt(global length of the even part) capped at 4096, so that the entries of the unit basis
// vectors are O(1). Arithmetic in float. The inner products <v_i, w>, the Gram-Schmidt update and the
// solution update read the half basis; v_{j+1} is written in float (input of the next Schur complement
// application) and in half by the same kernel. Active in the solve together with the half couplings.
// ---------------------------------------------------------------------------------------------
static constexpr int coarse_half_threads = 256;

/**
 * v = alpha w (float, may be in place) and vh = s alpha w (half)
 *
 * @param v float output (may be w)
 * @param vh half-precision output
 * @param w input vector
 * @param alpha factor
 * @param s scale of the half-precision basis
 * @param n number of entries
 */
static __global__ void coarse_gmres_scale_to_half_PRECISION( cu_cmplx_PRECISION *v, __half2 *vh,
                                                             const cu_cmplx_PRECISION *w, PRECISION alpha, float s,
                                                             int n ) {
  for ( int k = threadIdx.x + blockDim.x * blockIdx.x; k < n; k += blockDim.x * gridDim.x ) {
    cu_cmplx_PRECISION x = w[k];
    x.x *= alpha;
    x.y *= alpha;
    v[k] = x;
    vh[k] = __floats2half2_rn( s * (float)x.x, s * (float)x.y );
  }
}

/**
 * partial sums of conj(vh_i) w: block (bx, i) -> part[i*gridDim.x + bx]
 *
 * @param Vh half-precision basis vectors
 * @param ld stride between basis vectors
 * @param w input vector
 * @param n number of entries
 * @param part partial sums, one per block and basis vector
 */
static __global__ void coarse_gmres_dots_half_PRECISION( const __half2 *Vh, int ld, const cu_cmplx_PRECISION *w, int n,
                                                         cu_cmplx_PRECISION *part ) {
  __shared__ PRECISION cre[coarse_half_threads], cim[coarse_half_threads];
  const __half2 *v = Vh + (size_t)blockIdx.y * ld;
  PRECISION re = 0, im = 0;
  for ( int k = threadIdx.x + blockDim.x * blockIdx.x; k < n; k += blockDim.x * gridDim.x ) {
    const float2 a = __half22float2( v[k] );
    const cu_cmplx_PRECISION b = w[k];
    re += a.x * b.x + a.y * b.y;
    im += a.x * b.y - a.y * b.x;
  }
  cre[threadIdx.x] = re;
  cim[threadIdx.x] = im;
  __syncthreads();
  for ( int t = blockDim.x / 2; t > 0; t /= 2 ) {
    if ( threadIdx.x < t ) {
      cre[threadIdx.x] += cre[threadIdx.x + t];
      cim[threadIdx.x] += cim[threadIdx.x + t];
    }
    __syncthreads();
  }
  if ( threadIdx.x == 0 ) part[(size_t)blockIdx.y * gridDim.x + blockIdx.x] = make_cu_cmplx_PRECISION( cre[0], cim[0] );
}

/**
 * z = (overwrite ? 0 : z) + inv_s * sum_{i<nv} c_i vh_i, c on the device
 *
 * @param z output vector
 * @param Vh half-precision basis vectors
 * @param ld stride between basis vectors
 * @param c coefficients (GPU)
 * @param nv number of basis vectors
 * @param inv_s 1/s, inverse scale of the basis
 * @param overwrite 1: z is overwritten, 0: z is updated
 * @param n number of entries
 */
static __global__ void coarse_gmres_axpy_half_PRECISION( cu_cmplx_PRECISION *z, const __half2 *Vh, int ld,
                                                         const cu_cmplx_PRECISION *c, int nv, float inv_s,
                                                         int overwrite, int n ) {
  for ( int k = threadIdx.x + blockDim.x * blockIdx.x; k < n; k += blockDim.x * gridDim.x ) {
    cu_cmplx_PRECISION acc = overwrite ? make_cu_cmplx_PRECISION( 0, 0 ) : z[k];
    for ( int i = 0; i < nv; i++ ) {
      const float2 a = __half22float2( Vh[(size_t)i * ld + k] );
      const cu_cmplx_PRECISION ci = c[i];
      acc.x += inv_s * ( ci.x * a.x - ci.y * a.y );
      acc.y += inv_s * ( ci.x * a.y + ci.y * a.x );
    }
    z[k] = acc;
  }
}

/**
 * Number of blocks of coarse_half_threads threads for n entries (grid-stride kernels, at most 1024).
 *
 * @param n number of entries
 * @return number of blocks
 */
static inline int coarse_half_grid_PRECISION( int n ) {
  const int b = ( n + coarse_half_threads - 1 ) / coarse_half_threads;
  return b < 1024 ? ( b < 1 ? 1 : b ) : 1024;
}
#endif


/**
 * GMRES on the Schur complement of the odd-even operator of a coarse level, entirely on the GPU: b and x are
 * the even sites of GPU vectors of length l->vector_size. Same algorithm as fgmres_PRECISION for the depth >
 * 0 smoother: no preconditioner, classical Gram-Schmidt (inner products with v_0..v_j, then the norm of w),
 * restart_length steps per restart, num_restart restarts, stop if the estimated relative residual drops
 * below p->tol. Inner products and norms are reduced over the processes of the level on the host
 * (MPI_Allreduce, as on the CPU); the small Hessenberg problem is solved on the host. The basis vectors have
 * ghost sites (the Schur complement receives them), so their stride is l->vector_size.
 *
 * @param p solver structure
 * @param op operator
 * @param l level
 * @param x solution, even sites (GPU vector)
 * @param b right-hand side, even sites (GPU vector)
 * @return number of iterations
 */
static int cuda_coarse_gmres_PRECISION( gmres_PRECISION_struct *p, operator_PRECISION_struct *op, level_struct *l,
                                        cu_cmplx_PRECISION *x, cu_cmplx_PRECISION *b ) {

  typedef std::complex<double> cd;
  const int m = p->restart_length;
  const int n = op->num_even_sites * l->num_lattice_site_var;
  const int ld = l->vector_size;
  MPI_Comm comm = l->gs_PRECISION.level_comm;

  if ( coarse_cublas_PRECISION == NULL ) {
    CUBLAS_CHECK_COARSE( cublasCreate( &coarse_cublas_PRECISION ) );
    CUBLAS_CHECK_COARSE( cublasSetPointerMode( coarse_cublas_PRECISION, CUBLAS_POINTER_MODE_HOST ) );
  }
  cublasHandle_t h = coarse_cublas_PRECISION;
  if ( op->gmres_V_cols < m + 1 ) {
    if ( op->gmres_V_gpu != NULL ) {
      CUDA_FREE( op->gmres_V_gpu, cu_cmplx_PRECISION, (size_t)op->gmres_V_cols * ld );
      CUDA_FREE( op->gmres_h_gpu, cu_cmplx_PRECISION, op->gmres_V_cols );
    }
#ifdef CUDA_HALF_COARSE_OPERATORS
    if ( op->gmres_Vh_gpu != NULL ) {
      CUDA_FREE( op->gmres_Vh_gpu, unsigned int, (size_t)op->gmres_V_cols *ld );
      CUDA_FREE( op->gmres_part_gpu, cu_cmplx_PRECISION, (size_t)op->gmres_V_cols * COARSE_HALF_DOT_BLOCKS );
      op->gmres_Vh_gpu = NULL;
    }
    if ( sizeof( PRECISION ) == sizeof( float ) ) { // __half2 = 4 bytes
      CUDA_MALLOC( op->gmres_Vh_gpu, unsigned int, (size_t)( m + 1 ) * ld );
      CUDA_MALLOC( op->gmres_part_gpu, cu_cmplx_PRECISION, (size_t)( m + 1 ) * COARSE_HALF_DOT_BLOCKS );
    }
#endif
    CUDA_MALLOC( op->gmres_V_gpu, cu_cmplx_PRECISION, (size_t)( m + 1 ) * ld );
    // (m+1) in brackets: CUDA_MALLOC multiplies the length by the size of the type without brackets
    CUDA_MALLOC( op->gmres_h_gpu, cu_cmplx_PRECISION, ( m + 1 ) );
    op->gmres_V_cols = m + 1;
  }

  cu_cmplx_PRECISION *V = op->gmres_V_gpu, *r = op->gmres_r_gpu, *hd = op->gmres_h_gpu;
  const cu_cmplx_PRECISION one = make_cu_cmplx_PRECISION( 1, 0 ), zero = make_cu_cmplx_PRECISION( 0, 0 ),
                           mone = make_cu_cmplx_PRECISION( -1, 0 );
  std::vector<cd> H( (size_t)m * ( m + 1 ) ), gam( m + 1 ), sn( m ), cs( m ), y( m );
  std::vector<cu_cmplx_PRECISION> hloc( m + 1 ), hglob( m + 1 );
  auto Hc = [&]( int col, int row ) -> cd & { return H[(size_t)col * ( m + 1 ) + row]; }; // H[j][i] of the CPU code

#ifdef CUDA_HALF_COARSE_OPERATORS
  // half-precision basis (solve phase, with the half couplings of the coarse smoother)
  const int hk = sizeof( PRECISION ) == sizeof( float ) && op->gmres_Vh_gpu != NULL && g.cuda_half_solve &&
      g.cuda_half_coarse_smoother;
  __half2 *Vh = (__half2 *)op->gmres_Vh_gpu;
  int np = 1;
  MPI_Comm_size( comm, &np );
  const double hs_d = sqrt( (double)n * np );
  const float hs = (float)( hs_d < 4096.0 ? hs_d : 4096.0 );
  const int hgrid = coarse_half_grid_PRECISION( n );
  const int dgrid = hgrid < COARSE_HALF_DOT_BLOCKS ? hgrid : COARSE_HALF_DOT_BLOCKS;
  std::vector<cu_cmplx_PRECISION> part( (size_t)( m + 1 ) * COARSE_HALF_DOT_BLOCKS );
#endif

  // global 2-norm over the even sites of all the processes of the level
  auto global_norm = [&]( const cu_cmplx_PRECISION *v ) -> double {
    PRECISION nl = 0;
    CUBLAS_CHECK_COARSE( coarse_blas_nrm2( h, n, v, &nl ) );
    PRECISION sq = nl * nl, sq_glob = sq;
    if ( g.num_processes > 1 ) MPI_Allreduce( &sq, &sq_glob, 1, MPI_PRECISION, MPI_SUM, comm );
    return sqrt( (double)sq_glob );
  };

  double norm_r0 = 1, gamma_jp1 = 1;
  int finish = 0, iter = 0, j = -1;

  for ( int ol = 0; ol < p->num_restart && finish == 0; ol++ ) {
    int res;
    if ( ol == 0 && p->initial_guess_zero ) {
      res = _NO_RES;
      CUBLAS_CHECK_COARSE( coarse_blas_copy( h, n, b, r ) ); // r = b
    } else {
      res = _RES;
      cuda_coarse_apply_schur_complement_PRECISION( r, x, op, l ); // r = S x
      CUBLAS_CHECK_COARSE( coarse_blas_rscal( h, n, (PRECISION)( -1.0 ), r ) ); // r = b - S x
      CUBLAS_CHECK_COARSE( coarse_blas_axpy( h, n, &one, b, r ) );
    }
    double gamma0 = global_norm( r );
    gam[0] = gamma0;
    if ( ol == 0 ) norm_r0 = gamma0;
#ifdef CUDA_HALF_COARSE_OPERATORS
    if ( hk ) // v_0 = r / gamma_0, also in half
      coarse_gmres_scale_to_half_PRECISION<<<hgrid, coarse_half_threads>>>( V, Vh, r, (PRECISION)( 1.0 / gamma0 ), hs,
                                                                            n );
    else {
#endif
      CUBLAS_CHECK_COARSE( coarse_blas_copy( h, n, r, V ) ); // v_0 = r / gamma_0
      CUBLAS_CHECK_COARSE( coarse_blas_rscal( h, n, (PRECISION)( 1.0 / gamma0 ), V ) );
#ifdef CUDA_HALF_COARSE_OPERATORS
    }
#endif

    for ( int il = 0; il < m && finish == 0; il++ ) {
      j = il;
      iter++;
      cu_cmplx_PRECISION *vj = V + (size_t)j * ld, *w = V + (size_t)( j + 1 ) * ld; // w is built in place of v_{j+1}

      cuda_coarse_apply_schur_complement_PRECISION( w, vj, op, l ); // w = S v_j

      // h_i = <v_i, w>, i = 0..j, reduced over the processes
#ifdef CUDA_HALF_COARSE_OPERATORS
      if ( hk ) { // with the half basis
        coarse_gmres_dots_half_PRECISION<<<dim3( dgrid, j + 1 ), coarse_half_threads>>>(
            Vh, ld, w, n, (cu_cmplx_PRECISION *)op->gmres_part_gpu );
        cuda_safe_call( cudaMemcpy( part.data(), op->gmres_part_gpu,
                                    (size_t)( j + 1 ) * dgrid * sizeof( cu_cmplx_PRECISION ),
                                    cudaMemcpyDeviceToHost ) );
        for ( int i = 0; i <= j; i++ ) {
          double re = 0, im = 0;
          for ( int k = 0; k < dgrid; k++ ) {
            re += part[(size_t)i * dgrid + k].x;
            im += part[(size_t)i * dgrid + k].y;
          }
          hloc[i] = make_cu_cmplx_PRECISION( (PRECISION)( re / hs ), (PRECISION)( im / hs ) );
        }
      } else {
#endif
        CUBLAS_CHECK_COARSE( coarse_blas_gemv( h, CUBLAS_OP_C, n, j + 1, &one, V, ld, w, &zero, hd ) );
        cuda_safe_call(
            cudaMemcpy( hloc.data(), hd, ( j + 1 ) * sizeof( cu_cmplx_PRECISION ), cudaMemcpyDeviceToHost ) );
#ifdef CUDA_HALF_COARSE_OPERATORS
      }
#endif
      if ( g.num_processes > 1 )
        MPI_Allreduce( hloc.data(), hglob.data(), j + 1, MPI_COMPLEX_PRECISION, MPI_SUM, comm );
      else
        hglob = hloc;
      for ( int i = 0; i <= j; i++ ) Hc( j, i ) = cd( hglob[i].x, hglob[i].y );

        // w = w - sum_i h_i v_i  (classical Gram-Schmidt, as on the CPU)
#ifdef CUDA_HALF_COARSE_OPERATORS
      if ( hk ) { // w = w - sum_i h_i Vh_i / s
        std::vector<cu_cmplx_PRECISION> mh( j + 1 );
        for ( int i = 0; i <= j; i++ ) mh[i] = make_cu_cmplx_PRECISION( -hglob[i].x, -hglob[i].y );
        cuda_safe_call( cudaMemcpy( hd, mh.data(), ( j + 1 ) * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );
        coarse_gmres_axpy_half_PRECISION<<<hgrid, coarse_half_threads>>>( w, Vh, ld, hd, j + 1, 1.0f / hs, 0, n );
      } else {
#endif
        cuda_safe_call(
            cudaMemcpy( hd, hglob.data(), ( j + 1 ) * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );
        CUBLAS_CHECK_COARSE( coarse_blas_gemv( h, CUBLAS_OP_N, n, j + 1, &mone, V, ld, hd, &one, w ) );
#ifdef CUDA_HALF_COARSE_OPERATORS
      }
#endif

      // h_{j+1} = ||w||, v_{j+1} = w / h_{j+1}
      double hn = global_norm( w );
      Hc( j, j + 1 ) = hn;
#ifdef CUDA_HALF_COARSE_OPERATORS
      if ( hk && hn > 1e-15 ) // v_{j+1} in float and in half
        coarse_gmres_scale_to_half_PRECISION<<<hgrid, coarse_half_threads>>>( w, Vh + (size_t)( j + 1 ) * ld, w,
                                                                              (PRECISION)( 1.0 / hn ), hs, n );
      else
#endif
          if ( hn > 1e-15 )
        CUBLAS_CHECK_COARSE( coarse_blas_rscal( h, n, (PRECISION)( 1.0 / hn ), w ) );

      if ( std::abs( Hc( j, j + 1 ) ) > p->tol / 10 ) {
        // Givens rotations (qr_update_PRECISION)
        for ( int i = 0; i < j; i++ ) {
          cd beta = ( -sn[i] ) * Hc( j, i ) + cs[i] * Hc( j, i + 1 );
          Hc( j, i ) = std::conj( cs[i] ) * Hc( j, i ) + std::conj( sn[i] ) * Hc( j, i + 1 );
          Hc( j, i + 1 ) = beta;
        }
        double beta = sqrt( std::norm( Hc( j, j ) ) + std::norm( Hc( j, j + 1 ) ) );
        sn[j] = Hc( j, j + 1 ) / beta;
        cs[j] = Hc( j, j ) / beta;
        gam[j + 1] = ( -sn[j] ) * gam[j];
        gam[j] = std::conj( cs[j] ) * gam[j];
        Hc( j, j ) = beta;
        Hc( j, j + 1 ) = 0;
        gamma_jp1 = std::abs( gam[j + 1] );
        if ( gamma_jp1 / norm_r0 < p->tol || gamma_jp1 / norm_r0 > 1E+5 ) {
          finish = 1;
          if ( gamma_jp1 / norm_r0 > 1E+5 ) printf0( "Divergence of cuda_coarse_gmres_PRECISION, iter = %d\n", iter );
        }
      } else {
        printf0( "depth: %d, iter: %d, coarse smoother GMRES (GPU) H(%d,%d) = %+lf+%lfi\n", l->depth, iter, j + 1, j,
                 Hc( j, j + 1 ).real(), Hc( j, j + 1 ).imag() );
        finish = 1;
        break;
      }
    }

    // x = x + sum_i y_i v_i (or x = sum_i y_i v_i after a zero initial guess): compute_solution_PRECISION
    for ( int i = j; i >= 0; i-- ) {
      y[i] = gam[i];
      for ( int k = i + 1; k <= j; k++ ) y[i] -= Hc( k, i ) * y[k];
      y[i] /= Hc( i, i );
    }
    for ( int i = 0; i <= j; i++ ) hglob[i] = make_cu_cmplx_PRECISION( (PRECISION)y[i].real(), (PRECISION)y[i].imag() );
    cuda_safe_call( cudaMemcpy( hd, hglob.data(), ( j + 1 ) * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );
    int add = ( res == _NO_RES ) ? ol : 1;
#ifdef CUDA_HALF_COARSE_OPERATORS
    if ( hk ) // x (+)= sum_i y_i Vh_i / s
      coarse_gmres_axpy_half_PRECISION<<<hgrid, coarse_half_threads>>>( x, Vh, ld, hd, j + 1, 1.0f / hs, !add, n );
    else
#endif
      CUBLAS_CHECK_COARSE( coarse_blas_gemv( h, CUBLAS_OP_N, n, j + 1, &one, V, ld, hd, add ? &one : &zero, x ) );
  }
  cuda_safe_call( cudaDeviceSynchronize() );
  return iter;
}


/**
 * coarse_solve_odd_even_PRECISION with the vectors on the GPU (called by all threads): copy of b (and of x
 * if the initial guess is not zero) to the GPU, first step, GMRES on the Schur complement, last step, copy
 * of x to the host. p->b is not updated on the host (the callers only use p->x). Returns the number of GMRES
 * iterations.
 *
 * @param p solver structure
 * @param op operator
 * @param l level
 * @param threading thread information
 */
extern "C" int cuda_coarse_solve_odd_even_PRECISION( gmres_PRECISION_struct *p, operator_PRECISION_struct *op,
                                                     level_struct *l, struct Thread *threading ) {
  int iter = 0;
  size_t inner_size = (size_t)l->inner_vector_size, even_size = (size_t)op->num_even_sites * l->num_lattice_site_var;

  SYNC_CORES( threading )
  START_MASTER( threading )
  if ( op->gmres_b_gpu == NULL ) {
    CUDA_MALLOC( op->gmres_b_gpu, cu_cmplx_PRECISION, l->vector_size );
    CUDA_MALLOC( op->gmres_x_gpu, cu_cmplx_PRECISION, l->vector_size );
    CUDA_MALLOC( op->gmres_r_gpu, cu_cmplx_PRECISION, l->vector_size );
  }
  cu_cmplx_PRECISION *x = op->gmres_x_gpu, *b = op->gmres_b_gpu;
  cuda_safe_call( cudaMemcpy( b, p->b, inner_size * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );
  if ( !p->initial_guess_zero )
    cuda_safe_call( cudaMemcpy( x, p->x, even_size * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );
  // half-precision couplings allowed from here to the end of the smoother (-DCUDA_HALF_COARSE_OPERATORS,
  // solve phase only); the residual computed by the caller before this function stays in single precision
  g.cuda_half_coarse_smoother = 1;
  cuda_coarse_solve_odd_even_prepare_PRECISION( x, b, op, l );
  iter = cuda_coarse_gmres_PRECISION( p, op, l, x, b );
  cuda_coarse_solve_odd_even_finish_PRECISION( x, b, op, l );
  g.cuda_half_coarse_smoother = 0;
  cuda_safe_call( cudaMemcpy( p->x, x, inner_size * sizeof( cu_cmplx_PRECISION ), cudaMemcpyDeviceToHost ) );
  ( (int *)threading->workspace )[0] = iter;
  END_MASTER( threading )
  SYNC_MASTER_TO_ALL( threading )
  return ( (int *)threading->workspace )[0];
}

#ifdef CUDA_HALF_TEST
/**
 * relative difference || a - b || / || b || of the first n entries of two GPU vectors (all ranks)
 *
 * @param a_gpu first GPU vector
 * @param b_gpu second GPU vector
 * @param n number of entries compared
 * @return the relative difference
 */
static double cuda_coarse_half_reldiff_PRECISION( const cu_cmplx_PRECISION *a_gpu, const cu_cmplx_PRECISION *b_gpu,
                                                  size_t n ) {
  std::vector<cu_cmplx_PRECISION> a( n ), b( n );
  cuda_safe_call( cudaMemcpy( a.data(), a_gpu, n * sizeof( cu_cmplx_PRECISION ), cudaMemcpyDeviceToHost ) );
  cuda_safe_call( cudaMemcpy( b.data(), b_gpu, n * sizeof( cu_cmplx_PRECISION ), cudaMemcpyDeviceToHost ) );
  double loc[2] = { 0, 0 }, glob[2];
  for ( size_t i = 0; i < n; i++ ) {
    double dr = (double)a[i].x - (double)b[i].x, di = (double)a[i].y - (double)b[i].y;
    loc[0] += dr * dr + di * di;
    loc[1] += (double)b[i].x * b[i].x + (double)b[i].y * b[i].y;
  }
  MPI_Allreduce( loc, glob, 2, MPI_DOUBLE, MPI_SUM, g.comm_cart );
  return glob[1] > 0 ? sqrt( glob[0] / glob[1] ) : sqrt( glob[0] );
}

/**
 * With -DCUDA_HALF_TEST: prints, for every coarse level with its odd-even operator on the GPU, the relative
 * difference between the half-precision and the single-precision couplings for D_oo^-1, the hopping term
 * D_eo and the Schur complement (called by the master thread before the solve)
 *
 * @param l level
 */
extern "C" void cuda_coarse_half_PRECISION_test( level_struct *l ) {
  if ( sizeof( OPERATOR_TYPE_PRECISION ) != sizeof( float ) ) return;
  const int save = g.cuda_half_solve, save_sm = g.cuda_half_coarse_smoother;
  for ( level_struct *lc = l; lc != NULL && lc->level > 0; lc = lc->next_level ) {
    operator_PRECISION_struct *op = &( lc->oe_op_PRECISION );
    if ( lc->depth == 0 || !cuda_coarse_operator_on_gpu_PRECISION( op, lc ) ) continue;
    const size_t nv = lc->vector_size, nvar = lc->num_lattice_site_var, n_even = (size_t)op->num_even_sites * nvar,
                 n_odd = (size_t)op->num_odd_sites * nvar;
    cu_cmplx_PRECISION *x = NULL, *y_f = NULL, *y_h = NULL;
    cuda_safe_call( cudaMalloc( (void **)&x, nv * sizeof( cu_cmplx_PRECISION ) ) );
    cuda_safe_call( cudaMalloc( (void **)&y_f, nv * sizeof( cu_cmplx_PRECISION ) ) );
    cuda_safe_call( cudaMalloc( (void **)&y_h, nv * sizeof( cu_cmplx_PRECISION ) ) );
    {
      std::vector<cu_cmplx_PRECISION> xh( nv );
      srand( 4321 + g.my_rank );
      for ( size_t i = 0; i < nv; i++ )
        xh[i] = make_cu_cmplx_PRECISION( (PRECISION)( (double)rand() / RAND_MAX - 0.5 ),
                                         (PRECISION)( (double)rand() / RAND_MAX - 0.5 ) );
      cuda_safe_call( cudaMemcpy( x, xh.data(), nv * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );
    }
    for ( int t = 0; t < 3; t++ ) {
      const char *name[3] = { "D_oo^-1", "hopping D_eo", "Schur complement" };
      for ( int h = 0; h < 2; h++ ) {
        cu_cmplx_PRECISION *y = h ? y_h : y_f;
        g.cuda_half_solve = h;
        g.cuda_half_coarse_smoother = h;
        cuda_safe_call( cudaMemset( y, 0, nv * sizeof( cu_cmplx_PRECISION ) ) );
        if ( t == 0 )
          cuda_coarse_self_couplings_PRECISION( y, x, op->num_even_sites, op->num_even_sites + op->num_odd_sites, op,
                                                lc );
        else if ( t == 1 )
          cuda_coarse_pn_hopping_term_PRECISION( y, x, op, _EVEN_SITES, -1, lc );
        else
          cuda_coarse_apply_schur_complement_PRECISION( y, x, op, lc );
        cuda_safe_call( cudaDeviceSynchronize() );
      }
      double d = ( t == 0 ) ? cuda_coarse_half_reldiff_PRECISION( y_h + n_even, y_f + n_even, n_odd )
                            : cuda_coarse_half_reldiff_PRECISION( y_h, y_f, n_even );
      printf0( "CUDA_HALF_TEST: depth %d, coarse %-18s || half - float || / || float || = %e\n", lc->depth, name[t],
               d );
    }
    cuda_safe_call( cudaFree( x ) );
    cuda_safe_call( cudaFree( y_f ) );
    cuda_safe_call( cudaFree( y_h ) );
  }
  g.cuda_half_solve = save;
  g.cuda_half_coarse_smoother = save_sm;
}
#endif

#ifdef CUDA_PIECE_BENCHMARK
/**
 * Benchmark of the pieces of a coarse level on the GPU (build with -DCUDA_PIECE_BENCHMARK), called by one
 * thread after the solve (buffers overwritten). in_h: host vector (inner sites) used as input; p: GMRES
 * struct of the odd-even smoother of the level (its b and x are overwritten). Timed with MPI_Wtime after a
 * barrier, t (ms, medians over reps): t[0] Schur complement, GPU vectors          t[4] Schur complement,
 * host vectors (with copies) t[1] coarse operator, GPU vectors           t[5] coarse operator, host vectors
 * (with copies) t[2] first + last step of the smoother      t[6] whole odd-even smoother, host vectors t[3]
 * GMRES of the smoother, GPU vectors          (cuda_coarse_solve_odd_even_PRECISION)  p: GMRES structure of
 * the odd-even smoother of the level (its b and x are overwritten).
 *
 * @param p solver structure
 * @param in_h host input vector (inner sites)
 * @param out_h host output vector
 * @param l level
 * @param reps number of repetitions
 * @param t output: the 7 medians in ms (see above)
 */
extern "C" void cuda_coarse_oddeven_PRECISION_bench( gmres_PRECISION_struct *p, vector_PRECISION in_h,
                                                     vector_PRECISION out_h, level_struct *l, int reps, double *t ) {

  operator_PRECISION_struct *op = &( l->oe_op_PRECISION ), *sop = &( l->s_PRECISION.op );
  const size_t inner = (size_t)l->inner_vector_size;
  std::vector<double> tm[7];
  auto median = []( std::vector<double> &v ) {
    std::sort( v.begin(), v.end() );
    return v[v.size() / 2];
  };

  if ( op->gmres_b_gpu == NULL ) {
    CUDA_MALLOC( op->gmres_b_gpu, cu_cmplx_PRECISION, l->vector_size );
    CUDA_MALLOC( op->gmres_x_gpu, cu_cmplx_PRECISION, l->vector_size );
    CUDA_MALLOC( op->gmres_r_gpu, cu_cmplx_PRECISION, l->vector_size );
  }
  cuda_safe_call( cudaMemcpy( op->coarse_in_gpu, in_h, inner * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );
  cuda_safe_call(
      cudaMemcpy( sop->coarse_in_gpu, in_h, inner * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );
  int igz = p->initial_guess_zero;

  for ( int r = 0; r < reps; r++ ) {
    double t0;
    MPI_Barrier( g.comm_cart );
    t0 = MPI_Wtime();
    cuda_coarse_apply_schur_complement_PRECISION( op->coarse_out_gpu, op->coarse_in_gpu, op, l );
    tm[0].push_back( 1e3 * ( MPI_Wtime() - t0 ) );

    MPI_Barrier( g.comm_cart );
    t0 = MPI_Wtime();
    cuda_apply_coarse_operator_PRECISION( sop->coarse_out_gpu, sop->coarse_in_gpu, sop, l );
    tm[1].push_back( 1e3 * ( MPI_Wtime() - t0 ) );

    // b = input; first step, GMRES, last step (as cuda_coarse_solve_odd_even_PRECISION, no copies)
    cuda_safe_call( cudaMemcpy( op->gmres_b_gpu, op->coarse_in_gpu, inner * sizeof( cu_cmplx_PRECISION ),
                                cudaMemcpyDeviceToDevice ) );
    MPI_Barrier( g.comm_cart );
    t0 = MPI_Wtime();
    cuda_coarse_solve_odd_even_prepare_PRECISION( op->gmres_x_gpu, op->gmres_b_gpu, op, l );
    double t_prep = 1e3 * ( MPI_Wtime() - t0 );
    p->initial_guess_zero = _NO_RES;
    MPI_Barrier( g.comm_cart );
    t0 = MPI_Wtime();
    cuda_coarse_gmres_PRECISION( p, op, l, op->gmres_x_gpu, op->gmres_b_gpu );
    tm[3].push_back( 1e3 * ( MPI_Wtime() - t0 ) );
    MPI_Barrier( g.comm_cart );
    t0 = MPI_Wtime();
    cuda_coarse_solve_odd_even_finish_PRECISION( op->gmres_x_gpu, op->gmres_b_gpu, op, l );
    tm[2].push_back( t_prep + 1e3 * ( MPI_Wtime() - t0 ) );

    MPI_Barrier( g.comm_cart );
    t0 = MPI_Wtime();
    cuda_coarse_apply_schur_complement_PRECISION_vectorwrapper( out_h, in_h, op, l, no_threading );
    tm[4].push_back( 1e3 * ( MPI_Wtime() - t0 ) );

    MPI_Barrier( g.comm_cart );
    t0 = MPI_Wtime();
    cuda_apply_coarse_operator_PRECISION_vectorwrapper( out_h, in_h, sop, l, no_threading );
    tm[5].push_back( 1e3 * ( MPI_Wtime() - t0 ) );

    memcpy( p->b, in_h, inner * sizeof( complex_PRECISION ) );
    p->initial_guess_zero = _NO_RES;
    MPI_Barrier( g.comm_cart );
    t0 = MPI_Wtime();
    cuda_coarse_solve_odd_even_PRECISION( p, op, l, no_threading );
    tm[6].push_back( 1e3 * ( MPI_Wtime() - t0 ) );
  }
  p->initial_guess_zero = igz;
  for ( int i = 0; i < 7; i++ ) t[i] = median( tm[i] );
}
#endif

#endif
