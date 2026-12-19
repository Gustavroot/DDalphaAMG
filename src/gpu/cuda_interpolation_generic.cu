/**
 * @file
 * Interpolation P and restriction P^dagger on the GPU, for both memory layouts of the operator (plain, and
 * the SSE layout with the test vectors in blocks of SIMD length), with unit tests against the CPU loops and
 * an optional benchmark (-DCUDA_INTERP_BENCHMARK).
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

extern "C" {

#define IMPORT_FROM_EXTERN_C
#include "main.h"
#undef IMPORT_FROM_EXTERN_C
}

#ifdef CUDA_OPT

// memory layout of l->is_PRECISION.op in this build
#if defined( SSE ) && defined( INTERPOLATION_OPERATOR_LAYOUT_OPTIMIZED_PRECISION )
static constexpr bool restrict_sse_layout_PRECISION = true;
#else
static constexpr bool restrict_sse_layout_PRECISION = false;
#endif


/**
 * SIMD block length of the SSE layout (unused for the plain layout)
 * @return the block length
 */
static int restrict_simd_length_PRECISION( void ) {
#ifdef SSE
  return SIMD_LENGTH_PRECISION;
#else
  return 1;
#endif
}


/**
 * number of complex entries of l->is_PRECISION.op, depending on its memory layout
 *
 * @param l level
 * @return the number of complex entries
 */
static size_t interpolation_op_size_PRECISION( level_struct *l ) {
#if defined( SSE ) && defined( INTERPOLATION_OPERATOR_LAYOUT_OPTIMIZED_PRECISION )
  return (size_t)OPERATOR_COMPONENT_OFFSET_PRECISION * (size_t)l->vector_size;
#else
  return (size_t)l->num_eig_vect * (size_t)l->inner_vector_size;
#endif
}


/**
 * reads entry (row, j) of the interpolation operator, where row = ((i*agg_sites + k)*2 + k1)*npev + k2
 * (same index as the fine vector phi) j   = test vector index
 *
 * @param op interpolation operator (GPU), in the layout selected by SSE_LAYOUT
 * @param row row of the operator (same index as the fine vector)
 * @param j test vector index
 * @param nev number of test vectors
 * @param vector_size stride of the test vectors in the SSE layout
 * @param S SIMD block length of the SSE layout
 * @param re output: real part
 * @param im output: imaginary part
 */
template <bool SSE_LAYOUT>
__device__ __forceinline__ void restrict_op_entry_PRECISION( const cu_cmplx_PRECISION *op, size_t row, int j, int nev,
                                                             size_t vector_size, int S, PRECISION *re, PRECISION *im ) {
  if ( SSE_LAYOUT ) {
    // SSE layout: test vectors in blocks of S, block jb starts at jb*S*vector_size;
    // each row stores [re_0 .. re_{S-1}, im_0 .. im_{S-1}]
    const PRECISION *opf = (const PRECISION *)op;
    size_t base = 2 * ( (size_t)( j / S ) * S * vector_size + (size_t)S * row );
    *re = opf[base + j % S];
    *im = opf[base + S + j % S];
  } else {
    // plain layout (interpolation_generic.c): interleaved complex numbers, test vector index fastest
    cu_cmplx_PRECISION o = op[row * nev + j];
    *re = cu_creal_PRECISION( o );
    *im = cu_cimag_PRECISION( o );
  }
}


/**
 * One CUDA block per (aggregate i, spin half k1): blockIdx.x = 2*i + k1 (= output offset / nev). threadIdx.x
 * = test vector j (nev padded to a multiple of 32), threadIdx.y = slice of the rows of the aggregate: each
 * thread sums rows y, y+Y, y+2Y, ...; the Y partial sums are then reduced in shared memory with a fixed tree
 * order (deterministic result).
 *
 * @param phi_c coarse vector (GPU), aggregates of this process
 * @param phi fine vector (GPU)
 * @param op interpolation operator (GPU), in the layout selected by SSE_LAYOUT
 * @param nev number of test vectors
 * @param npev number of variables per spin half and site (= nev on the coarse levels, 6 on the finest)
 * @param agg_sites number of lattice sites per aggregate
 * @param vector_size stride of the test vectors in the SSE layout
 * @param S SIMD block length of the SSE layout
 */
template <bool SSE_LAYOUT>
__global__ void cuda_restrict_PRECISION_kernel( cuda_vector_PRECISION phi_c, const cu_cmplx_PRECISION *phi,
                                                const cu_cmplx_PRECISION *op, int nev, int npev, int agg_sites,
                                                size_t vector_size, int S ) {

  extern __shared__ __align__( 16 ) unsigned char restrict_smem_PRECISION[];
  PRECISION *red_re = (PRECISION *)restrict_smem_PRECISION;
  PRECISION *red_im = red_re + blockDim.x * blockDim.y;

  const int j = threadIdx.x, y = threadIdx.y, X = blockDim.x, Y = blockDim.y;
  const int i = blockIdx.x / 2, k1 = blockIdx.x % 2;

  PRECISION re = 0, im = 0;

  if ( j < nev ) {
    const int n_rows = agg_sites * npev;
    // row = ((i*agg_sites + k)*2 + k1)*npev + k2 = row0 + k*2*npev + k2
    const size_t row0 = (size_t)i * agg_sites * 2 * npev + (size_t)k1 * npev;
#pragma unroll 4
    for ( int r = y; r < n_rows; r += Y ) {
      int k = r / npev, k2 = r - k * npev;
      size_t row = row0 + (size_t)k * 2 * npev + k2;
      cu_cmplx_PRECISION p = phi[row];
      PRECISION p_re = cu_creal_PRECISION( p ), p_im = cu_cimag_PRECISION( p ), o_re, o_im;
      restrict_op_entry_PRECISION<SSE_LAYOUT>( op, row, j, nev, vector_size, S, &o_re, &o_im );
      // phi * conj(op)
      re += p_re * o_re + p_im * o_im;
      im += p_im * o_re - p_re * o_im;
    }
  }

  red_re[y * X + j] = re;
  red_im[y * X + j] = im;
  __syncthreads();

  for ( int s = Y / 2; s > 0; s >>= 1 ) {
    if ( y < s ) {
      red_re[y * X + j] += red_re[( y + s ) * X + j];
      red_im[y * X + j] += red_im[( y + s ) * X + j];
    }
    __syncthreads();
  }

  if ( y == 0 && j < nev ) phi_c[(size_t)blockIdx.x * nev + j] = make_cu_cmplx_PRECISION( red_re[j], red_im[j] );
}


/**
 * Interpolation phi (+)= P phi_c. One thread per row of the fine vector: phi[row] (+)= sum_j op(row, j) *
 * phi_c[(2*i + k1)*nev + j]      (no complex conjugate) with row = ((i*agg_sites + k)*2 + k1)*npev + k2
 * (aggregate i, site k, spin half k1). add = 0: phi = P phi_c (interpolate3_PRECISION), add = 1: phi += P
 * phi_c (interpolate_PRECISION). The sum over j runs in increasing j, as in the plain CPU loop.
 *
 * @param phi fine vector (GPU)
 * @param phi_c coarse vector (GPU), aggregates of this process
 * @param op interpolation operator (GPU), in the layout selected by SSE_LAYOUT
 * @param nev number of test vectors
 * @param npev number of variables per spin half and site (= nev on the coarse levels, 6 on the finest)
 * @param agg_sites number of lattice sites per aggregate
 * @param n_rows number of rows of the fine vector
 * @param vector_size stride of the test vectors in the SSE layout
 * @param S SIMD block length of the SSE layout
 * @param add 0: phi = P phi_c, 1: phi += P phi_c
 */
template <bool SSE_LAYOUT>
__global__ void cuda_interpolate_PRECISION_kernel( cuda_vector_PRECISION phi, const cu_cmplx_PRECISION *phi_c,
                                                   const cu_cmplx_PRECISION *op, int nev, int npev, int agg_sites,
                                                   size_t n_rows, size_t vector_size, int S, int add ) {

  const size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ( row >= n_rows ) return;

  const size_t b = row / npev; // = (i*agg_sites + k)*2 + k1
  const int k1 = (int)( b % 2 );
  const size_t i = b / ( 2 * (size_t)agg_sites );
  const cu_cmplx_PRECISION *pc = phi_c + ( 2 * i + k1 ) * nev;

  PRECISION re = 0, im = 0;
  if ( SSE_LAYOUT ) {
    // SSE layout: test vectors in blocks of S, block jb starts at jb*S*vector_size;
    // each row stores [re_0 .. re_{S-1}, im_0 .. im_{S-1}]
    const PRECISION *opf = (const PRECISION *)op;
    for ( int jb = 0; jb * S < nev; jb++ ) {
      const PRECISION *o = opf + 2 * ( (size_t)jb * S * vector_size + (size_t)S * row );
      for ( int jj = 0; jj < S && jb * S + jj < nev; jj++ ) {
        PRECISION o_re = o[jj], o_im = o[S + jj];
        cu_cmplx_PRECISION c = pc[jb * S + jj];
        PRECISION c_re = cu_creal_PRECISION( c ), c_im = cu_cimag_PRECISION( c );
        // op * phi_c
        re += o_re * c_re - o_im * c_im;
        im += o_re * c_im + o_im * c_re;
      }
    }
  } else {
    // plain layout (interpolation_generic.c): interleaved complex numbers, test vector index fastest
    const cu_cmplx_PRECISION *o = op + row * nev;
    for ( int j = 0; j < nev; j++ ) {
      cu_cmplx_PRECISION oo = o[j], c = pc[j];
      PRECISION o_re = cu_creal_PRECISION( oo ), o_im = cu_cimag_PRECISION( oo ), c_re = cu_creal_PRECISION( c ),
                c_im = cu_cimag_PRECISION( c );
      re += o_re * c_re - o_im * c_im;
      im += o_re * c_im + o_im * c_re;
    }
  }

  if ( add ) {
    cu_cmplx_PRECISION p = phi[row];
    re += cu_creal_PRECISION( p );
    im += cu_cimag_PRECISION( p );
  }
  phi[row] = make_cu_cmplx_PRECISION( re, im );
}


/**
 * number of SMs of the current device (queried once)
 * @return the number of SMs
 */
static int restrict_num_sms_PRECISION( void ) {
  static int num_sms = 0;
  if ( num_sms == 0 ) {
    int dev;
    cuda_safe_call( cudaGetDevice( &dev ) );
    cuda_safe_call( cudaDeviceGetAttribute( &num_sms, cudaDevAttrMultiProcessorCount, dev ) );
  }
  return num_sms;
}


/**
 * launches the restriction kernel for the given operator layout
 *
 * @param phi_c_gpu coarse vector (GPU)
 * @param phi_gpu fine vector (GPU)
 * @param op_gpu interpolation operator (GPU)
 * @param l level
 */
template <bool SSE_LAYOUT>
static void cuda_restrict_PRECISION_launch( cuda_vector_PRECISION phi_c_gpu, const cu_cmplx_PRECISION *phi_gpu,
                                            const cu_cmplx_PRECISION *op_gpu, level_struct *l ) {

  int num_agg = l->is_PRECISION.num_agg, nev = l->num_eig_vect, npev = l->num_lattice_site_var / 2,
      agg_sites = l->num_inner_lattice_sites / num_agg, n_rows = agg_sites * npev;

  // block shape: X = nev padded to a multiple of 32, Y = power of 2 with X*Y <= 1024,
  // at least 4, grown until the grid fills ~2048 threads per SM (or Y reaches the number of rows)
  int X = ( ( nev + 31 ) / 32 ) * 32;
  if ( X > 1024 ) {
    fprintf( stderr, "cuda_restrict_PRECISION: num_eig_vect=%d too large for one block\n", nev );
    MPI_Abort( MPI_COMM_WORLD, 1 );
  }
  int y_max = 1024 / X;
  long target = 2048L * restrict_num_sms_PRECISION();
  int Y = 1;
  while ( 2 * Y <= y_max && ( Y < 4 || ( (long)2 * num_agg * X * Y < target && Y < n_rows ) ) ) Y *= 2;

  dim3 block( X, Y );
  int nr_blocks = 2 * num_agg;
  size_t smem = 2 * (size_t)X * Y * sizeof( PRECISION );

  cuda_restrict_PRECISION_kernel<SSE_LAYOUT><<<nr_blocks, block, smem>>>(
      phi_c_gpu, phi_gpu, op_gpu, nev, npev, agg_sites, (size_t)l->vector_size, restrict_simd_length_PRECISION() );
  cuda_check_error( _SOFT_CHECK );
}


/**
 * launches the interpolation kernel for the given operator layout (one thread per fine row)
 *
 * @param phi_gpu fine vector (GPU)
 * @param phi_c_gpu coarse vector (GPU)
 * @param op_gpu interpolation operator (GPU)
 * @param l level
 * @param add 0: phi = P phi_c, 1: phi += P phi_c
 */
template <bool SSE_LAYOUT>
static void cuda_interpolate_PRECISION_launch( cuda_vector_PRECISION phi_gpu, const cu_cmplx_PRECISION *phi_c_gpu,
                                               const cu_cmplx_PRECISION *op_gpu, level_struct *l, int add ) {

  int num_agg = l->is_PRECISION.num_agg, nev = l->num_eig_vect, npev = l->num_lattice_site_var / 2,
      agg_sites = l->num_inner_lattice_sites / num_agg;
  size_t n_rows = (size_t)l->inner_vector_size;

  const int threads = 256;
  unsigned int nr_blocks = (unsigned int)( ( n_rows + threads - 1 ) / threads );

  cuda_interpolate_PRECISION_kernel<SSE_LAYOUT><<<nr_blocks, threads>>>( phi_gpu, phi_c_gpu, op_gpu, nev, npev,
                                                                         agg_sites, n_rows, (size_t)l->vector_size,
                                                                         restrict_simd_length_PRECISION(), add );
  cuda_check_error( _SOFT_CHECK );
}


#if defined( CUDA_RESTRICT_TEST ) || defined( CUDA_INTERP_TEST )

/**
 * entry (row, j) of the host operator, read in the native layout of this build
 *
 * @param opf host operator, as reals
 * @param row row of the operator (same index as the fine vector)
 * @param j test vector index
 * @param nev number of test vectors
 * @param vector_size stride of the test vectors in the SSE layout
 * @param S SIMD block length of the SSE layout
 * @param re output: real part
 * @param im output: imaginary part
 */
static void host_op_entry_PRECISION( const PRECISION *opf, size_t row, int j, int nev, size_t vector_size, int S,
                                     PRECISION *re, PRECISION *im ) {
  if ( restrict_sse_layout_PRECISION ) {
    size_t base = 2 * ( (size_t)( j / S ) * S * vector_size + (size_t)S * row );
    *re = opf[base + j % S];
    *im = opf[base + S + j % S];
  } else {
    *re = opf[2 * ( row * nev + j )];
    *im = opf[2 * ( row * nev + j ) + 1];
  }
}

/**
 * host copy of the operator in the plain layout op_plain[row*nev + j] (2 reals per entry)
 *
 * @param l level
 * @return the plain copy (to be freed by the caller)
 */
static PRECISION *host_op_plain_PRECISION( level_struct *l ) {
  size_t n_rows = (size_t)l->inner_vector_size;
  int nev = l->num_eig_vect, S = restrict_simd_length_PRECISION();
  const PRECISION *opf = (const PRECISION *)l->is_PRECISION.op;
  PRECISION *op_plain = (PRECISION *)malloc( 2 * n_rows * nev * sizeof( PRECISION ) );
  if ( op_plain == NULL ) {
    fprintf( stderr, "cuda interpolation test: host allocation failed\n" );
    MPI_Abort( MPI_COMM_WORLD, 1 );
  }
  for ( size_t row = 0; row < n_rows; row++ )
    for ( int j = 0; j < nev; j++ )
      host_op_entry_PRECISION( opf, row, j, nev, (size_t)l->vector_size, S, &op_plain[2 * ( row * nev + j )],
                               &op_plain[2 * ( row * nev + j ) + 1] );
  return op_plain;
}

#endif


#ifdef CUDA_RESTRICT_TEST

// one test per level (indexed by depth)
static int restrict_tested_PRECISION[64] = { 0 };

/**
 * Unit test of the plain-layout kernel (the one used in builds without SSE): 1. converts the host operator
 * to the plain layout of interpolation_generic.c 2. computes the restriction on the CPU with the loop of
 * interpolation_generic.c 3. runs the plain-layout instance of the GPU kernel 4. compares both GPU results
 * (plain-layout test and production) with the CPU reference Expects phi already uploaded to
 * l->is_PRECISION.eta_gpu and the production result in the transfer buffer.
 *
 * @param phi fine vector (host) of the call
 * @param l level
 */
static void cuda_restrict_PRECISION_plain_layout_test( vector_PRECISION phi, level_struct *l ) {

  int num_agg = l->is_PRECISION.num_agg, nev = l->num_eig_vect, npev = l->num_lattice_site_var / 2,
      agg_sites = l->num_inner_lattice_sites / num_agg, S = restrict_simd_length_PRECISION();
  size_t n_rows = (size_t)l->inner_vector_size, n_coarse = (size_t)num_agg * 2 * nev, n_op = n_rows * nev;

  const PRECISION *opf = (const PRECISION *)l->is_PRECISION.op;
  const PRECISION *phif = (const PRECISION *)phi;
  const PRECISION *prod = (const PRECISION *)l->next_level->gs_PRECISION.transfer_buffer;

  PRECISION *op_plain = (PRECISION *)malloc( 2 * n_op * sizeof( PRECISION ) );
  PRECISION *ref = (PRECISION *)malloc( 2 * n_coarse * sizeof( PRECISION ) );
  PRECISION *res_gpu = (PRECISION *)malloc( 2 * n_coarse * sizeof( PRECISION ) );
  if ( op_plain == NULL || ref == NULL || res_gpu == NULL ) {
    fprintf( stderr, "restrict test: host allocation failed\n" );
    MPI_Abort( MPI_COMM_WORLD, 1 );
  }

  // 1. operator in the plain layout: op_plain[row*nev + j]
  for ( size_t row = 0; row < n_rows; row++ )
    for ( int j = 0; j < nev; j++ )
      host_op_entry_PRECISION( opf, row, j, nev, (size_t)l->vector_size, S, &op_plain[2 * ( row * nev + j )],
                               &op_plain[2 * ( row * nev + j ) + 1] );

  // 2. CPU reference: restriction loop of interpolation_generic.c (real arithmetic)
  int sign = 1;
  for ( int i = 0; i < num_agg; i++ ) {
    const PRECISION *phi_pt = phif + 2 * (size_t)i * 2 * npev * agg_sites;
    PRECISION *phi_c_pt = ref + 2 * (size_t)i * 2 * nev;
    const PRECISION *op_pt = op_plain + 2 * (size_t)i * 2 * nev * npev * agg_sites;

    for ( int j = 0; j < 2 * nev; j++ ) {
      phi_c_pt[2 * j] = 0;
      phi_c_pt[2 * j + 1] = 0;
    }

    for ( int k = 0; k < agg_sites; k++ ) {
      for ( int k1 = 0; k1 < 2; k1++ ) {
        for ( int k2 = 0; k2 < npev; k2++ ) {
          for ( int j = 0; j < nev; j++ ) {
            // phi * conj(op)
            phi_c_pt[2 * j] += phi_pt[0] * op_pt[0] + phi_pt[1] * op_pt[1];
            phi_c_pt[2 * j + 1] += phi_pt[1] * op_pt[0] - phi_pt[0] * op_pt[1];
            op_pt += 2;
          }
          phi_pt += 2;
        }
        phi_c_pt += 2 * sign * nev;
        sign *= -1;
      }
    }
  }

  // 3. GPU: plain-layout instance of the production kernel
  cu_cmplx_PRECISION *op_plain_gpu = NULL, *phi_c_test_gpu = NULL;
  cuda_safe_call( cudaMalloc( (void **)&op_plain_gpu, n_op * sizeof( cu_cmplx_PRECISION ) ) );
  cuda_safe_call( cudaMalloc( (void **)&phi_c_test_gpu, n_coarse * sizeof( cu_cmplx_PRECISION ) ) );
  cuda_safe_call( cudaMemcpy( op_plain_gpu, op_plain, n_op * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );
  cuda_restrict_PRECISION_launch<false>( phi_c_test_gpu, l->is_PRECISION.eta_gpu, op_plain_gpu, l );
  cuda_safe_call(
      cudaMemcpy( res_gpu, phi_c_test_gpu, n_coarse * sizeof( cu_cmplx_PRECISION ), cudaMemcpyDeviceToHost ) );
  cuda_safe_call( cudaFree( op_plain_gpu ) );
  cuda_safe_call( cudaFree( phi_c_test_gpu ) );

  // 4. compare (max abs difference relative to the max abs entry of the reference)
  double max_ref = 0, diff_plain = 0, diff_prod = 0;
  for ( size_t m = 0; m < 2 * n_coarse; m++ ) {
    max_ref = fmax( max_ref, fabs( (double)ref[m] ) );
    diff_plain = fmax( diff_plain, fabs( (double)res_gpu[m] - (double)ref[m] ) );
    diff_prod = fmax( diff_prod, fabs( (double)prod[m] - (double)ref[m] ) );
  }
  if ( max_ref > 0 ) {
    diff_plain /= max_ref;
    diff_prod /= max_ref;
  }

  double tol = ( sizeof( PRECISION ) == sizeof( float ) ) ? 1e-4 : 1e-10;
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  printf( "[rank %d] restrict test (depth %d, %s, build layout: %s):\n"
          "[rank %d]   plain-layout GPU kernel vs CPU reference: max rel. diff = %.3e  %s\n"
          "[rank %d]   production GPU kernel   vs CPU reference: max rel. diff = %.3e  %s\n",
          rank, l->depth, ( sizeof( PRECISION ) == sizeof( float ) ) ? "float" : "double",
          restrict_sse_layout_PRECISION ? "SSE" : "plain", rank, diff_plain, ( diff_plain < tol ) ? "PASS" : "FAIL",
          rank, diff_prod, ( diff_prod < tol ) ? "PASS" : "FAIL" );
  fflush( stdout );

  free( op_plain );
  free( ref );
  free( res_gpu );
}

#endif // CUDA_RESTRICT_TEST


#ifdef CUDA_INTERP_TEST

// one test per level and variant (indexed by depth, add)
static int interp_tested_PRECISION[64][2] = { { 0 } };

/**
 * Unit test of the interpolation (once per depth and variant): 1. CPU reference with the loop of
 * interpolation_generic.c (plain layout, double accumulation) 2. plain-layout instance of the GPU kernel 3.
 * compares both GPU results (plain-layout test and production, phi_out) with the reference phi_in: copy of
 * phi before the call (used when add = 1); phi_c: distributed coarse vector (transfer buffer), already on
 * the GPU in l->is_PRECISION.phi_c_gpu.
 *
 * @param phi_in copy of phi before the call (used when add = 1)
 * @param phi_out result of the production call
 * @param add 0: phi = P phi_c, 1: phi += P phi_c
 * @param l level
 */
static void cuda_interpolate_PRECISION_test( const cu_cmplx_PRECISION *phi_in, vector_PRECISION phi_out, int add,
                                             level_struct *l ) {

  int num_agg = l->is_PRECISION.num_agg, nev = l->num_eig_vect, npev = l->num_lattice_site_var / 2,
      agg_sites = l->num_inner_lattice_sites / num_agg;
  size_t n_rows = (size_t)l->inner_vector_size;

  PRECISION *op_plain = host_op_plain_PRECISION( l );
  const PRECISION *pc = (const PRECISION *)l->next_level->gs_PRECISION.transfer_buffer;
  const PRECISION *pin = (const PRECISION *)phi_in;
  const PRECISION *pout = (const PRECISION *)phi_out;
  PRECISION *ref = (PRECISION *)malloc( 2 * n_rows * sizeof( PRECISION ) );
  PRECISION *res_gpu = (PRECISION *)malloc( 2 * n_rows * sizeof( PRECISION ) );
  if ( ref == NULL || res_gpu == NULL ) {
    fprintf( stderr, "interpolate test: host allocation failed\n" );
    MPI_Abort( MPI_COMM_WORLD, 1 );
  }

  // 1. CPU reference: loop of interpolation_generic.c
  for ( int i = 0; i < num_agg; i++ )
    for ( int k = 0; k < agg_sites; k++ )
      for ( int k1 = 0; k1 < 2; k1++ )
        for ( int k2 = 0; k2 < npev; k2++ ) {
          size_t row = ( ( (size_t)i * agg_sites + k ) * 2 + k1 ) * npev + k2;
          const PRECISION *c = pc + 2 * ( (size_t)2 * i + k1 ) * nev;
          double re = add ? pin[2 * row] : 0, im = add ? pin[2 * row + 1] : 0;
          for ( int j = 0; j < nev; j++ ) {
            double o_re = op_plain[2 * ( row * nev + j )], o_im = op_plain[2 * ( row * nev + j ) + 1];
            re += o_re * c[2 * j] - o_im * c[2 * j + 1];
            im += o_re * c[2 * j + 1] + o_im * c[2 * j];
          }
          ref[2 * row] = (PRECISION)re;
          ref[2 * row + 1] = (PRECISION)im;
        }

  // 2. GPU: plain-layout instance of the production kernel
  cu_cmplx_PRECISION *op_plain_gpu = NULL, *phi_test_gpu = NULL;
  cuda_safe_call( cudaMalloc( (void **)&op_plain_gpu, n_rows * nev * sizeof( cu_cmplx_PRECISION ) ) );
  cuda_safe_call( cudaMalloc( (void **)&phi_test_gpu, n_rows * sizeof( cu_cmplx_PRECISION ) ) );
  cuda_safe_call(
      cudaMemcpy( op_plain_gpu, op_plain, n_rows * nev * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );
  cuda_safe_call( cudaMemcpy( phi_test_gpu, phi_in, n_rows * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );
  cuda_interpolate_PRECISION_launch<false>( phi_test_gpu, l->is_PRECISION.phi_c_gpu, op_plain_gpu, l, add );
  cuda_safe_call( cudaMemcpy( res_gpu, phi_test_gpu, n_rows * sizeof( cu_cmplx_PRECISION ), cudaMemcpyDeviceToHost ) );
  cuda_safe_call( cudaFree( op_plain_gpu ) );
  cuda_safe_call( cudaFree( phi_test_gpu ) );

  // 3. compare (max abs difference relative to the max abs entry of the reference)
  double max_ref = 0, diff_plain = 0, diff_prod = 0;
  for ( size_t m = 0; m < 2 * n_rows; m++ ) {
    max_ref = fmax( max_ref, fabs( (double)ref[m] ) );
    diff_plain = fmax( diff_plain, fabs( (double)res_gpu[m] - (double)ref[m] ) );
    diff_prod = fmax( diff_prod, fabs( (double)pout[m] - (double)ref[m] ) );
  }
  if ( max_ref > 0 ) {
    diff_plain /= max_ref;
    diff_prod /= max_ref;
  }

  double tol = ( sizeof( PRECISION ) == sizeof( float ) ) ? 1e-4 : 1e-10;
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  printf( "[rank %d] interpolate test (depth %d, %s, %s, build layout: %s):\n"
          "[rank %d]   plain-layout GPU kernel vs CPU reference: max rel. diff = %.3e  %s\n"
          "[rank %d]   production GPU kernel   vs CPU reference: max rel. diff = %.3e  %s\n",
          rank, l->depth, add ? "phi += P phi_c" : "phi = P phi_c",
          ( sizeof( PRECISION ) == sizeof( float ) ) ? "float" : "double",
          restrict_sse_layout_PRECISION ? "SSE" : "plain", rank, diff_plain, ( diff_plain < tol ) ? "PASS" : "FAIL",
          rank, diff_prod, ( diff_prod < tol ) ? "PASS" : "FAIL" );
  fflush( stdout );

  free( op_plain );
  free( ref );
  free( res_gpu );
}

#endif // CUDA_INTERP_TEST


/**
 * GPU part of interpolation_PRECISION_alloc: the device buffers are allocated at the first copy of the
 * operator (cuda_interpolation_PRECISION_op_to_gpu), when their sizes are final
 *
 * @param l level
 */
extern "C" void cuda_interpolation_PRECISION_alloc( level_struct *l ) {
  l->is_PRECISION.op_gpu = NULL;
  l->is_PRECISION.phi_gpu = NULL;
  l->is_PRECISION.phi_c_gpu = NULL;
  l->is_PRECISION.eta_gpu = NULL;
  l->is_PRECISION.phi_gpu_host = NULL;
  l->is_PRECISION.eta_gpu_host = NULL;
  l->is_PRECISION.oe_perm_gpu = NULL;
  l->is_PRECISION.eta_preloaded_host = NULL;
  l->is_PRECISION.eta_host_stale = NULL;
  l->is_PRECISION.keep_phi_on_gpu = 0;
  l->is_PRECISION.phi_result_host = NULL;
  l->is_PRECISION.defer_phi_copy = 0;
  l->is_PRECISION.phi_host_stale = NULL;
}


/**
 * copies l->is_PRECISION.op to the GPU (allocates device buffers at first call) to be called by one thread
 * only, once the operator is final
 *
 * @param l level
 */
extern "C" void cuda_interpolation_PRECISION_op_to_gpu( level_struct *l ) {

  size_t op_size = interpolation_op_size_PRECISION( l ), n_fine = (size_t)l->inner_vector_size,
         n_coarse = (size_t)l->is_PRECISION.num_agg * 2 * l->num_eig_vect;

  if ( l->is_PRECISION.op_gpu == NULL ) {
    cuda_safe_call( cudaMalloc( (void **)&( l->is_PRECISION.op_gpu ), op_size * sizeof( cu_cmplx_PRECISION ) ) );
    cuda_safe_call( cudaMalloc( (void **)&( l->is_PRECISION.phi_gpu ), n_fine * sizeof( cu_cmplx_PRECISION ) ) );
    cuda_safe_call( cudaMalloc( (void **)&( l->is_PRECISION.phi_c_gpu ), n_coarse * sizeof( cu_cmplx_PRECISION ) ) );
    cuda_safe_call( cudaMalloc( (void **)&( l->is_PRECISION.eta_gpu ), n_fine * sizeof( cu_cmplx_PRECISION ) ) );
  }
  // the operator has changed: no vector on the GPU belongs to the current hierarchy any more
  l->is_PRECISION.phi_gpu_host = NULL;
  l->is_PRECISION.eta_gpu_host = NULL;
  l->is_PRECISION.eta_preloaded_host = NULL;
  l->is_PRECISION.eta_host_stale = NULL;

  cuda_safe_call( cudaMemcpy( l->is_PRECISION.op_gpu, l->is_PRECISION.op, op_size * sizeof( cu_cmplx_PRECISION ),
                              cudaMemcpyHostToDevice ) );
}


/**
 * Frees the device buffers of the interpolation of level l.
 *
 * @param l level
 */
extern "C" void cuda_interpolation_PRECISION_free( level_struct *l ) {

  if ( l->is_PRECISION.op_gpu != NULL ) {
    cuda_safe_call( cudaFree( l->is_PRECISION.op_gpu ) );
    cuda_safe_call( cudaFree( l->is_PRECISION.phi_gpu ) );
    cuda_safe_call( cudaFree( l->is_PRECISION.phi_c_gpu ) );
    cuda_safe_call( cudaFree( l->is_PRECISION.eta_gpu ) );
    l->is_PRECISION.op_gpu = NULL;
    l->is_PRECISION.phi_gpu = NULL;
    l->is_PRECISION.phi_c_gpu = NULL;
    l->is_PRECISION.eta_gpu = NULL;
  }
  if ( l->is_PRECISION.oe_perm_gpu != NULL ) {
    cuda_safe_call( cudaFree( l->is_PRECISION.oe_perm_gpu ) );
    l->is_PRECISION.oe_perm_gpu = NULL;
  }
  l->is_PRECISION.phi_gpu_host = NULL;
  l->is_PRECISION.eta_gpu_host = NULL;
  l->is_PRECISION.eta_preloaded_host = NULL;
  l->is_PRECISION.eta_host_stale = NULL;
  l->is_PRECISION.keep_phi_on_gpu = 0;
  l->is_PRECISION.phi_result_host = NULL;
  l->is_PRECISION.defer_phi_copy = 0;
  l->is_PRECISION.phi_host_stale = NULL;
}


/**
 * Restriction on GPU vectors: phi_c_gpu = P^dagger phi_gpu, for the aggregates of this process (before the
 * gather to the coarse-level processes). phi_gpu in the ordering of the host vectors of level l. Kernel on
 * the default stream, not synchronised. One thread only.
 *
 * @param phi_c_gpu coarse vector (GPU)
 * @param phi_gpu fine vector (GPU)
 * @param l level
 */
extern "C" void cuda_restrict_PRECISION( cuda_vector_PRECISION phi_c_gpu, cuda_vector_PRECISION phi_gpu,
                                         level_struct *l ) {
  cuda_restrict_PRECISION_launch<restrict_sse_layout_PRECISION>( phi_c_gpu, phi_gpu, l->is_PRECISION.op_gpu, l );
}


/**
 * Interpolation on GPU vectors: phi_gpu = P phi_c_gpu (add = 0) or phi_gpu += P phi_c_gpu (add = 1),
 * phi_c_gpu for the aggregates of this process (after the distribution from the coarse-level processes).
 * Kernel on the default stream, not synchronised. One thread only.
 *
 * @param phi_gpu fine vector (GPU)
 * @param phi_c_gpu coarse vector (GPU)
 * @param l level
 * @param add 0: phi = P phi_c, 1: phi += P phi_c
 */
extern "C" void cuda_interpolate_PRECISION( cuda_vector_PRECISION phi_gpu, cuda_vector_PRECISION phi_c_gpu,
                                            level_struct *l, int add ) {
  cuda_interpolate_PRECISION_launch<restrict_sse_layout_PRECISION>( phi_gpu, phi_c_gpu, l->is_PRECISION.op_gpu, l,
                                                                    add );
}


/**
 * GPU version of restrict_PRECISION for host vectors (called by restrict_PRECISION in
 * proxies/interpolation_proxy_generic.c): copy of phi to the GPU, cuda_restrict_PRECISION, copy of the
 * result to the host, gather to the coarse-level processes (MPI, on the CPU)
 *
 * @param phi_c coarse vector (host), result on the coarse-level processes
 * @param phi fine vector (host)
 * @param l level
 * @param threading thread information
 */
extern "C" void cuda_restrict_PRECISION_vectorwrapper( vector_PRECISION phi_c, vector_PRECISION phi, level_struct *l,
                                                       struct Thread *threading ) {

  SYNC_CORES( threading )
  SYNC_HYPERTHREADS( threading )

  PROF_PRECISION_START( _PR, threading );

  START_LOCKED_MASTER( threading )

  size_t n_fine = (size_t)l->inner_vector_size, n_coarse = (size_t)l->is_PRECISION.num_agg * 2 * l->num_eig_vect;

  if ( l->is_PRECISION.op_gpu == NULL ) {
    fprintf( stderr, "cuda_restrict_PRECISION_vectorwrapper: interpolation operator not on GPU (depth=%d)\n",
             l->depth );
    MPI_Abort( MPI_COMM_WORLD, 1 );
  }

  // the input stays in eta_gpu for the depth-0 smoother (see cuda_solve_oddeven_PRECISION_resident)
  if ( l->is_PRECISION.eta_preloaded_host == phi ) {
    // already written into eta_gpu by the outer FGMRES on the GPU: no copy, the host vector is stale
    l->is_PRECISION.eta_host_stale = phi;
  } else {
    cuda_safe_call(
        cudaMemcpy( l->is_PRECISION.eta_gpu, phi, n_fine * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );
    l->is_PRECISION.eta_host_stale = NULL;
  }
  l->is_PRECISION.eta_preloaded_host = NULL;

  cuda_restrict_PRECISION( l->is_PRECISION.phi_c_gpu, l->is_PRECISION.eta_gpu, l );
  l->is_PRECISION.eta_gpu_host = phi;
  l->is_PRECISION.phi_gpu_host = NULL; // the interpolation of this cycle comes after

  // synchronous copy on the default stream: waits for the kernel to finish
  cuda_safe_call( cudaMemcpy( l->next_level->gs_PRECISION.transfer_buffer, l->is_PRECISION.phi_c_gpu,
                              n_coarse * sizeof( cu_cmplx_PRECISION ), cudaMemcpyDeviceToHost ) );

#ifdef CUDA_RESTRICT_TEST
  if ( l->depth < 64 && !restrict_tested_PRECISION[l->depth] ) {
    restrict_tested_PRECISION[l->depth] = 1;
    cuda_restrict_PRECISION_plain_layout_test( phi, l );
  }
#endif

  // distribution to the coarse-level processes stays on the CPU (MPI)
  vector_PRECISION_gather( phi_c, l->next_level->gs_PRECISION.transfer_buffer, l->next_level );

  END_LOCKED_MASTER( threading )

  PROF_PRECISION_STOP( _PR, 1, threading );
}


/**
 * GPU version of interpolate_PRECISION (add = 1, phi += P phi_c) and interpolate3_PRECISION (add = 0, phi =
 * P phi_c) for host vectors: distribution from the coarse-level processes (MPI, on the CPU), copies to the
 * GPU, cuda_interpolate_PRECISION, copy of the result to the host
 *
 * @param phi fine vector (host)
 * @param phi_c coarse vector (host)
 * @param l level
 * @param threading thread information
 * @param add 0: phi = P phi_c, 1: phi += P phi_c
 */
static void cuda_interpolate_PRECISION_host( vector_PRECISION phi, vector_PRECISION phi_c, level_struct *l,
                                             struct Thread *threading, int add ) {

  // phi may have been written by all threads (add = 1)
  SYNC_CORES( threading )
  SYNC_HYPERTHREADS( threading )

  PROF_PRECISION_START( _PR, threading );

  START_LOCKED_MASTER( threading )

  size_t n_fine = (size_t)l->inner_vector_size, n_coarse = (size_t)l->is_PRECISION.num_agg * 2 * l->num_eig_vect;

  if ( l->is_PRECISION.op_gpu == NULL ) {
    fprintf( stderr, "cuda_interpolate_PRECISION_vectorwrapper: interpolation operator not on GPU (depth=%d)\n",
             l->depth );
    MPI_Abort( MPI_COMM_WORLD, 1 );
  }

  // distribution from the coarse-level processes stays on the CPU (MPI)
  vector_PRECISION_distribute( l->next_level->gs_PRECISION.transfer_buffer, phi_c, l->next_level );

#ifdef CUDA_INTERP_TEST
  cu_cmplx_PRECISION *phi_in = NULL;
  int do_test = ( l->depth < 64 && !interp_tested_PRECISION[l->depth][add ? 1 : 0] );
  if ( do_test ) {
    interp_tested_PRECISION[l->depth][add ? 1 : 0] = 1;
    phi_in = (cu_cmplx_PRECISION *)malloc( n_fine * sizeof( cu_cmplx_PRECISION ) );
    if ( phi_in == NULL ) {
      fprintf( stderr, "interpolate test: host allocation failed\n" );
      MPI_Abort( MPI_COMM_WORLD, 1 );
    }
    memcpy( phi_in, phi, n_fine * sizeof( cu_cmplx_PRECISION ) );
  }
#endif

  cuda_safe_call( cudaMemcpy( l->is_PRECISION.phi_c_gpu, l->next_level->gs_PRECISION.transfer_buffer,
                              n_coarse * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );
  if ( add )
    cuda_safe_call(
        cudaMemcpy( l->is_PRECISION.phi_gpu, phi, n_fine * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );

  cuda_interpolate_PRECISION( l->is_PRECISION.phi_gpu, l->is_PRECISION.phi_c_gpu, l, add );

  // the outer FGMRES on the GPU asks for phi = P phi_c only on the GPU (defer_phi_copy): the depth-0
  // smoother on the GPU takes it from phi_gpu, and cuda_smoother_resident_PRECISION_check copies it
  // to the host if the smoother runs on the host vectors
  int skip_copy = ( l->is_PRECISION.defer_phi_copy && !add );
#ifdef CUDA_INTERP_TEST
  if ( do_test ) skip_copy = 0; // the test compares the host result
#endif
  l->is_PRECISION.defer_phi_copy = 0;
  if ( skip_copy ) {
    cuda_safe_call( cudaDeviceSynchronize() );
    l->is_PRECISION.phi_host_stale = phi;
  } else {
    // synchronous copy on the default stream: waits for the kernel to finish
    cuda_safe_call(
        cudaMemcpy( phi, l->is_PRECISION.phi_gpu, n_fine * sizeof( cu_cmplx_PRECISION ), cudaMemcpyDeviceToHost ) );
    l->is_PRECISION.phi_host_stale = NULL;
  }
  // the result stays in phi_gpu for the depth-0 smoother (see cuda_solve_oddeven_PRECISION_resident)
  l->is_PRECISION.phi_gpu_host = phi;

#ifdef CUDA_INTERP_TEST
  if ( do_test ) {
    cuda_interpolate_PRECISION_test( phi_in, phi, add, l );
    free( phi_in );
  }
#endif

  END_LOCKED_MASTER( threading )

  PROF_PRECISION_STOP( _PR, 1, threading );
}


/**
 * called by interpolate_PRECISION and interpolate3_PRECISION in proxies/interpolation_proxy_generic.c : phi
 * += P phi_c on host vectors (cuda_interpolate_PRECISION_host with add = 1).
 *
 * @param phi fine vector (host), updated
 * @param phi_c coarse vector (host)
 * @param l level
 * @param threading thread information
 */
extern "C" void cuda_interpolate_PRECISION_vectorwrapper( vector_PRECISION phi, vector_PRECISION phi_c, level_struct *l,
                                                          struct Thread *threading ) {
  cuda_interpolate_PRECISION_host( phi, phi_c, l, threading, 1 ); // phi += P phi_c
}

/**
 * called by interpolate3_PRECISION in proxies/interpolation_proxy_generic.c: phi = P phi_c on host vectors
 * (cuda_interpolate_PRECISION_host with add = 0).
 *
 * @param phi fine vector (host), output
 * @param phi_c coarse vector (host)
 * @param l level
 * @param threading thread information
 */
extern "C" void cuda_interpolate3_PRECISION_vectorwrapper( vector_PRECISION phi, vector_PRECISION phi_c,
                                                           level_struct *l, struct Thread *threading ) {
  cuda_interpolate_PRECISION_host( phi, phi_c, l, threading, 0 ); // phi = P phi_c
}


#ifdef CUDA_INTERP_BENCHMARK

/**
 * qsort comparison of two doubles (ascending).
 *
 * @param a first value
 * @param b second value
 * @return -1, 0 or 1
 */
static int cuda_interp_bench_cmp_PRECISION( const void *a, const void *b ) {
  double x = *(const double *)a, y = *(const double *)b;
  return ( x > y ) - ( x < y );
}

/**
 * Benchmark of the GPU parts of one call (called by one thread): median over reps of the host-to-device
 * copies, the kernel and the device-to-host copy, in ms, with CUDA events. op: 0 restriction, 1
 * interpolation phi += P phi_c, 2 interpolation phi = P phi_c. Uses the device buffers of the interpolation
 * and pageable host buffers, as the vectorwrappers. t[0] = HtoD, t[1] = kernel, t[2] = DtoH, t[3] = 1 if the
 * SSE layout of P is used, 0 otherwise.
 *
 * @param l level
 * @param op 0 restriction, 1 interpolation phi += P phi_c, 2 interpolation phi = P phi_c
 * @param reps number of repetitions
 * @param t output: medians in ms of the host-to-device copies, the kernel and the device-to-host copy, and
 *          t[3] = 1 for the SSE layout
 */
extern "C" void cuda_interpolation_PRECISION_bench( level_struct *l, int op, int reps, double *t ) {

  size_t n_fine = (size_t)l->inner_vector_size, n_coarse = (size_t)l->is_PRECISION.num_agg * 2 * l->num_eig_vect;
  cu_cmplx_PRECISION *h_fine = (cu_cmplx_PRECISION *)calloc( n_fine, sizeof( cu_cmplx_PRECISION ) ),
                     *h_coarse = (cu_cmplx_PRECISION *)calloc( n_coarse, sizeof( cu_cmplx_PRECISION ) );
  double *tm = (double *)malloc( 3 * (size_t)reps * sizeof( double ) );
  if ( h_fine == NULL || h_coarse == NULL || tm == NULL ) {
    fprintf( stderr, "interpolation benchmark: host allocation failed\n" );
    MPI_Abort( MPI_COMM_WORLD, 1 );
  }
  cudaEvent_t e[4];
  for ( int i = 0; i < 4; i++ ) cuda_safe_call( cudaEventCreate( &e[i] ) );

  for ( int r = 0; r < reps; r++ ) {
    cuda_safe_call( cudaEventRecord( e[0] ) );
    if ( op == 0 ) {
      cuda_safe_call( cudaMemcpy( l->is_PRECISION.phi_gpu, h_fine, n_fine * sizeof( cu_cmplx_PRECISION ),
                                  cudaMemcpyHostToDevice ) );
    } else {
      cuda_safe_call( cudaMemcpy( l->is_PRECISION.phi_c_gpu, h_coarse, n_coarse * sizeof( cu_cmplx_PRECISION ),
                                  cudaMemcpyHostToDevice ) );
      if ( op == 1 )
        cuda_safe_call( cudaMemcpy( l->is_PRECISION.phi_gpu, h_fine, n_fine * sizeof( cu_cmplx_PRECISION ),
                                    cudaMemcpyHostToDevice ) );
    }
    cuda_safe_call( cudaEventRecord( e[1] ) );
    if ( op == 0 )
      cuda_restrict_PRECISION( l->is_PRECISION.phi_c_gpu, l->is_PRECISION.phi_gpu, l );
    else
      cuda_interpolate_PRECISION( l->is_PRECISION.phi_gpu, l->is_PRECISION.phi_c_gpu, l, op == 1 );
    cuda_safe_call( cudaEventRecord( e[2] ) );
    if ( op == 0 )
      cuda_safe_call( cudaMemcpy( h_coarse, l->is_PRECISION.phi_c_gpu, n_coarse * sizeof( cu_cmplx_PRECISION ),
                                  cudaMemcpyDeviceToHost ) );
    else
      cuda_safe_call( cudaMemcpy( h_fine, l->is_PRECISION.phi_gpu, n_fine * sizeof( cu_cmplx_PRECISION ),
                                  cudaMemcpyDeviceToHost ) );
    cuda_safe_call( cudaEventRecord( e[3] ) );
    cuda_safe_call( cudaEventSynchronize( e[3] ) );
    for ( int i = 0; i < 3; i++ ) {
      float ms = 0;
      cuda_safe_call( cudaEventElapsedTime( &ms, e[i], e[i + 1] ) );
      tm[(size_t)i * reps + r] = ms;
    }
  }
  for ( int i = 0; i < 3; i++ ) {
    qsort( tm + (size_t)i * reps, reps, sizeof( double ), cuda_interp_bench_cmp_PRECISION );
    t[i] = tm[(size_t)i * reps + reps / 2];
  }
  t[3] = restrict_sse_layout_PRECISION ? 1 : 0;

  for ( int i = 0; i < 4; i++ ) cuda_safe_call( cudaEventDestroy( e[i] ) );
  free( h_fine );
  free( h_coarse );
  free( tm );
}

#endif

#endif
