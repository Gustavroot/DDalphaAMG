/*
 * Copyright (C) 2016, Matthias Rottmann, Artur Strebel, Gustavo Ramirez, Simon Heybrock, Simone Bacchio, Bjoern Leder, Issaku Kanamori, Tilmann Matthaei, Ke-Long Zhang, Mario Papace.
 * 
 * This file is part of the DDalphaAMG solver library.
 * 
 * The DDalphaAMG solver library is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 * 
 * The DDalphaAMG solver library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 * 
 * 
 * You should have received a copy of the GNU General Public License
 * along with the DDalphaAMG solver library. If not, see http://www.gnu.org/licenses/.
 * 
 */

/**
 * @file
 * Odd-even preconditioning of the coarse levels: LU decomposition of the self couplings, Schur complement,
 * odd-even GMRES smoother (CPU or GPU), and the half-precision couplings of the CPU smoother
 * (-DHALF_COARSE_OPERATORS, -DHALF_COARSE_ARITHMETIC).
 */

#include "main.h"
#include "profiling.h"
#include "proxies/data_layout_proxy_PRECISION.h"
#ifdef RICHARDSON_SMOOTHER
#include "proxies/linsolve_proxy_PRECISION.h"
#endif

#ifdef CUDA_OPT
static void coarse_oddeven_gpu_test_PRECISION( level_struct *l );
#endif


// -----------------------------------------------------------------------------------------------------------
// Half precision in the odd-even smoother of the coarse levels and in the coarsest-level solver on the CPU
// (-DHALF_COARSE_OPERATORS).
//
// During the solve phase (g.coarse_half_solve), inside coarse_solve_odd_even_PRECISION of every coarse level
// (the odd-even smoother of the intermediate levels and the odd-even coarsest-level solver), the couplings
// D_vectorized, D_transformed_vectorized and clover_vectorized of the odd-even operator are read from
// half-precision copies: same vectorized layout, _Float16 instead of float, with one
// scale per n x n matrix (value = scale * stored value, scale = largest |entry| of the matrix). The vectors and
// all the arithmetic stay in single precision. The copies are built at the first use after the couplings have
// been set (coarse_oddeven_setup_PRECISION, coarse_oddeven_re_setup_PRECISION). Everything else (setup, with
// the construction of the GCRO-DR recycling space of the coarsest level, its rebuilds after a stagnation,
// K-cycle, residuals of the intermediate levels) uses the float couplings.
//
// With -DHALF_COARSE_ARITHMETIC as well (optional, off by default) the matrix-vector products of the smoother
// also use half-precision arithmetic: the input vector is scaled by its largest |entry| and converted to half
// precision, the products are accumulated in half precision (NEON FMLA on 8 half-precision lanes) and the result
// is added to the output vector in single precision. This needs aarch64 with the half-precision vector
// arithmetic of Armv8.2-A (e.g. -mcpu=neoverse-v2); elsewhere the flag is ignored with a warning and the
// arithmetic stays in single precision. It changes the result of each product (relative error ~1e-3), and the
// gain over single-precision arithmetic is small when the couplings come from main memory and larger when they
// fit in cache (small coarse lattices per process).
// -----------------------------------------------------------------------------------------------------------
#ifdef HALF_COARSE_OPERATORS
#if !defined( __FLT16_MAX__ )
#error "-DHALF_COARSE_OPERATORS needs a compiler with the _Float16 type"
#endif
#if defined( HALF_COARSE_ARITHMETIC ) && !( defined( __aarch64__ ) && defined( __ARM_FEATURE_FP16_VECTOR_ARITHMETIC ) )
// clang-format off
#warning "-DHALF_COARSE_ARITHMETIC needs aarch64 with half-precision vector arithmetic (e.g. -mcpu=neoverse-v2): ignored"
// clang-format on
#undef HALF_COARSE_ARITHMETIC
#endif
#ifdef HALF_COARSE_ARITHMETIC
#include <arm_neon.h>
#endif

/**
 * Leading dimension of the half-precision copies: the number of variables per site padded to a multiple of
 * SIMD_LENGTH_PRECISION.
 *
 * @param l level
 * @return the leading dimension
 */
static inline int coarse_half_lda_PRECISION( level_struct *l ) {
  return SIMD_LENGTH_PRECISION * ( ( l->num_lattice_site_var + SIMD_LENGTH_PRECISION - 1 ) / SIMD_LENGTH_PRECISION );
}

/**
 * half-precision copy of num_mat matrices of size msize (vectorized layout), one scale per matrix
 *
 * @param h output: half-precision matrices
 * @param scale output: one scale per matrix
 * @param f float matrices
 * @param num_mat number of matrices
 * @param msize size of a matrix (reals)
 */
static void coarse_half_convert_PRECISION( _Float16 *h, float *scale, const OPERATOR_TYPE_PRECISION *f, size_t num_mat,
                                           size_t msize ) {
  for ( size_t m = 0; m < num_mat; m++ ) {
    const OPERATOR_TYPE_PRECISION *fm = f + m * msize;
    float amax = 0;
    for ( size_t k = 0; k < msize; k++ ) {
      float a = fabsf( (float)fm[k] );
      if ( a > amax ) amax = a;
    }
    float s = ( amax > 0 ) ? amax : 1, inv = 1 / s;
    scale[m] = s;
    for ( size_t k = 0; k < msize; k++ ) h[m * msize + k] = (_Float16)( (float)fm[k] * inv );
  }
}

/**
 * Frees the half-precision copies of the couplings of op.
 *
 * @param op operator
 * @param l level
 */
static void coarse_half_free_PRECISION( operator_PRECISION_struct *op, level_struct *l ) {
  size_t n = l->num_inner_lattice_sites, msize = (size_t)2 * l->num_lattice_site_var * coarse_half_lda_PRECISION( l );
  if ( op->cpu_half_D != NULL ) {
    FREE( op->cpu_half_D, _Float16, 4 * msize * n );
    FREE( op->cpu_half_Dt, _Float16, 4 * msize * n );
    FREE( op->cpu_half_clover, _Float16, msize *n );
    FREE( op->cpu_half_D_scale, float, 4 * n );
    FREE( op->cpu_half_Dt_scale, float, 4 * n );
    FREE( op->cpu_half_clover_scale, float, n );
  }
  op->cpu_half_valid = 0;
}

/**
 * start of the odd-even smoother of a coarse level: switch to the half-precision couplings (building them if
 * needed) when allowed; all threads call it
 *
 * @param op operator
 * @param l level
 * @param threading thread information
 */
static void coarse_half_begin_PRECISION( operator_PRECISION_struct *op, level_struct *l, struct Thread *threading ) {
  START_LOCKED_MASTER( threading )
  op->cpu_half_active = 0;
  if ( g.coarse_half_solve && op == &( l->oe_op_PRECISION ) && sizeof( PRECISION ) == sizeof( float ) &&
       sizeof( OPERATOR_TYPE_PRECISION ) == sizeof( float ) ) {
    if ( !op->cpu_half_valid ) {
      size_t n = l->num_inner_lattice_sites,
             msize = (size_t)2 * l->num_lattice_site_var * coarse_half_lda_PRECISION( l );
      if ( op->cpu_half_D == NULL ) {
        MALLOC( op->cpu_half_D, _Float16, 4 * msize * n );
        MALLOC( op->cpu_half_Dt, _Float16, 4 * msize * n );
        MALLOC( op->cpu_half_clover, _Float16, msize *n );
        MALLOC( op->cpu_half_D_scale, float, 4 * n );
        MALLOC( op->cpu_half_Dt_scale, float, 4 * n );
        MALLOC( op->cpu_half_clover_scale, float, n );
      }
      coarse_half_convert_PRECISION( (_Float16 *)op->cpu_half_D, op->cpu_half_D_scale, op->D_vectorized, 4 * n, msize );
      coarse_half_convert_PRECISION( (_Float16 *)op->cpu_half_Dt, op->cpu_half_Dt_scale, op->D_transformed_vectorized,
                                     4 * n, msize );
      coarse_half_convert_PRECISION( (_Float16 *)op->cpu_half_clover, op->cpu_half_clover_scale, op->clover_vectorized,
                                     n, msize );
      op->cpu_half_valid = 1;
    }
    op->cpu_half_active = 1;
  }
  END_LOCKED_MASTER( threading )
}

/**
 * End of the odd-even smoother of a coarse level: back to the float couplings; all threads call it.
 *
 * @param op operator
 * @param threading thread information
 */
static void coarse_half_end_PRECISION( operator_PRECISION_struct *op, struct Thread *threading ) {
  START_LOCKED_MASTER( threading )
  op->cpu_half_active = 0;
  END_LOCKED_MASTER( threading )
}

#ifdef HALF_COARSE_ARITHMETIC
/**
 * C (interleaved re/im, rows i0..i0+3) += f * (cr, ci)
 *
 * @param C output vector (interleaved re/im), updated
 * @param i0 first row
 * @param cr real parts of the four rows
 * @param ci imaginary parts of the four rows
 * @param f factor
 */
static inline void coarse_half_mv_store4_PRECISION( float *C, int i0, float32x4_t cr, float32x4_t ci, float f ) {
  float32x4x2_t c = vld2q_f32( C + 2 * i0 );
  c.val[0] = vfmaq_n_f32( c.val[0], cr, f );
  c.val[1] = vfmaq_n_f32( c.val[1], ci, f );
  vst2q_f32( C + 2 * i0, c );
}

/**
 * C = C + sign * (scale * A) B in half-precision arithmetic (-DHALF_COARSE_ARITHMETIC): B scaled to [-1,1]
 * and converted to half precision, products accumulated in half precision on blocks of 16 rows; the rows
 * beyond the last block (n not a multiple of 16) in single precision with the same half-precision B
 *
 * @param n number of entries
 * @param A half-precision matrix (column major)
 * @param lda leading dimension of A
 * @param scale scale of A
 * @param sign sign of the term (+1 or -1)
 * @param B input vector (interleaved re/im)
 * @param C output vector (interleaved re/im), updated
 */
static inline void coarse_half_mv_PRECISION( const int n, const _Float16 *A, const int lda, const float scale,
                                             const float sign, const float *B, float *C ) {
  const float16_t *Ah = (const float16_t *)A;
  float bmax = 0;
  for ( int j = 0; j < 2 * n; j++ ) {
    float a = fabsf( B[j] );
    if ( a > bmax ) bmax = a;
  }
  if ( bmax == 0 ) return;
  const float binv = 1 / bmax, f = sign * scale * bmax;
  float16_t bh[2 * n];
  for ( int j = 0; j < 2 * n; j++ ) bh[j] = (float16_t)( B[j] * binv );
  int i0 = 0;
  for ( ; i0 + 16 <= n; i0 += 16 ) {
    float16x8_t s0 = vdupq_n_f16( 0 ), s1 = s0, t0 = s0, t1 = s0; // re (rows 0-7, 8-15), im (rows 0-7, 8-15)
    for ( int j = 0; j < n; j++ ) {
      const float16_t *a_re = Ah + (size_t)2 * j * lda + i0, *a_im = a_re + lda;
      const float16_t br = bh[2 * j], bi = bh[2 * j + 1];
      float16x8_t hr0 = vld1q_f16( a_re ), hr1 = vld1q_f16( a_re + 8 ), hi0 = vld1q_f16( a_im ),
                  hi1 = vld1q_f16( a_im + 8 );
      s0 = vfmaq_n_f16( s0, hr0, br );
      s0 = vfmsq_n_f16( s0, hi0, bi );
      t0 = vfmaq_n_f16( t0, hr0, bi );
      t0 = vfmaq_n_f16( t0, hi0, br );
      s1 = vfmaq_n_f16( s1, hr1, br );
      s1 = vfmsq_n_f16( s1, hi1, bi );
      t1 = vfmaq_n_f16( t1, hr1, bi );
      t1 = vfmaq_n_f16( t1, hi1, br );
    }
    coarse_half_mv_store4_PRECISION( C, i0, vcvt_f32_f16( vget_low_f16( s0 ) ), vcvt_f32_f16( vget_low_f16( t0 ) ), f );
    coarse_half_mv_store4_PRECISION( C, i0 + 4, vcvt_high_f32_f16( s0 ), vcvt_high_f32_f16( t0 ), f );
    coarse_half_mv_store4_PRECISION( C, i0 + 8, vcvt_f32_f16( vget_low_f16( s1 ) ), vcvt_f32_f16( vget_low_f16( t1 ) ),
                                     f );
    coarse_half_mv_store4_PRECISION( C, i0 + 12, vcvt_high_f32_f16( s1 ), vcvt_high_f32_f16( t1 ), f );
  }
  for ( ; i0 < n; i0++ ) {
    float r = 0, m = 0;
    for ( int j = 0; j < n; j++ ) {
      float ar = (float)A[(size_t)2 * j * lda + i0], ai = (float)A[(size_t)( 2 * j + 1 ) * lda + i0];
      float br = (float)bh[2 * j], bi = (float)bh[2 * j + 1];
      r += ar * br - ai * bi;
      m += ar * bi + ai * br;
    }
    C[2 * i0] += f * r;
    C[2 * i0 + 1] += f * m;
  }
}
#else
// C = C + sign * (scale * A) B, A n x n in the vectorized layout (leading dimension lda) stored in half
// precision; B and C complex vectors of length n; arithmetic in single precision
static inline void coarse_half_mv_PRECISION( const int n, const _Float16 *A, const int lda, const float scale,
                                             const float sign, const float *B, float *C ) {
  float c_re[n], c_im[n];
  for ( int i = 0; i < n; i++ ) {
    c_re[i] = C[2 * i];
    c_im[i] = C[2 * i + 1];
  }
  for ( int j = 0; j < n; j++ ) {
    const float b_re = sign * scale * B[2 * j], b_im = sign * scale * B[2 * j + 1];
    const _Float16 *a_re = A + (size_t)2 * j * lda, *a_im = a_re + lda;
#pragma omp simd
    for ( int i = 0; i < n; i++ ) {
      const float ar = (float)a_re[i], ai = (float)a_im[i];
      c_re[i] += ar * b_re - ai * b_im;
      c_im[i] += ar * b_im + ai * b_re;
    }
  }
  for ( int i = 0; i < n; i++ ) {
    C[2 * i] = c_re[i];
    C[2 * i + 1] = c_im[i];
  }
}
#endif
#endif

#ifdef VECTORIZE_COARSE_OPERATOR_PRECISION
/**
 * eta -= D phi (coarse_hopp) or eta += D phi (coarse_n_hopp) with D a link of op given by its float pointer,
 * from the half-precision copy when the smoother of this level is running in half precision
 *
 * @param eta output vector, updated
 * @param phi input vector
 * @param D float pointer of the link in op (identifies the half-precision copy)
 * @param op operator
 * @param l level
 */
static inline void coarse_hopp_op_PRECISION( vector_PRECISION eta, vector_PRECISION phi, OPERATOR_TYPE_PRECISION *D,
                                             operator_PRECISION_struct *op, level_struct *l ) {
#ifdef HALF_COARSE_OPERATORS
  if ( op->cpu_half_active ) {
    int lda = coarse_half_lda_PRECISION( l );
    size_t msize = (size_t)2 * l->num_lattice_site_var * lda, off;
    const _Float16 *h;
    const float *s;
    if ( D >= op->D_vectorized && D < op->D_vectorized + 4 * msize * l->num_inner_lattice_sites ) {
      off = D - op->D_vectorized;
      h = (const _Float16 *)op->cpu_half_D;
      s = op->cpu_half_D_scale;
    } else {
      off = D - op->D_transformed_vectorized;
      h = (const _Float16 *)op->cpu_half_Dt;
      s = op->cpu_half_Dt_scale;
    }
    coarse_half_mv_PRECISION( l->num_lattice_site_var, h + off, lda, s[off / msize], -1, (float *)phi, (float *)eta );
    return;
  }
#endif
  coarse_hopp_PRECISION_vectorized( eta, phi, D, l );
}

/**
 * eta += D phi with D a link of op given by its float pointer, from the half-precision copy when the
 * smoother of this level is running in half precision (see coarse_hopp_op_PRECISION).
 *
 * @param eta output vector, updated
 * @param phi input vector
 * @param D float pointer of the link in op (identifies the half-precision copy)
 * @param op operator
 * @param l level
 */
static inline void coarse_n_hopp_op_PRECISION( vector_PRECISION eta, vector_PRECISION phi, OPERATOR_TYPE_PRECISION *D,
                                               operator_PRECISION_struct *op, level_struct *l ) {
#ifdef HALF_COARSE_OPERATORS
  if ( op->cpu_half_active ) {
    int lda = coarse_half_lda_PRECISION( l );
    size_t msize = (size_t)2 * l->num_lattice_site_var * lda, off;
    const _Float16 *h;
    const float *s;
    if ( D >= op->D_vectorized && D < op->D_vectorized + 4 * msize * l->num_inner_lattice_sites ) {
      off = D - op->D_vectorized;
      h = (const _Float16 *)op->cpu_half_D;
      s = op->cpu_half_D_scale;
    } else {
      off = D - op->D_transformed_vectorized;
      h = (const _Float16 *)op->cpu_half_Dt;
      s = op->cpu_half_Dt_scale;
    }
    coarse_half_mv_PRECISION( l->num_lattice_site_var, h + off, lda, s[off / msize], +1, (float *)phi, (float *)eta );
    return;
  }
#endif
  coarse_n_hopp_PRECISION_vectorized( eta, phi, D, l );
}

/**
 * self couplings of the sites start..end-1 (eta = A phi), from the half-precision copy when active
 *
 * @param eta output vector
 * @param phi input vector
 * @param op operator
 * @param start first index
 * @param end index after the last
 * @param l level
 */
static inline void coarse_self_couplings_op_PRECISION( vector_PRECISION eta, vector_PRECISION phi,
                                                       operator_PRECISION_struct *op, int start, int end,
                                                       level_struct *l ) {
#ifdef HALF_COARSE_OPERATORS
  if ( op->cpu_half_active ) {
    int n = l->num_lattice_site_var, lda = coarse_half_lda_PRECISION( l );
    size_t msize = (size_t)2 * n * lda;
    for ( int i = start; i < end; i++ ) {
      for ( int j = 0; j < n; j++ ) eta[i * n + j] = 0.0;
      coarse_half_mv_PRECISION( n, (const _Float16 *)op->cpu_half_clover + i * msize, lda, op->cpu_half_clover_scale[i],
                                +1, (float *)( phi + i * n ), (float *)( eta + i * n ) );
    }
    return;
  }
#endif
  coarse_self_couplings_PRECISION_vectorized( eta, phi, op->clover_vectorized, start, end, l );
}
#endif


#ifdef TM_COARSEST
/**
 * Adds the twisted-mass shift directly into the imaginary part of the diagonal of A.
 *
 * @param N size of the matrix
 * @param A matrix, updated
 * @param lda leading dimension of A
 */
void add_tm_shift_PRECISION( const int N, PRECISION *A, int lda ) {
  // add twisted mass shift directly into the imaginary part

  int i, j;

  for ( j = 0; j < N; j++ ) {
    for ( i = 0; i < N; i++ ) {
      if ( j == i ) {
        PRECISION g5_sign = 0.0;
        if ( i >= N / 2 ) {
          g5_sign = 1.0;
        } else {
          g5_sign = -1.0;
        }
        A[( 2 * j + 1 ) * lda + i] += g.mu_coarsest * g5_sign;
      }
    }
  }
}
#endif


/**
 * LU decomposition of the self coupling of one site: input = [ A B ; C D ], A = A^*, D = D^*, C = -B^*
 * (stored as the upper triangles of A and D, then B, column major), output = L and U in one n x n matrix.
 *
 * @param output output: the LU decomposition
 * @param input self coupling of one site
 * @param l level
 */
void coarse_selfcoupling_LU_decomposition_PRECISION( const config_PRECISION output, config_PRECISION input,
                                                     level_struct *l ) {
  // input = [ A B      , A=A*, D=D*, C = -B*
  //           C D ]
  //
  // order: upper triangle of A, upper triangle of D, B, each column major

  register int i, j, k, n = l->num_lattice_site_var / 2, n2 = l->num_lattice_site_var;

  // set the matrix up
  // A
  for ( j = 0; j < n; j++ ) {
    for ( i = 0; i < j; i++ ) {
      output[n2 * i + j] = *input;
      output[i + n2 * j] = conj_PRECISION( *input );
      input++;
    }
    output[( n2 + 1 ) * j] = *input;
    input++; // diagonal entry
  }
  // D
  for ( j = n; j < n2; j++ ) {
    for ( i = n; i < j; i++ ) {
      output[n2 * i + j] = *input;
      output[i + n2 * j] = conj_PRECISION( *input );
      input++;
    }
    output[( n2 + 1 ) * j] = *input;
    input++; // diagonal entry
  }
  // B
  for ( j = n; j < n2; j++ ) {
    for ( i = 0; i < n; i++ ) {
      output[n2 * i + j] = *input;
      output[i + n2 * j] = -conj_PRECISION( *input );
      input++;
    }
  }

  // compute LU decomposition
  // output = triu(L,1) + tril(U,0)
  // i.e., output contains L and U without the diagonal of L which is equal to 1
  // order: row major
  for ( k = 0; k < n2; k++ ) {
    for ( i = k + 1; i < n2; i++ ) {
      output[n2 * i + k] = output[n2 * i + k] / output[( n2 + 1 ) * k]; // output(i,k) = output(i,k)/output(k,k)
      for ( j = k + 1; j < n2; j++ )
        output[n2 * i + j] = output[n2 * i + j] -
            output[n2 * i + k] * output[n2 * k + j]; // output(i,j) = output(i,j)-output(i,k)*output(k,j)
    }
  }
}


/**
 * Solves x = U^-1 L^-1 b with the LU decomposition A of a self coupling.
 *
 * @param x output: the solution
 * @param b right-hand side
 * @param A LU decomposition of the self coupling of one site
 * @param l level
 */
void coarse_perform_fwd_bwd_subs_PRECISION( vector_PRECISION x, vector_PRECISION b, config_PRECISION A,
                                            level_struct *l ) {

  register int i, j, n2 = l->num_lattice_site_var;

  // solve x = U^(-1) L^(-1) b
  // forward substitution with L
  for ( i = 0; i < n2; i++ ) {
    x[i] = b[i];
    for ( j = 0; j < i; j++ ) { x[i] = x[i] - A[i * n2 + j] * x[j]; }
  }
  // backward substitution with U
  for ( i = n2 - 1; i >= 0; i-- ) {
    for ( j = i + 1; j < n2; j++ ) { x[i] = x[i] - A[i * n2 + j] * x[j]; }
    x[i] = x[i] / A[i * ( n2 + 1 )];
  }
}


/**
 * y = A x with A given by its LU decomposition (multiplication with U, then L).
 *
 * @param y output vector
 * @param x input vector
 * @param A LU decomposition of the self coupling of one site
 * @param l level
 */
void coarse_LU_multiply_PRECISION( vector_PRECISION y, vector_PRECISION x, config_PRECISION A, level_struct *l ) {

  register int i, j, n2 = l->num_lattice_site_var;

  // y = Ax
  // multiplication with U
  for ( i = 0; i < n2; i++ ) {
    y[i] = A[i * ( n2 + 1 )] * x[i];
    for ( j = i + 1; j < n2; j++ ) y[i] += A[i * n2 + j] * x[j];
  }
  // multiplication with L
  for ( i = n2 - 1; i > 0; i-- )
    for ( j = 0; j < i; j++ ) y[i] += A[i * n2 + j] * y[j];
}


/**
 * y = the self couplings applied to x on all the sites (even and odd).
 *
 * @param y output vector
 * @param x input vector
 * @param op operator
 * @param l level
 */
void coarse_diag_PRECISION( vector_PRECISION y, vector_PRECISION x, operator_PRECISION_struct *op, level_struct *l ) {

  coarse_diag_ee_PRECISION( y, x, op, l, no_threading );
  coarse_diag_oo_PRECISION( y, x, op, l, no_threading );
}


/**
 * y = the self couplings of the even sites applied to x.
 *
 * @param y output vector
 * @param x input vector
 * @param op operator
 * @param l level
 * @param threading thread information
 */
void coarse_diag_ee_PRECISION( vector_PRECISION y, vector_PRECISION x, operator_PRECISION_struct *op, level_struct *l,
                               struct Thread *threading ) {

  int n1 = op->num_even_sites;
  int start;
  int end;
  compute_core_start_end_custom( 0, n1, &start, &end, l, threading, 1 );
  // even sites
#ifndef VECTORIZE_COARSE_OPERATOR_PRECISION
  int offset = l->num_lattice_site_var;
  coarse_self_couplings_PRECISION( y + start * offset, x + start * offset,
                                   op->clover + start * ( offset * offset + offset ) / 2, ( end - start ) * offset, l );
#else
  coarse_self_couplings_op_PRECISION( y, x, op, start, end, l );
#endif
}


/**
 * y = the self couplings of the odd sites applied to x.
 *
 * @param y output vector
 * @param x input vector
 * @param op operator
 * @param l level
 * @param threading thread information
 */
void coarse_diag_oo_PRECISION( vector_PRECISION y, vector_PRECISION x, operator_PRECISION_struct *op, level_struct *l,
                               struct Thread *threading ) {

  int n1 = op->num_even_sites, n2 = op->num_odd_sites, offset = l->num_lattice_site_var,
      ess = ( l->num_lattice_site_var / 2 ) * ( l->num_lattice_site_var + 1 );
  config_PRECISION sc = op->clover;
  int start;
  int end;
  compute_core_start_end_custom( n1, n1 + n2, &start, &end, l, threading, 1 );

  x += start * offset;
  y += start * offset;
  sc += start * ess;

  // odd sites
#ifndef VECTORIZE_COARSE_OPERATOR_PRECISION
  int oss = l->num_lattice_site_var * l->num_lattice_site_var;
  for ( int i = start; i < end; i++ ) {
    coarse_LU_multiply_PRECISION( y, x, sc, l );
    x += offset;
    y += offset;
    sc += oss;
  }
#else
  // take care on last level:
  // - vectorized, but we have stored oo^{-1}, so we cannot use it
  // - when vectorization is used LU decomposition is not computed, so we also cannot use coarse_LU_multiply_PRECISION
  // => use standard non-vectorized multiplication
  if ( l->level == 0 )
    coarse_self_couplings_PRECISION( y, x, sc, ( end - start ) * offset, l );
  else
    coarse_self_couplings_PRECISION_vectorized( y - start * offset, x - start * offset, op->clover_vectorized, start,
                                                end, l );
#endif
}


/**
 * y = the inverse self couplings of the odd sites applied to x (LU decompositions).
 *
 * @param y output vector
 * @param x input vector
 * @param op operator
 * @param l level
 * @param threading thread information
 */
void coarse_diag_oo_inv_PRECISION( vector_PRECISION y, vector_PRECISION x, operator_PRECISION_struct *op,
                                   level_struct *l, struct Thread *threading ) {

  int n1 = op->num_even_sites, n2 = op->num_odd_sites, start, end;

  compute_core_start_end_custom( n1, n1 + n2, &start, &end, l, threading, 1 );

  // odd sites
#ifndef VECTORIZE_COARSE_OPERATOR_PRECISION
  int offset = l->num_lattice_site_var, ess = ( l->num_lattice_site_var / 2 ) * ( l->num_lattice_site_var + 1 ),
      oss = l->num_lattice_site_var * l->num_lattice_site_var;
  config_PRECISION sc = op->clover;
  x += start * offset;
  y += start * offset;
  sc += n1 * ess + ( start - n1 ) * oss;

  for ( int i = start; i < end; i++ ) {
    coarse_perform_fwd_bwd_subs_PRECISION( y, x, sc, l );
    x += offset;
    y += offset;
    sc += oss;
  }
#else
  coarse_self_couplings_op_PRECISION( y, x, op, start, end, l );
#endif
}

/**
 * Copies the couplings of in into the odd-even operator of the level (reordered if requested), LU
 * decompositions of the odd self couplings, vectorized layout.
 *
 * @param in input operator
 * @param reorder _REORDER or _NO_REORDERING of the sites
 * @param l level
 * @param threading thread information
 */
void coarse_oddeven_setup_PRECISION_set_couplings( operator_PRECISION_struct *in, int reorder, level_struct *l,
                                                   struct Thread *threading ) {

  int i, j, n = l->num_inner_lattice_sites, sc_size = ( l->num_lattice_site_var / 2 ) * ( l->num_lattice_site_var + 1 ),
            nc_size = SQUARE( l->num_lattice_site_var ), t, z, y, x;
  operator_PRECISION_struct *op = &( l->oe_op_PRECISION );
  config_PRECISION sc_in = in->clover, nc_in = in->D, Aee = NULL, Aoo = NULL;
  int *le = l->local_lattice;
  int oe_offset = op->oe_offset;

#ifndef VECTORIZE_COARSE_OPERATOR_PRECISION
  int lu_dec_size = SQUARE( l->num_lattice_site_var );
#endif

  Aee = op->clover;
  Aoo = op->clover + op->num_even_sites * sc_size;

  START_LOCKED_MASTER( threading )
  // self coupling
  if ( reorder ) {
    int k = 0, index, *it = in->index_table, *dt = in->table_dim;
    j = 0;
    for ( t = 0; t < le[T]; t++ )
      for ( z = 0; z < le[Z]; z++ )
        for ( y = 0; y < le[Y]; y++ )
          for ( x = 0; x < le[X]; x++ ) {
            index = site_index( t, z, y, x, dt, it );
            if ( ( t + z + y + x + oe_offset ) % 2 == 1 ) {
#ifndef VECTORIZE_COARSE_OPERATOR_PRECISION
              coarse_selfcoupling_LU_decomposition_PRECISION( Aoo + j, sc_in + sc_size * index, l );
              j += lu_dec_size;
#else
              for ( i = 0; i < sc_size; i++, j++ ) Aoo[j] = sc_in[sc_size * index + i];
#endif
            } else {
              for ( i = 0; i < sc_size; i++, k++ ) Aee[k] = sc_in[sc_size * index + i];
            }
          }

  } else {
    j = op->num_even_sites * sc_size;
    for ( i = 0; i < j; i++ ) Aee[i] = sc_in[i]; // even sites

#ifndef VECTORIZE_COARSE_OPERATOR_PRECISION
    sc_in += j;
    j = op->num_odd_sites;
    for ( i = 0; i < j; i++ ) {
      coarse_selfcoupling_LU_decomposition_PRECISION( Aoo, sc_in, l ); // odd sites, compute LU decomposition
      sc_in += sc_size;
      Aoo += lu_dec_size;
    }
#else
    for ( i = op->num_even_sites * sc_size; i < n * sc_size; i++ ) Aee[i] = sc_in[i]; // even sites
#endif
  }

  // neighbor couplings
  if ( reorder ) {
    int k = 0, index, *it = in->index_table, *dt = in->table_dim, site_size = 4 * nc_size;
    config_PRECISION oAe = op->D, eAo = ( op->D ) + site_size * op->num_even_sites;
    j = 0;
    for ( t = 0; t < le[T]; t++ )
      for ( z = 0; z < le[Z]; z++ )
        for ( y = 0; y < le[Y]; y++ )
          for ( x = 0; x < le[X]; x++ ) {
            index = site_index( t, z, y, x, dt, it );
            if ( ( t + z + y + x + oe_offset ) % 2 == 1 ) {
              for ( i = 0; i < site_size; i++, j++ ) { eAo[j] = nc_in[site_size * index + i]; }
            } else {
              for ( i = 0; i < site_size; i++, k++ ) { oAe[k] = nc_in[site_size * index + i]; }
            }
          }

  } else {
    j = n * 4 * nc_size;
    for ( i = 0; i < j; i++ ) op->D[i] = nc_in[i];
  }
  END_LOCKED_MASTER( threading )

#ifdef VECTORIZE_COARSE_OPERATOR_PRECISION
  int start;
  int end;
  compute_core_start_end_custom( 0, n, &start, &end, l, threading, 1 );
  int n_per_core = end - start;
  int column_offset =
      SIMD_LENGTH_PRECISION * ( ( l->num_lattice_site_var + SIMD_LENGTH_PRECISION - 1 ) / SIMD_LENGTH_PRECISION );
  int offset_v = 2 * l->num_lattice_site_var * column_offset;
  copy_coarse_operator_to_vectorized_layout_PRECISION(
      op->D + 4 * start * nc_size, op->D_vectorized + 4 * start * offset_v, n_per_core, l->num_lattice_site_var / 2 );
  copy_coarse_operator_to_transformed_vectorized_layout_PRECISION( op->D + 4 * start * nc_size,
                                                                   op->D_transformed_vectorized + 4 * start * offset_v,
                                                                   n_per_core, l->num_lattice_site_var / 2 );
  copy_coarse_operator_clover_to_vectorized_layout_PRECISION(
      op->clover + start * sc_size, op->clover_vectorized + start * offset_v, n_per_core, l->num_lattice_site_var / 2 );
  SYNC_CORES( threading )

#ifdef TM_COARSEST
  if ( l->level == 0 ) {
    int nvw = l->num_lattice_site_var / 2;
    int column_offsetw = SIMD_LENGTH_PRECISION * ( ( 2 * nvw + SIMD_LENGTH_PRECISION - 1 ) / SIMD_LENGTH_PRECISION );
    int size_vw = 2 * 2 * nvw * column_offsetw;

    int startw, endw;
    compute_core_start_end_custom( 0, op->num_odd_sites + op->num_even_sites, &startw, &endw, l, threading, 1 );

    for ( int iw = startw; iw < endw; iw++ ) {
      add_tm_shift_PRECISION( 2 * nvw, op->clover_vectorized + iw * size_vw, column_offsetw );
    }
  }
#endif

  compute_core_start_end_custom( op->num_even_sites, n, &start, &end, l, threading, 1 );
  OPERATOR_TYPE_PRECISION tmp[offset_v] __attribute__( ( aligned( 64 ) ) );
  for ( int a = start; a < end; a++ ) {
    for ( int i = 0; i < offset_v; i++ ) tmp[i] = ( op->clover_vectorized + a * offset_v )[i];
    cgem_inverse( l->num_lattice_site_var, op->clover_vectorized + a * offset_v, tmp, column_offset );
  }

  SYNC_CORES( threading )
#endif
}

/**
 * Allocates and sets up the odd-even operator of a coarse level from in: tables, communication, couplings
 * (and the GPU copy, if the level runs on the GPU).
 *
 * @param in input operator
 * @param reorder _REORDER or _NO_REORDERING of the sites
 * @param l level
 */
void coarse_oddeven_setup_PRECISION( operator_PRECISION_struct *in, int reorder, level_struct *l ) {

  int n = l->num_inner_lattice_sites, oe_offset = 0, mu, nu, lu_dec_size = SQUARE( l->num_lattice_site_var ),
      nc_size = SQUARE( l->num_lattice_site_var ), bs, **bt = NULL, *eot = NULL, t, z, y, x, le[4], N[4];
  operator_PRECISION_struct *op = &( l->oe_op_PRECISION );

  for ( mu = 0; mu < 4; mu++ ) {
    le[mu] = l->local_lattice[mu];
    N[mu] = le[mu] + 1;
    op->table_dim[mu] = N[mu];
  }

  for ( mu = 0; mu < 4; mu++ ) oe_offset += ( l->local_lattice[mu] * ( g.my_coords[mu] / l->comm_offset[mu] ) ) % 2;
  oe_offset = oe_offset % 2;

  // estimate site numbers
  op->num_even_sites = 0;
  op->num_odd_sites = 0;
  op->oe_offset = oe_offset;
  for ( t = 0; t < le[T]; t++ )
    for ( z = 0; z < le[Z]; z++ )
      for ( y = 0; y < le[Y]; y++ )
        for ( x = 0; x < le[X]; x++ ) {
          if ( ( t + z + y + x + oe_offset ) % 2 == 1 ) {
            op->num_odd_sites++;
          } else {
            op->num_even_sites++;
          }
        }

  MALLOC( op->D, complex_PRECISION, 4 * nc_size * n );
  MALLOC( op->clover, complex_PRECISION, lu_dec_size * n );
  op->cpu_half_D = NULL;
  op->cpu_half_Dt = NULL;
  op->cpu_half_clover = NULL;
  op->cpu_half_D_scale = NULL;
  op->cpu_half_Dt_scale = NULL;
  op->cpu_half_clover_scale = NULL;
  op->cpu_half_valid = 0;
  op->cpu_half_active = 0;
#ifdef CUDA_OPT
  CUDA_MALLOC( op->clover_gpu, cu_cmplx_PRECISION, lu_dec_size * n );
#endif
#ifdef VECTORIZE_COARSE_OPERATOR_PRECISION
  int column_offset =
      SIMD_LENGTH_PRECISION * ( ( l->num_lattice_site_var + SIMD_LENGTH_PRECISION - 1 ) / SIMD_LENGTH_PRECISION );
  // 2 is for complex, 4 is for 4 directions
  MALLOC_HUGEPAGES( op->D_vectorized, OPERATOR_TYPE_PRECISION, 2 * 4 * l->num_lattice_site_var * column_offset * n,
                    64 );
  MALLOC_HUGEPAGES( op->D_transformed_vectorized, OPERATOR_TYPE_PRECISION,
                    2 * 4 * l->num_lattice_site_var * column_offset * n, 64 );
  MALLOC_HUGEPAGES( op->clover_vectorized, OPERATOR_TYPE_PRECISION, 2 * l->num_lattice_site_var * column_offset * n,
                    64 );
#endif

  coarse_oddeven_setup_PRECISION_set_couplings( in, reorder, l, no_threading );
#ifdef CUDA_OPT
  {
    // immediately after setting the values of l->oe_op_PRECISION->clover, copy to the GPU
    int clover_size;
    clover_size = ( l->num_lattice_site_var / 2 ) * ( l->num_lattice_site_var + 1 );
    clover_size *= ( op->num_odd_sites + op->num_even_sites );
    cuda_vector_PRECISION_copy( (void *)op->clover_gpu, (void *)op->clover, 0, clover_size, l, _H2D, _CUDA_SYNC, 0,
                                l->p_PRECISION.streams );
  }
#endif

  // define data layout
  MALLOC( op->index_table, int, N[T] * N[Z] * N[Y] * N[X] );
  eot = op->index_table;

  define_eot( eot, N, l );

  // neighbor table, translation table
  MALLOC( op->neighbor_table, int, 5 * N[T] * N[Z] * N[Y] * N[X] );
  MALLOC( op->backward_neighbor_table, int, 5 * N[T] * N[Z] * N[Y] * N[X] );
  MALLOC( op->translation_table, int, le[T] * le[Z] * le[Y] * le[X] );

  define_nt_bt_tt_PRECISION( op, NULL, N, l );

  // boundary table
  for ( mu = 0; mu < 4; mu++ ) {
    bs = 1;
    le[mu] = 1;
    for ( nu = 0; nu < 4; nu++ ) bs *= le[nu];

    MALLOC( op->c.boundary_table[2 * mu], int, bs );
    op->c.boundary_table[2 * mu + 1] = op->c.boundary_table[2 * mu];

    le[mu] = l->local_lattice[mu];
  }

  bt = op->c.boundary_table;
  define_eo_bt( bt, eot, op->c.num_even_boundary_sites, op->c.num_odd_boundary_sites, op->c.num_boundary_sites, N, l );

  MALLOC( op->buffer, complex_PRECISION *, 2 );
  op->buffer[0] = NULL;
  MALLOC( op->buffer[0], complex_PRECISION, 2 * l->vector_size );
  op->buffer[1] = op->buffer[0] + l->vector_size;
  ghost_alloc_PRECISION( 0, &( op->c ), l );
  ghost_sendrecv_init_PRECISION( _COARSE_GLOBAL, &( op->c ), l );
  if ( l->level == 0 )
    l->p_PRECISION.v_end = op->num_even_sites * l->num_lattice_site_var;
  else
    l->sp_PRECISION.v_end = op->num_even_sites * l->num_lattice_site_var;

#ifdef CUDA_OPT
  // copy of the operator on the GPU (only coarse levels other than the coarsest, vectorized layout)
  cuda_coarse_oddeven_PRECISION_alloc( l );
  if ( cuda_coarse_oddeven_on_gpu_PRECISION( l ) ) coarse_oddeven_gpu_test_PRECISION( l );
#endif
}

/**
 * Sets the couplings of the odd-even operator again from in after a change of the coarse operator (the
 * half-precision copies are rebuilt at their next use; GPU copy updated).
 *
 * @param in input operator
 * @param reorder _REORDER or _NO_REORDERING of the sites
 * @param l level
 * @param threading thread information
 */
void coarse_oddeven_re_setup_PRECISION( operator_PRECISION_struct *in, int reorder, level_struct *l,
                                        struct Thread *threading ) {
  coarse_oddeven_setup_PRECISION_set_couplings( in, reorder, l, threading );
  // new float couplings: the half-precision copies (-DHALF_COARSE_OPERATORS) are rebuilt at their next use
  l->oe_op_PRECISION.cpu_half_valid = 0;
#ifdef CUDA_OPT
  SYNC_CORES( threading )
  START_MASTER( threading )
  cuda_coarse_oddeven_PRECISION_op_to_gpu( l );
  END_MASTER( threading )
  SYNC_MASTER_TO_ALL( threading )
#endif
}


/**
 * Frees the odd-even operator of a coarse level (and its GPU and half-precision copies).
 *
 * @param l level
 */
void coarse_oddeven_free_PRECISION( level_struct *l ) {

  int mu, nu, nc_size = SQUARE( l->num_lattice_site_var ), *ll = l->local_lattice, n = l->num_inner_lattice_sites, bs;

#ifdef CUDA_OPT
  cuda_coarse_oddeven_PRECISION_free( l );
#endif
#ifdef HALF_COARSE_OPERATORS
  coarse_half_free_PRECISION( &( l->oe_op_PRECISION ), l );
#endif
  ghost_free_PRECISION( &( l->oe_op_PRECISION.c ), l );
  FREE( l->oe_op_PRECISION.D, complex_PRECISION, 4 * nc_size * n );
#ifdef VECTORIZE_COARSE_OPERATOR_PRECISION
  int column_offset =
      SIMD_LENGTH_PRECISION * ( ( l->num_lattice_site_var + SIMD_LENGTH_PRECISION - 1 ) / SIMD_LENGTH_PRECISION );
  FREE_HUGEPAGES( l->oe_op_PRECISION.D_vectorized, OPERATOR_TYPE_PRECISION,
                  2 * 4 * l->num_lattice_site_var * column_offset * n );
  FREE_HUGEPAGES( l->oe_op_PRECISION.D_transformed_vectorized, OPERATOR_TYPE_PRECISION,
                  2 * 4 * l->num_lattice_site_var * column_offset * n );
  FREE_HUGEPAGES( l->oe_op_PRECISION.clover_vectorized, OPERATOR_TYPE_PRECISION,
                  2 * l->num_lattice_site_var * column_offset * n );
#endif
  FREE( l->oe_op_PRECISION.clover, complex_PRECISION, nc_size * n );
#ifdef CUDA_OPT
  //if (l->level == 0) {
  CUDA_FREE( l->oe_op_PRECISION.clover_gpu, cu_cmplx_PRECISION, nc_size * n );
  //}
#endif
  FREE( l->oe_op_PRECISION.index_table, int, ( ll[T] + 1 ) * ( ll[Z] + 1 ) * ( ll[Y] + 1 ) * ( ll[X] + 1 ) );
  FREE( l->oe_op_PRECISION.neighbor_table, int, 5 * ( ll[T] + 1 ) * ( ll[Z] + 1 ) * ( ll[Y] + 1 ) * ( ll[X] + 1 ) );
  FREE( l->oe_op_PRECISION.backward_neighbor_table, int,
        5 * ( ll[T] + 1 ) * ( ll[Z] + 1 ) * ( ll[Y] + 1 ) * ( ll[X] + 1 ) );
  FREE( l->oe_op_PRECISION.translation_table, int, ll[T] * ll[Z] * ll[Y] * ll[X] );

  for ( mu = 0; mu < 4; mu++ ) {
    bs = 1;
    for ( nu = 0; nu < 4; nu++ )
      if ( mu != nu ) bs *= ll[nu];

    FREE( l->oe_op_PRECISION.c.boundary_table[2 * mu], int, bs );
    l->oe_op_PRECISION.c.boundary_table[2 * mu + 1] = NULL;
  }

  FREE( l->oe_op_PRECISION.buffer[0], complex_PRECISION, 2 * l->vector_size );
  FREE( l->oe_op_PRECISION.buffer, complex_PRECISION *, 2 );
}


/**
 * out += the hopping terms of the coarse odd-even operator applied to in, for the sites given by amount.
 *
 * @param out output vector, updated
 * @param in input vector
 * @param op operator
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param l level
 * @param threading thread information
 */
void coarse_hopping_term_PRECISION( vector_PRECISION out, vector_PRECISION in, operator_PRECISION_struct *op,
                                    const int amount, level_struct *l, struct Thread *threading ) {

#ifdef VECTORIZE_COARSE_OPERATOR_PRECISION
  coarse_hopping_term_PRECISION_vectorized( out, in, op, amount, l, threading );

#else

  START_NO_HYPERTHREADS( threading )

  int mu, i, index,
      num_site_var = l->num_lattice_site_var, num_4link_var = 4 * l->num_lattice_site_var * l->num_lattice_site_var,
      num_link_var = l->num_lattice_site_var * l->num_lattice_site_var, start = 0,
      num_lattice_sites = l->num_inner_lattice_sites, plus_dir_param = _FULL_SYSTEM, minus_dir_param = _FULL_SYSTEM;
  vector_PRECISION in_pt, out_pt;
  config_PRECISION D_pt;

  int core_start;
  int core_end;

  // assumptions (1) self coupling has already been performed
  //          OR (2) "out" is initialized with zeros
  set_boundary_PRECISION( out, 0, l, threading );

  if ( amount == _EVEN_SITES ) {
    minus_dir_param = _ODD_SITES;
    plus_dir_param = _EVEN_SITES;
  } else if ( amount == _ODD_SITES ) {
    minus_dir_param = _EVEN_SITES;
    plus_dir_param = _ODD_SITES;
  }

  START_MASTER( threading )
  if ( op->c.comm ) {
    for ( mu = 0; mu < 4; mu++ ) {
      // communicate in -mu direction
      ghost_sendrecv_PRECISION( in, mu, -1, &( op->c ), minus_dir_param, l );
    }
  }
  END_MASTER( threading )
  SYNC_CORES( threading )

  if ( amount == _EVEN_SITES ) {
    start = op->num_even_sites, num_lattice_sites = op->num_odd_sites;
  } else if ( amount == _ODD_SITES ) {
    start = 0;
    num_lattice_sites = op->num_even_sites;
  }
  compute_core_start_end_custom( start, start + num_lattice_sites, &core_start, &core_end, l, threading, 1 );

  // compute U_mu^dagger coupling
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    in_pt = in + num_site_var * op->neighbor_table[index];
    D_pt = op->D + num_4link_var * op->neighbor_table[index] + 0 * num_link_var;
    index++;
    out_pt = out + num_site_var * op->neighbor_table[index + T];
    coarse_daggered_hopp_PRECISION( out_pt, in_pt, D_pt, l );
  }
  SYNC_CORES( threading )
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    in_pt = in + num_site_var * op->neighbor_table[index];
    D_pt = op->D + num_4link_var * op->neighbor_table[index] + 1 * num_link_var;
    index++;
    out_pt = out + num_site_var * op->neighbor_table[index + Z];
    coarse_daggered_hopp_PRECISION( out_pt, in_pt, D_pt, l );
  }
  SYNC_CORES( threading )
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    in_pt = in + num_site_var * op->neighbor_table[index];
    D_pt = op->D + num_4link_var * op->neighbor_table[index] + 2 * num_link_var;
    index++;
    out_pt = out + num_site_var * op->neighbor_table[index + Y];
    coarse_daggered_hopp_PRECISION( out_pt, in_pt, D_pt, l );
  }
  SYNC_CORES( threading )
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    in_pt = in + num_site_var * op->neighbor_table[index];
    D_pt = op->D + num_4link_var * op->neighbor_table[index] + 3 * num_link_var;
    index++;
    out_pt = out + num_site_var * op->neighbor_table[index + X];
    coarse_daggered_hopp_PRECISION( out_pt, in_pt, D_pt, l );
  }

  START_LOCKED_MASTER( threading )
  if ( op->c.comm ) {
    for ( mu = 0; mu < 4; mu++ ) {
      // communicate in +mu direction
      ghost_sendrecv_PRECISION( out, mu, +1, &( op->c ), plus_dir_param, l );
    }
    for ( mu = 0; mu < 4; mu++ ) {
      // wait for -mu direction
      ghost_wait_PRECISION( in, mu, -1, &( op->c ), minus_dir_param, l );
    }
  }
  END_LOCKED_MASTER( threading )

  if ( amount == _EVEN_SITES ) {
    start = 0;
    num_lattice_sites = op->num_even_sites;
  } else if ( amount == _ODD_SITES ) {
    start = op->num_even_sites, num_lattice_sites = op->num_odd_sites;
  }
  compute_core_start_end_custom( start, start + num_lattice_sites, &core_start, &core_end, l, threading, 1 );

  // compute U_mu couplings
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    out_pt = out + num_site_var * op->neighbor_table[index];
    D_pt = op->D + num_4link_var * op->neighbor_table[index];
    index++;
    in_pt = in + num_site_var * op->neighbor_table[index + T];
    coarse_hopp_PRECISION( out_pt, in_pt, D_pt, l );

    D_pt += num_link_var;
    in_pt = in + num_site_var * op->neighbor_table[index + Z];
    coarse_hopp_PRECISION( out_pt, in_pt, D_pt, l );

    D_pt += num_link_var;
    in_pt = in + num_site_var * op->neighbor_table[index + Y];
    coarse_hopp_PRECISION( out_pt, in_pt, D_pt, l );

    D_pt += num_link_var;
    in_pt = in + num_site_var * op->neighbor_table[index + X];
    coarse_hopp_PRECISION( out_pt, in_pt, D_pt, l );
  }

  START_LOCKED_MASTER( threading )
  if ( op->c.comm ) {
    for ( mu = 0; mu < 4; mu++ ) {
      // wait for +mu direction
      ghost_wait_PRECISION( out, mu, +1, &( op->c ), plus_dir_param, l );
    }
  }
  END_LOCKED_MASTER( threading )

  END_NO_HYPERTHREADS( threading )
#endif
}


/**
 * out -= the hopping terms of the coarse odd-even operator applied to in, for the sites given by amount.
 *
 * @param out output vector, updated
 * @param in input vector
 * @param op operator
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param l level
 * @param threading thread information
 */
void coarse_n_hopping_term_PRECISION( vector_PRECISION out, vector_PRECISION in, operator_PRECISION_struct *op,
                                      const int amount, level_struct *l, struct Thread *threading ) {

#ifdef VECTORIZE_COARSE_OPERATOR_PRECISION
#ifndef COMM_HIDING_COARSEOP
  int sign = -1;
  coarse_pn_hopping_term_PRECISION_vectorized( out, in, op, amount, l, sign, threading );
#else
  coarse_n_hopping_term_PRECISION_vectorized( out, in, op, amount, l, threading );
#endif
  return;
#else
  START_NO_HYPERTHREADS( threading )

  int mu, i, index,
      num_site_var = l->num_lattice_site_var, num_4link_var = 4 * l->num_lattice_site_var * l->num_lattice_site_var,
      num_link_var = l->num_lattice_site_var * l->num_lattice_site_var, start = 0,
      num_lattice_sites = l->num_inner_lattice_sites, plus_dir_param = _FULL_SYSTEM, minus_dir_param = _FULL_SYSTEM;
  vector_PRECISION in_pt, out_pt;
  config_PRECISION D_pt;

  int core_start;
  int core_end;

  // assumptions (1) self coupling has already been performed
  //          OR (2) "out" is initialized with zeros
  set_boundary_PRECISION( out, 0, l, threading );

  if ( amount == _EVEN_SITES ) {
    minus_dir_param = _ODD_SITES;
    plus_dir_param = _EVEN_SITES;
  } else if ( amount == _ODD_SITES ) {
    minus_dir_param = _EVEN_SITES;
    plus_dir_param = _ODD_SITES;
  }

  START_MASTER( threading )
  if ( op->c.comm ) {
    for ( mu = 0; mu < 4; mu++ ) {
      // communicate in -mu direction
      ghost_sendrecv_PRECISION( in, mu, -1, &( op->c ), minus_dir_param, l );
    }
  }
  END_MASTER( threading )
  SYNC_CORES( threading )

  if ( amount == _EVEN_SITES ) {
    start = op->num_even_sites, num_lattice_sites = op->num_odd_sites;
  } else if ( amount == _ODD_SITES ) {
    start = 0;
    num_lattice_sites = op->num_even_sites;
  }
  compute_core_start_end_custom( start, start + num_lattice_sites, &core_start, &core_end, l, threading, 1 );

  // compute U_mu^dagger coupling
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    in_pt = in + num_site_var * op->neighbor_table[index];
    D_pt = op->D + num_4link_var * op->neighbor_table[index] + 0 * num_link_var;
    index++;
    out_pt = out + num_site_var * op->neighbor_table[index + T];
    coarse_n_daggered_hopp_PRECISION( out_pt, in_pt, D_pt, l );
  }
  SYNC_CORES( threading )
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    in_pt = in + num_site_var * op->neighbor_table[index];
    D_pt = op->D + num_4link_var * op->neighbor_table[index] + 1 * num_link_var;
    index++;
    out_pt = out + num_site_var * op->neighbor_table[index + Z];
    coarse_n_daggered_hopp_PRECISION( out_pt, in_pt, D_pt, l );
  }
  SYNC_CORES( threading )
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    in_pt = in + num_site_var * op->neighbor_table[index];
    D_pt = op->D + num_4link_var * op->neighbor_table[index] + 2 * num_link_var;
    index++;
    out_pt = out + num_site_var * op->neighbor_table[index + Y];
    coarse_n_daggered_hopp_PRECISION( out_pt, in_pt, D_pt, l );
  }
  SYNC_CORES( threading )
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    in_pt = in + num_site_var * op->neighbor_table[index];
    D_pt = op->D + num_4link_var * op->neighbor_table[index] + 3 * num_link_var;
    index++;
    out_pt = out + num_site_var * op->neighbor_table[index + X];
    coarse_n_daggered_hopp_PRECISION( out_pt, in_pt, D_pt, l );
  }

  START_LOCKED_MASTER( threading )
  if ( op->c.comm ) {
    for ( mu = 0; mu < 4; mu++ ) {
      // communicate in +mu direction
      ghost_sendrecv_PRECISION( out, mu, +1, &( op->c ), plus_dir_param, l );
    }
    for ( mu = 0; mu < 4; mu++ ) {
      // wait for -mu direction
      ghost_wait_PRECISION( in, mu, -1, &( op->c ), minus_dir_param, l );
    }
  }
  END_LOCKED_MASTER( threading )

  if ( amount == _EVEN_SITES ) {
    start = 0;
    num_lattice_sites = op->num_even_sites;
  } else if ( amount == _ODD_SITES ) {
    start = op->num_even_sites, num_lattice_sites = op->num_odd_sites;
  }
  compute_core_start_end_custom( start, start + num_lattice_sites, &core_start, &core_end, l, threading, 1 );

  // compute U_mu couplings
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    out_pt = out + num_site_var * op->neighbor_table[index];
    D_pt = op->D + num_4link_var * op->neighbor_table[index];
    index++;
    in_pt = in + num_site_var * op->neighbor_table[index + T];
    coarse_n_hopp_PRECISION( out_pt, in_pt, D_pt, l );

    D_pt += num_link_var;
    in_pt = in + num_site_var * op->neighbor_table[index + Z];
    coarse_n_hopp_PRECISION( out_pt, in_pt, D_pt, l );

    D_pt += num_link_var;
    in_pt = in + num_site_var * op->neighbor_table[index + Y];
    coarse_n_hopp_PRECISION( out_pt, in_pt, D_pt, l );

    D_pt += num_link_var;
    in_pt = in + num_site_var * op->neighbor_table[index + X];
    coarse_n_hopp_PRECISION( out_pt, in_pt, D_pt, l );
  }

  START_LOCKED_MASTER( threading )
  if ( op->c.comm ) {
    for ( mu = 0; mu < 4; mu++ ) {
      // wait for +mu direction
      ghost_wait_PRECISION( out, mu, +1, &( op->c ), plus_dir_param, l );
    }
  }
  END_LOCKED_MASTER( threading )

  END_NO_HYPERTHREADS( threading )
#endif
}


/**
 * Vectorized version of coarse_hopping_term_PRECISION.
 *
 * @param out output vector, updated
 * @param in input vector
 * @param op operator
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param l level
 * @param threading thread information
 */
void coarse_hopping_term_PRECISION_vectorized( vector_PRECISION out, vector_PRECISION in, operator_PRECISION_struct *op,
                                               const int amount, level_struct *l, struct Thread *threading ) {

#ifdef VECTORIZE_COARSE_OPERATOR_PRECISION
  START_NO_HYPERTHREADS( threading )

  int mu, i, index, num_site_var = l->num_lattice_site_var, start = 0, num_lattice_sites = l->num_inner_lattice_sites,
                    plus_dir_param = _FULL_SYSTEM, minus_dir_param = _FULL_SYSTEM;
  vector_PRECISION in_pt, out_pt;

  OPERATOR_TYPE_PRECISION *D_vectorized;
  int column_offset =
      SIMD_LENGTH_PRECISION * ( ( l->num_lattice_site_var + SIMD_LENGTH_PRECISION - 1 ) / SIMD_LENGTH_PRECISION );
  int vectorized_link_offset = 2 * l->num_lattice_site_var * column_offset;

  int core_start;
  int core_end;

  // assumptions (1) self coupling has already been performed
  //          OR (2) "out" is initialized with zeros
  set_boundary_PRECISION( out, 0, l, threading );

  if ( amount == _EVEN_SITES ) {
    minus_dir_param = _ODD_SITES;
    plus_dir_param = _EVEN_SITES;
  } else if ( amount == _ODD_SITES ) {
    minus_dir_param = _EVEN_SITES;
    plus_dir_param = _ODD_SITES;
  }

  START_MASTER( threading )
  if ( op->c.comm ) {
    for ( mu = 0; mu < 4; mu++ ) {
      // communicate in -mu direction
      ghost_sendrecv_PRECISION( in, mu, -1, &( op->c ), minus_dir_param, l );
    }
  }
  END_MASTER( threading )
  SYNC_CORES( threading )

  if ( amount == _EVEN_SITES ) {
    start = op->num_even_sites, num_lattice_sites = op->num_odd_sites;
  } else if ( amount == _ODD_SITES ) {
    start = 0;
    num_lattice_sites = op->num_even_sites;
  }
  compute_core_start_end_custom( start, start + num_lattice_sites, &core_start, &core_end, l, threading, 1 );

  // compute U_mu^dagger coupling
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    in_pt = in + num_site_var * op->neighbor_table[index];
    D_vectorized = op->D_transformed_vectorized + 4 * vectorized_link_offset * op->neighbor_table[index] +
        0 * vectorized_link_offset;
    index++;
    out_pt = out + num_site_var * op->neighbor_table[index + T];
    coarse_hopp_op_PRECISION( out_pt, in_pt, D_vectorized, op, l );
  }
  SYNC_CORES( threading )
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    in_pt = in + num_site_var * op->neighbor_table[index];
    D_vectorized = op->D_transformed_vectorized + 4 * vectorized_link_offset * op->neighbor_table[index] +
        1 * vectorized_link_offset;
    index++;
    out_pt = out + num_site_var * op->neighbor_table[index + Z];
    coarse_hopp_op_PRECISION( out_pt, in_pt, D_vectorized, op, l );
  }
  SYNC_CORES( threading )
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    in_pt = in + num_site_var * op->neighbor_table[index];
    D_vectorized = op->D_transformed_vectorized + 4 * vectorized_link_offset * op->neighbor_table[index] +
        2 * vectorized_link_offset;
    index++;
    out_pt = out + num_site_var * op->neighbor_table[index + Y];
    coarse_hopp_op_PRECISION( out_pt, in_pt, D_vectorized, op, l );
  }
  SYNC_CORES( threading )
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    in_pt = in + num_site_var * op->neighbor_table[index];
    D_vectorized = op->D_transformed_vectorized + 4 * vectorized_link_offset * op->neighbor_table[index] +
        3 * vectorized_link_offset;
    index++;
    out_pt = out + num_site_var * op->neighbor_table[index + X];
    coarse_hopp_op_PRECISION( out_pt, in_pt, D_vectorized, op, l );
  }

  START_LOCKED_MASTER( threading )
  if ( op->c.comm ) {
    for ( mu = 0; mu < 4; mu++ ) {
      // communicate in +mu direction
      ghost_sendrecv_PRECISION( out, mu, +1, &( op->c ), plus_dir_param, l );
    }
    for ( mu = 0; mu < 4; mu++ ) {
      // wait for -mu direction
      ghost_wait_PRECISION( in, mu, -1, &( op->c ), minus_dir_param, l );
    }
  }
  END_LOCKED_MASTER( threading )

  if ( amount == _EVEN_SITES ) {
    start = 0;
    num_lattice_sites = op->num_even_sites;
  } else if ( amount == _ODD_SITES ) {
    start = op->num_even_sites, num_lattice_sites = op->num_odd_sites;
  }
  compute_core_start_end_custom( start, start + num_lattice_sites, &core_start, &core_end, l, threading, 1 );

  // compute U_mu couplings
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    out_pt = out + num_site_var * op->neighbor_table[index];
    D_vectorized = op->D_vectorized + 4 * vectorized_link_offset * op->neighbor_table[index];
    index++;
    in_pt = in + num_site_var * op->neighbor_table[index + T];
    coarse_hopp_op_PRECISION( out_pt, in_pt, D_vectorized, op, l );

    D_vectorized += vectorized_link_offset;
    in_pt = in + num_site_var * op->neighbor_table[index + Z];
    coarse_hopp_op_PRECISION( out_pt, in_pt, D_vectorized, op, l );

    in_pt = in + num_site_var * op->neighbor_table[index + Y];
    D_vectorized += vectorized_link_offset;
    coarse_hopp_op_PRECISION( out_pt, in_pt, D_vectorized, op, l );

    in_pt = in + num_site_var * op->neighbor_table[index + X];
    D_vectorized += vectorized_link_offset;
    coarse_hopp_op_PRECISION( out_pt, in_pt, D_vectorized, op, l );
  }

  START_LOCKED_MASTER( threading )
  if ( op->c.comm ) {
    for ( mu = 0; mu < 4; mu++ ) {
      // wait for +mu direction
      ghost_wait_PRECISION( out, mu, +1, &( op->c ), plus_dir_param, l );
    }
  }
  END_LOCKED_MASTER( threading )

  END_NO_HYPERTHREADS( threading )
#endif
}


/**
 * Vectorized hopping terms with a sign: out += sign * hopping terms applied to in.
 *
 * @param out output vector, updated
 * @param in input vector
 * @param op operator
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param l level
 * @param sign sign of the term (+1 or -1)
 * @param threading thread information
 */
void coarse_pn_hopping_term_PRECISION_vectorized( vector_PRECISION out, vector_PRECISION in,
                                                  operator_PRECISION_struct *op, const int amount, level_struct *l,
                                                  int sign, struct Thread *threading ) {

#ifdef VECTORIZE_COARSE_OPERATOR_PRECISION
  START_NO_HYPERTHREADS( threading )

  int mu, i, num_site_var = l->num_lattice_site_var, start = 0, num_lattice_sites = l->num_inner_lattice_sites,
             plus_dir_param = _FULL_SYSTEM, minus_dir_param = _FULL_SYSTEM;
  vector_PRECISION in_pt, out_pt;

  OPERATOR_TYPE_PRECISION *D_vectorized;
  int column_offset =
      SIMD_LENGTH_PRECISION * ( ( l->num_lattice_site_var + SIMD_LENGTH_PRECISION - 1 ) / SIMD_LENGTH_PRECISION );
  int link_offset = 2 * l->num_lattice_site_var * column_offset;
  int *neighbor_fw = op->neighbor_table;
  int *neighbor_bw = op->backward_neighbor_table;

  int core_start;
  int core_end;

  void ( *coarse_hopp )( vector_PRECISION eta, vector_PRECISION phi, OPERATOR_TYPE_PRECISION *D,
                         operator_PRECISION_struct *op, level_struct *l );
  if ( sign == +1 )
    coarse_hopp = coarse_hopp_op_PRECISION;
  else
    coarse_hopp = coarse_n_hopp_op_PRECISION;


  if ( l->num_processes > 1 && op->c.comm ) {
    set_boundary_PRECISION( out, 0, l, threading );

    if ( amount == _EVEN_SITES ) {
      minus_dir_param = _ODD_SITES;
      plus_dir_param = _EVEN_SITES;
    } else if ( amount == _ODD_SITES ) {
      minus_dir_param = _EVEN_SITES;
      plus_dir_param = _ODD_SITES;
    }

    START_MASTER( threading )
    for ( mu = 0; mu < 4; mu++ ) {
      // send in -mu direction
      ghost_sendrecv_PRECISION( in, mu, -1, &( op->c ), minus_dir_param, l );
    }
    END_MASTER( threading )

    if ( amount == _EVEN_SITES ) {
      start = op->num_even_sites, num_lattice_sites = op->num_odd_sites;
    } else if ( amount == _ODD_SITES ) {
      start = 0;
      num_lattice_sites = op->num_even_sites;
    }
    compute_core_start_end_custom( start, start + num_lattice_sites, &core_start, &core_end, l, threading, 1 );

    // prepare for sending to fw: compute hopping terms into forward boundary buffer
    for ( i = core_start; i < core_end; i++ ) {
      for ( int mu = 0; mu < 4; mu++ ) {
        if ( neighbor_fw[5 * i + 1 + mu] < l->num_inner_lattice_sites ) continue;
        out_pt = out + num_site_var * neighbor_fw[5 * i + 1 + mu];
        in_pt = in + num_site_var * neighbor_fw[5 * i];
        D_vectorized = op->D_transformed_vectorized + 4 * link_offset * neighbor_fw[5 * i] + mu * link_offset;
        coarse_hopp( out_pt, in_pt, D_vectorized, op, l );
      }
    }
    START_LOCKED_MASTER( threading )
    for ( mu = 0; mu < 4; mu++ ) {
      // send in +mu direction
      ghost_sendrecv_PRECISION( out, mu, +1, &( op->c ), plus_dir_param, l );
    }
    for ( mu = 0; mu < 4; mu++ ) {
      // wait for -mu direction
      ghost_wait_PRECISION( in, mu, -1, &( op->c ), minus_dir_param, l );
    }
    END_LOCKED_MASTER( threading )
  } else
    SYNC_CORES( threading )


  if ( amount == _EVEN_SITES ) {
    start = 0;
    num_lattice_sites = op->num_even_sites;
  } else if ( amount == _ODD_SITES ) {
    start = op->num_even_sites, num_lattice_sites = op->num_odd_sites;
  }
  compute_core_start_end_custom( start, start + num_lattice_sites, &core_start, &core_end, l, threading, 1 );

  // assumptions (1) self coupling has already been performed
  //          OR (2) "out" is initialized with zeros
  for ( i = core_start; i < core_end; i++ ) {
    out_pt = out + num_site_var * neighbor_fw[5 * i];

    // U_mu^dagger coupling
    for ( int mu = 0; mu < 4; mu++ ) {
      // terms coming from backward boundary buffer are done by the ghost_wait_PRECISION call below
      if ( neighbor_bw[5 * i + 1 + mu] >= l->num_inner_lattice_sites ) continue;
      D_vectorized = op->D_transformed_vectorized + 4 * link_offset * neighbor_bw[5 * i + 1 + mu] + mu * link_offset;
      in_pt = in + num_site_var * neighbor_bw[5 * i + 1 + mu];
      coarse_hopp( out_pt, in_pt, D_vectorized, op, l );
    }

    // compute U_mu couplings
    for ( int mu = 0; mu < 4; mu++ ) {
      D_vectorized = op->D_vectorized + 4 * link_offset * neighbor_fw[5 * i] + mu * link_offset;
      in_pt = in + num_site_var * neighbor_fw[5 * i + 1 + mu];
      coarse_hopp( out_pt, in_pt, D_vectorized, op, l );
    }
  }


  // wait for terms from bw and add them
  if ( l->num_processes > 1 && op->c.comm ) {
    START_LOCKED_MASTER( threading )
    for ( mu = 0; mu < 4; mu++ ) {
      // wait for +mu direction
      ghost_wait_PRECISION( out, mu, +1, &( op->c ), plus_dir_param, l );
    }
    END_LOCKED_MASTER( threading )
  } else
    SYNC_CORES( threading )

  END_NO_HYPERTHREADS( threading )
#endif
}


/**
 * Vectorized version of coarse_n_hopping_term_PRECISION.
 *
 * @param out output vector, updated
 * @param in input vector
 * @param op operator
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param l level
 * @param threading thread information
 */
void coarse_n_hopping_term_PRECISION_vectorized( vector_PRECISION out, vector_PRECISION in,
                                                 operator_PRECISION_struct *op, const int amount, level_struct *l,
                                                 struct Thread *threading ) {

#ifdef VECTORIZE_COARSE_OPERATOR_PRECISION
  START_NO_HYPERTHREADS( threading )

  int mu, i, index, num_site_var = l->num_lattice_site_var, start = 0, num_lattice_sites = l->num_inner_lattice_sites,
                    plus_dir_param = _FULL_SYSTEM, minus_dir_param = _FULL_SYSTEM;
  vector_PRECISION in_pt, out_pt;

  OPERATOR_TYPE_PRECISION *D_vectorized;
  int column_offset =
      SIMD_LENGTH_PRECISION * ( ( l->num_lattice_site_var + SIMD_LENGTH_PRECISION - 1 ) / SIMD_LENGTH_PRECISION );
  int vectorized_link_offset = 2 * l->num_lattice_site_var * column_offset;

  int core_start;
  int core_end;

  // assumptions (1) self coupling has already been performed
  //          OR (2) "out" is initialized with zeros
  set_boundary_PRECISION( out, 0, l, threading );

  if ( amount == _EVEN_SITES ) {
    minus_dir_param = _ODD_SITES;
    plus_dir_param = _EVEN_SITES;
  } else if ( amount == _ODD_SITES ) {
    minus_dir_param = _EVEN_SITES;
    plus_dir_param = _ODD_SITES;
  }

  START_MASTER( threading )
  if ( op->c.comm ) {
    for ( mu = 0; mu < 4; mu++ ) {
      // communicate in -mu direction
      ghost_sendrecv_PRECISION( in, mu, -1, &( op->c ), minus_dir_param, l );
    }
  }
  END_MASTER( threading )
  SYNC_CORES( threading )

  if ( amount == _EVEN_SITES ) {
    start = op->num_even_sites, num_lattice_sites = op->num_odd_sites;
  } else if ( amount == _ODD_SITES ) {
    start = 0;
    num_lattice_sites = op->num_even_sites;
  }
  compute_core_start_end_custom( start, start + num_lattice_sites, &core_start, &core_end, l, threading, 1 );

  // D is applied in an input-centric way
  // this makes threading a bit ugly, is there a better way?
  // compute U_mu^dagger coupling
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    in_pt = in + num_site_var * op->neighbor_table[index];
    D_vectorized = op->D_transformed_vectorized + 4 * vectorized_link_offset * op->neighbor_table[index] +
        0 * vectorized_link_offset;
    index++;
    out_pt = out + num_site_var * op->neighbor_table[index + T];
    coarse_n_hopp_op_PRECISION( out_pt, in_pt, D_vectorized, op, l );
  }
  SYNC_CORES( threading )
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    in_pt = in + num_site_var * op->neighbor_table[index];
    D_vectorized = op->D_transformed_vectorized + 4 * vectorized_link_offset * op->neighbor_table[index] +
        1 * vectorized_link_offset;
    index++;
    out_pt = out + num_site_var * op->neighbor_table[index + Z];
    coarse_n_hopp_op_PRECISION( out_pt, in_pt, D_vectorized, op, l );
  }
  SYNC_CORES( threading )
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    in_pt = in + num_site_var * op->neighbor_table[index];
    D_vectorized = op->D_transformed_vectorized + 4 * vectorized_link_offset * op->neighbor_table[index] +
        2 * vectorized_link_offset;
    index++;
    out_pt = out + num_site_var * op->neighbor_table[index + Y];
    coarse_n_hopp_op_PRECISION( out_pt, in_pt, D_vectorized, op, l );
  }
  SYNC_CORES( threading )
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    in_pt = in + num_site_var * op->neighbor_table[index];
    D_vectorized = op->D_transformed_vectorized + 4 * vectorized_link_offset * op->neighbor_table[index] +
        3 * vectorized_link_offset;
    index++;
    out_pt = out + num_site_var * op->neighbor_table[index + X];
    coarse_n_hopp_op_PRECISION( out_pt, in_pt, D_vectorized, op, l );
  }

  START_LOCKED_MASTER( threading )
  if ( op->c.comm ) {
    for ( mu = 0; mu < 4; mu++ ) {
      // communicate in +mu direction
      ghost_sendrecv_PRECISION( out, mu, +1, &( op->c ), plus_dir_param, l );
    }
    for ( mu = 0; mu < 4; mu++ ) {
      // wait for -mu direction
      ghost_wait_PRECISION( in, mu, -1, &( op->c ), minus_dir_param, l );
    }
  }
  END_LOCKED_MASTER( threading )

  if ( amount == _EVEN_SITES ) {
    start = 0;
    num_lattice_sites = op->num_even_sites;
  } else if ( amount == _ODD_SITES ) {
    start = op->num_even_sites, num_lattice_sites = op->num_odd_sites;
  }
  compute_core_start_end_custom( start, start + num_lattice_sites, &core_start, &core_end, l, threading, 1 );

  // compute U_mu couplings
  for ( i = core_start; i < core_end; i++ ) {
    index = 5 * i;
    out_pt = out + num_site_var * op->neighbor_table[index];
    D_vectorized = op->D_vectorized + 4 * vectorized_link_offset * op->neighbor_table[index];
    index++;
    in_pt = in + num_site_var * op->neighbor_table[index + T];
    coarse_n_hopp_op_PRECISION( out_pt, in_pt, D_vectorized, op, l );

    D_vectorized += vectorized_link_offset;
    in_pt = in + num_site_var * op->neighbor_table[index + Z];
    coarse_n_hopp_op_PRECISION( out_pt, in_pt, D_vectorized, op, l );

    D_vectorized += vectorized_link_offset;
    in_pt = in + num_site_var * op->neighbor_table[index + Y];
    coarse_n_hopp_op_PRECISION( out_pt, in_pt, D_vectorized, op, l );

    D_vectorized += vectorized_link_offset;
    in_pt = in + num_site_var * op->neighbor_table[index + X];
    coarse_n_hopp_op_PRECISION( out_pt, in_pt, D_vectorized, op, l );
  }

  START_LOCKED_MASTER( threading )
  if ( op->c.comm ) {
    for ( mu = 0; mu < 4; mu++ ) {
      // wait for +mu direction
      ghost_wait_PRECISION( out, mu, +1, &( op->c ), plus_dir_param, l );
    }
  }
  END_LOCKED_MASTER( threading )

  END_NO_HYPERTHREADS( threading )
#endif
}


/**
 * Odd-even solve of a coarse level (smoother and coarsest-level solver): Schur complement system on the even
 * sites with the GMRES p (on the GPU for the coarse levels that run there), odd sites by back substitution.
 *
 * @param p solver structure
 * @param op operator
 * @param l level
 * @param threading thread information
 */
void coarse_solve_odd_even_PRECISION( gmres_PRECISION_struct *p, operator_PRECISION_struct *op, level_struct *l,
                                      struct Thread *threading ) {

  int fgmres_iters = 0;
  NVTX_MASTER_PUSH( threading, "d%d odd-even GMRES", l->depth );

  SYNC_CORES( threading )
#ifdef CUDA_OPT
  // operator on the GPU: the whole solve with the vectors on the GPU
  if ( op == &( l->oe_op_PRECISION ) && cuda_coarse_oddeven_on_gpu_PRECISION( l ) ) {
    fgmres_iters = cuda_coarse_solve_odd_even_PRECISION( p, op, l, threading );
    NVTX_MASTER_POP( threading );
    return;
  }
#endif
#ifdef HALF_COARSE_OPERATORS
  // half-precision couplings from here to the end of the smoother or coarsest-level solve (solve phase only);
  // the residual computed by the caller before this function stays in single precision
  coarse_half_begin_PRECISION( op, l, threading );
#endif
  PROF_PRECISION_START( _SC, threading );
  coarse_diag_oo_inv_PRECISION( p->x, p->b, op, l, threading );
  PROF_PRECISION_STOP( _SC, 0, threading );
  PROF_PRECISION_START( _NC, threading );
  coarse_n_hopping_term_PRECISION( p->b, p->x, op, _EVEN_SITES, l, threading );
  PROF_PRECISION_STOP( _NC, 0, threading );

  int start, end;
  compute_core_start_end( p->v_start, p->v_end, &start, &end, l, threading );

//#ifdef BLOCK_JACOBI
#if 0
  if ( l->level==0 && l->p_PRECISION.block_jacobi_PRECISION.local_p.polyprec_PRECISION.update_lejas == 1 ) {
    // re-construct Lejas
    local_re_construct_lejas_PRECISION( l, threading );
  }
#endif

//#ifdef BLOCK_JACOBI
#if 0
  // if Block Jacobi is enabled, solve the problem : M^{-1}Ax = M^{-1}b
  if ( l->level==0 && p->block_jacobi_PRECISION.BJ_usable == 1 ) {
    // create a backup of b
    vector_PRECISION_copy( p->block_jacobi_PRECISION.b_backup, p->b, start, end, l );
    block_jacobi_apply_PRECISION( p->b, p->block_jacobi_PRECISION.b_backup, p, l, threading );
  }
#endif

#ifdef POLYPREC
  if ( l->level == 0 && l->p_PRECISION.polyprec_PRECISION.update_lejas == 1 ) {
    // re-construct Lejas
    re_construct_lejas_PRECISION( l, threading );
  }
#endif

#ifdef POLYPREC
  // TODO : there should be some sort of check after calling re_construct_lejas_PRECISION(...)
  //        to make sure that we can do the following function pointer assignment
  if ( l->level == 0 ) {
    START_MASTER( threading )
    p->preconditioner = p->polyprec_PRECISION.preconditioner;
    END_MASTER( threading )

    SYNC_MASTER_TO_ALL( threading )
  }
#endif

  if ( l->level == 0 ) {
#ifdef GCRODR
    fgmres_iters = flgcrodr_PRECISION( p, l, threading );
#else
    fgmres_iters = fgmres_PRECISION( p, l, threading );
#endif
  } else {
    if ( g.method == 4 ) {
#if defined( GCR_SMOOTHER ) || defined( RICHARDSON_SMOOTHER )
      // restricting GCR and Richardson to be used as smoothers at the finest level only
#ifdef GCR_SMOOTHER
      if ( p->use_gcr == 1 ) {
        fgcr_PRECISION( p, l, threading );
#else
      if ( p->use_richardson == 1 ) {
        richardson_PRECISION( p, l, threading );
#endif
      } else {
        fgmres_PRECISION( p, l, threading );
      }
#else
      fgmres_PRECISION( p, l, threading );
#endif
    } else if ( g.method == 5 ) {
      bicgstab_PRECISION( p, l, threading );
    }
  }

  if ( l->level == 0 ) {
    START_MASTER( threading )
    g.avg_b1 += fgmres_iters;
    g.avg_b2 += 1;
    g.avg_crst = g.avg_b1 / g.avg_b2;
    END_MASTER( threading )

    SYNC_MASTER_TO_ALL( threading )
    SYNC_CORES( threading )
  }

//#ifdef BLOCK_JACOBI
#if 0
  // restore the rhs
  if ( p->block_jacobi_PRECISION.BJ_usable == 1 ) {
    vector_PRECISION_copy( p->b, p->block_jacobi_PRECISION.b_backup, start, end, l );
  }
#endif

  SYNC_MASTER_TO_ALL( threading )

  //START_MASTER(threading)
  //if (g.my_rank==0) printf("coarsest gmres iters = %d\n", fgmres_iters);
  //END_MASTER(threading)

  // even to odd
  PROF_PRECISION_START( _NC, threading );
  coarse_n_hopping_term_PRECISION( p->b, p->x, op, _ODD_SITES, l, threading );
  PROF_PRECISION_STOP( _NC, 1, threading );
  PROF_PRECISION_START( _SC, threading );
  coarse_diag_oo_inv_PRECISION( p->x, p->b, op, l, threading );
  PROF_PRECISION_STOP( _SC, 1, threading );
#ifdef HALF_COARSE_OPERATORS
  coarse_half_end_PRECISION( op, threading );
#endif
  SYNC_CORES( threading )
  NVTX_MASTER_POP( threading );
}


/**
 * out = the Schur complement of the coarse odd-even operator applied to in (on the GPU for the coarse levels
 * that run there).
 *
 * @param out output vector
 * @param in input vector
 * @param op operator
 * @param l level
 * @param threading thread information
 */
void coarse_apply_schur_complement_PRECISION( vector_PRECISION out, vector_PRECISION in, operator_PRECISION_struct *op,
                                              level_struct *l, struct Thread *threading ) {

#ifdef CUDA_OPT
  if ( op == &( l->oe_op_PRECISION ) && cuda_coarse_oddeven_on_gpu_PRECISION( l ) ) {
    NVTX_MASTER_PUSH( threading, "d%d Schur complement (GPU)", l->depth );
    PROF_PRECISION_START( _NC, threading );
    cuda_coarse_apply_schur_complement_PRECISION_vectorwrapper( out, in, op, l, threading );
    PROF_PRECISION_STOP( _NC, 1, threading );
    NVTX_MASTER_POP( threading );
    return;
  }
#endif
  coarse_apply_schur_complement_PRECISION_cpu( out, in, op, l, threading );
}


/**
 * out = (D_ee - D_eo D_oo^-1 D_oe) in on the even sites, CPU version.
 *
 * @param out output vector
 * @param in input vector
 * @param op operator
 * @param l level
 * @param threading thread information
 */
void coarse_apply_schur_complement_PRECISION_cpu( vector_PRECISION out, vector_PRECISION in,
                                                  operator_PRECISION_struct *op, level_struct *l,
                                                  struct Thread *threading ) {

  // start and end indices for vector functions depending on thread
  int start;
  int end;
  // compute start and end indices for core
  // this puts zero for all other hyperthreads, so we can call functions below with all hyperthreads
  compute_core_start_end( op->num_even_sites * l->num_lattice_site_var, l->inner_vector_size, &start, &end, l,
                          threading );

  vector_PRECISION *tmp = op->buffer;

  SYNC_CORES( threading )
  PROF_PRECISION_START( _SC, threading );
  coarse_diag_ee_PRECISION( out, in, op, l, threading );
  PROF_PRECISION_STOP( _SC, 0, threading );
  SYNC_CORES( threading )
  vector_PRECISION_define( tmp[0], 0, start, end, l );
  SYNC_CORES( threading )
  PROF_PRECISION_START( _NC, threading );
  PROF_PRECISION_START( _HOPPING, threading );
  coarse_hopping_term_PRECISION( tmp[0], in, op, _ODD_SITES, l, threading );
  PROF_PRECISION_STOP( _HOPPING, 1, threading );
  PROF_PRECISION_STOP( _NC, 0, threading );
  PROF_PRECISION_START( _SC, threading );
  coarse_diag_oo_inv_PRECISION( tmp[1], tmp[0], op, l, threading );
  PROF_PRECISION_STOP( _SC, 1, threading );
  PROF_PRECISION_START( _NC, threading );
  PROF_PRECISION_START( _NHOPPING, threading );
  coarse_n_hopping_term_PRECISION( out, tmp[1], op, _EVEN_SITES, l, threading );
  PROF_PRECISION_STOP( _NHOPPING, 1, threading );
  PROF_PRECISION_STOP( _NC, 1, threading );
}


#ifdef CUDA_OPT
/**
 * unit test at setup: Schur complement of the odd-even operator on the GPU against the CPU code, on a random
 * vector (even sites, the odd sites of out are not written by either)
 *
 * @param l level
 */
static void coarse_oddeven_gpu_test_PRECISION( level_struct *l ) {

  operator_PRECISION_struct *op = &( l->oe_op_PRECISION );
  int even_size = op->num_even_sites * l->num_lattice_site_var;
  vector_PRECISION x = NULL, y_cpu = NULL, y_gpu = NULL;
  PRECISION diff, norm, tol = 1e-5;

  MALLOC( x, complex_PRECISION, l->vector_size );
  MALLOC( y_cpu, complex_PRECISION, l->vector_size );
  MALLOC( y_gpu, complex_PRECISION, l->vector_size );
  vector_PRECISION_define( x, 0, 0, l->vector_size, l );
  vector_PRECISION_define( y_cpu, 0, 0, l->vector_size, l );
  vector_PRECISION_define( y_gpu, 0, 0, l->vector_size, l );
  vector_PRECISION_define_random( x, 0, even_size, l );

  coarse_apply_schur_complement_PRECISION_cpu( y_cpu, x, op, l, no_threading );
  cuda_coarse_apply_schur_complement_PRECISION_vectorwrapper( y_gpu, x, op, l, no_threading );

  norm = global_norm_PRECISION( y_cpu, 0, even_size, l, no_threading );
  vector_PRECISION_minus( y_gpu, y_gpu, y_cpu, 0, even_size, l );
  diff = global_norm_PRECISION( y_gpu, 0, even_size, l, no_threading );
  printf0( "depth: %d, unit test of the odd-even Schur complement on the GPU: relative difference to the CPU = %e %s\n",
           l->depth, diff / norm, ( diff / norm < tol ) ? "PASS" : "FAIL" );

  FREE( x, complex_PRECISION, l->vector_size );
  FREE( y_cpu, complex_PRECISION, l->vector_size );
  FREE( y_gpu, complex_PRECISION, l->vector_size );
}
#endif


/**
 * Odd-even solve of a coarse level for the gamma5 D formulation.
 *
 * @param p solver structure
 * @param op operator
 * @param l level
 * @param threading thread information
 */
void g5D_coarse_solve_odd_even_PRECISION( gmres_PRECISION_struct *p, operator_PRECISION_struct *op, level_struct *l,
                                          struct Thread *threading ) {

  int start_even, end_even, start_odd, end_odd;
  compute_core_start_end_custom( 0, op->num_even_sites * l->num_lattice_site_var, &start_even, &end_even, l, threading,
                                 l->num_lattice_site_var );
  compute_core_start_end_custom( op->num_even_sites * l->num_lattice_site_var, l->inner_vector_size, &start_odd,
                                 &end_odd, l, threading, l->num_lattice_site_var );

  vector_PRECISION tmp = op->buffer[0];

  SYNC_CORES( threading )
  vector_PRECISION_define( tmp, 0, start_even, end_even, l );

  SYNC_CORES( threading )
  PROF_PRECISION_START( _SC, threading );
  coarse_gamma5_PRECISION( p->b, p->b, start_odd, end_odd, l );
  SYNC_CORES( threading )
  coarse_diag_oo_inv_PRECISION( p->x, p->b, op, l, threading );
  SYNC_CORES( threading )
  coarse_gamma5_PRECISION( p->b, p->b, start_odd, end_odd, l );
  PROF_PRECISION_STOP( _SC, 0, threading );
  PROF_PRECISION_START( _NC, threading );
  coarse_n_hopping_term_PRECISION( tmp, p->x, op, _EVEN_SITES, l, threading );
  PROF_PRECISION_STOP( _NC, 0, threading );
  coarse_gamma5_PRECISION( tmp, tmp, start_even, end_even, l );
  SYNC_CORES( threading )
  vector_PRECISION_plus( p->b, p->b, tmp, start_even, end_even, l );

  fgmres_PRECISION( p, l, threading );
  SYNC_CORES( threading )
  coarse_gamma5_PRECISION( p->b, p->b, start_odd, end_odd, l );
  SYNC_CORES( threading )
  coarse_diag_oo_inv_PRECISION( p->x, p->b, op, l, threading );
  SYNC_CORES( threading )

  // even to odd
  PROF_PRECISION_START( _NC, threading );
  vector_PRECISION_define( tmp, 0, start_odd, end_odd, l );
  SYNC_CORES( threading )
  coarse_n_hopping_term_PRECISION( tmp, p->x, op, _ODD_SITES, l, threading );
  PROF_PRECISION_STOP( _NC, 1, threading );
  SYNC_CORES( threading )
  PROF_PRECISION_START( _SC, threading );
  coarse_diag_oo_inv_PRECISION( p->b, tmp, op, l, threading );
  vector_PRECISION_plus( p->x, p->x, p->b, start_odd, end_odd, l );

  PROF_PRECISION_STOP( _SC, 1, threading );
  SYNC_CORES( threading )
}


/**
 * out = gamma5 times the Schur complement of the coarse odd-even operator applied to in.
 *
 * @param out output vector
 * @param in input vector
 * @param op operator
 * @param l level
 * @param threading thread information
 */
void g5D_coarse_apply_schur_complement_PRECISION( vector_PRECISION out, vector_PRECISION in,
                                                  operator_PRECISION_struct *op, level_struct *l,
                                                  struct Thread *threading ) {

  int start_even, end_even, start_odd, end_odd;
  compute_core_start_end_custom( 0, op->num_even_sites * l->num_lattice_site_var, &start_even, &end_even, l, threading,
                                 l->num_lattice_site_var );
  compute_core_start_end_custom( op->num_even_sites * l->num_lattice_site_var, l->inner_vector_size, &start_odd,
                                 &end_odd, l, threading, l->num_lattice_site_var );

  vector_PRECISION *tmp = op->buffer;

  SYNC_CORES( threading )
  PROF_PRECISION_START( _SC, threading );
  coarse_diag_ee_PRECISION( out, in, op, l, threading );
  PROF_PRECISION_STOP( _SC, 0, threading );
  SYNC_CORES( threading )
  vector_PRECISION_define( tmp[0], 0, start_odd, end_odd, l );
  SYNC_CORES( threading )
  PROF_PRECISION_START( _NC, threading );
  coarse_hopping_term_PRECISION( tmp[0], in, op, _ODD_SITES, l, threading );
  PROF_PRECISION_STOP( _NC, 0, threading );
  PROF_PRECISION_START( _SC, threading );
  coarse_diag_oo_inv_PRECISION( tmp[1], tmp[0], op, l, threading );
  PROF_PRECISION_STOP( _SC, 1, threading );
  PROF_PRECISION_START( _NC, threading );
  coarse_n_hopping_term_PRECISION( out, tmp[1], op, _EVEN_SITES, l, threading );
  PROF_PRECISION_STOP( _NC, 1, threading );
  SYNC_CORES( threading )
  coarse_gamma5_PRECISION( out, out, start_even, end_even, l );
  SYNC_CORES( threading )
}


/**
 * Test routine: checks the coarse odd-even operator against the coarse operator (prints the error).
 *
 * @param out work vector
 * @param in work vector
 * @param l level
 * @param threading thread information
 */
void coarse_odd_even_PRECISION_test( vector_PRECISION out, vector_PRECISION in, level_struct *l,
                                     struct Thread *threading ) {

  if ( g.odd_even ) {
    vector_PRECISION buf1 = NULL, buf2 = NULL;

    PUBLIC_MALLOC( buf1, complex_PRECISION, 2 * l->vector_size );
    buf2 = buf1 + l->vector_size;

    START_LOCKED_MASTER( threading )
    // transformation part
    vector_PRECISION_copy( buf1, in, 0, l->inner_vector_size, l );
    // even to odd
    vector_PRECISION_define( out, 0, l->oe_op_PRECISION.num_even_sites * l->num_lattice_site_var, l->inner_vector_size,
                             l );
    END_LOCKED_MASTER( threading )

    coarse_hopping_term_PRECISION( out, buf1, &( l->oe_op_PRECISION ), _ODD_SITES, l, threading );
    coarse_diag_oo_inv_PRECISION( buf2, out, &( l->oe_op_PRECISION ), l, threading );

    START_LOCKED_MASTER( threading )
    vector_PRECISION_plus( buf1, buf1, buf2, l->oe_op_PRECISION.num_even_sites * l->num_lattice_site_var,
                           l->inner_vector_size, l );
    END_LOCKED_MASTER( threading )

    // block diagonal part
    if ( g.method == 6 ) {
      g5D_coarse_apply_schur_complement_PRECISION( out, buf1, &( l->oe_op_PRECISION ), l, threading );
    } else {
      coarse_apply_schur_complement_PRECISION( out, buf1, &( l->oe_op_PRECISION ), l, threading );
    }

    coarse_diag_oo_PRECISION( out, buf1, &( l->oe_op_PRECISION ), l, threading );

    // back transformation part
    coarse_diag_oo_inv_PRECISION( buf2, out, &( l->oe_op_PRECISION ), l, threading );

    if ( g.method == 6 ) {
      START_LOCKED_MASTER( threading )
      coarse_gamma5_PRECISION( out, out, l->oe_op_PRECISION.num_even_sites * l->num_lattice_site_var,
                               l->inner_vector_size, l );
      vector_PRECISION_define( buf1, 0, 0, l->oe_op_PRECISION.num_even_sites * l->num_lattice_site_var, l );
      coarse_hopping_term_PRECISION( buf1, buf2, &( l->oe_op_PRECISION ), _EVEN_SITES, l, no_threading );
      coarse_gamma5_PRECISION( buf1, buf1, 0, l->oe_op_PRECISION.num_even_sites * l->num_lattice_site_var, l );
      vector_PRECISION_plus( out, out, buf1, 0, l->oe_op_PRECISION.num_even_sites * l->num_lattice_site_var, l );
      END_LOCKED_MASTER( threading )
    } else {
      coarse_hopping_term_PRECISION( out, buf2, &( l->oe_op_PRECISION ), _EVEN_SITES, l, threading );
    }

    PUBLIC_FREE( buf1, complex_PRECISION, 2 * l->vector_size );
  }
}


#ifdef HALF_COARSE_TEST
/**
 * unit test of -DHALF_COARSE_OPERATORS at the first solve: Schur complement of the odd-even operator of the
 * coarse level l with the half-precision couplings against the float ones, on a random vector (even sites)
 *
 * @param l level
 * @param threading thread information
 */
void coarse_half_test_PRECISION( level_struct *l, struct Thread *threading ) {
#if defined( HALF_COARSE_OPERATORS ) && defined( VECTORIZE_COARSE_OPERATOR_PRECISION )
  static int done[8] = { 0 };
  operator_PRECISION_struct *op = &( l->oe_op_PRECISION );
  static vector_PRECISION in = NULL, out_f = NULL, out_h = NULL;
  int ne = op->num_even_sites * l->num_lattice_site_var, save;
  if ( l->depth >= 8 || done[l->depth] || l->idle || sizeof( PRECISION ) != sizeof( float ) ) return;

  START_LOCKED_MASTER( threading )
  MALLOC( in, complex_PRECISION, l->vector_size );
  MALLOC( out_f, complex_PRECISION, l->vector_size );
  MALLOC( out_h, complex_PRECISION, l->vector_size );
  vector_PRECISION_define_random( in, 0, l->inner_vector_size, l );
  END_LOCKED_MASTER( threading )

  coarse_apply_schur_complement_PRECISION_cpu( out_f, in, op, l, threading );
  START_LOCKED_MASTER( threading )
  save = g.coarse_half_solve;
  g.coarse_half_solve = 1;
  END_LOCKED_MASTER( threading )
  coarse_half_begin_PRECISION( op, l, threading );
  coarse_apply_schur_complement_PRECISION_cpu( out_h, in, op, l, threading );
  coarse_half_end_PRECISION( op, threading );

  START_LOCKED_MASTER( threading )
  g.coarse_half_solve = save;
  double loc[2] = { 0, 0 }, glb[2];
  for ( int i = 0; i < ne; i++ ) {
    loc[0] += (double)cabs( out_h[i] - out_f[i] ) * cabs( out_h[i] - out_f[i] );
    loc[1] += (double)cabs( out_f[i] ) * cabs( out_f[i] );
  }
  MPI_Allreduce( loc, glb, 2, MPI_DOUBLE, MPI_SUM, ( l->depth == 0 ) ? g.comm_cart : l->gs_PRECISION.level_comm );
  double rel = sqrt( glb[0] / glb[1] );
  printf0( "depth: %d, unit test of the half-precision couplings of the coarse odd-even operator (CPU): "
           "relative difference to float = %e %s\n",
           l->depth, rel, rel < 1e-2 ? "PASS" : "FAIL" );
  FREE( in, complex_PRECISION, l->vector_size );
  FREE( out_f, complex_PRECISION, l->vector_size );
  FREE( out_h, complex_PRECISION, l->vector_size );
  done[l->depth] = 1;
  END_LOCKED_MASTER( threading )
#endif
}
#endif
