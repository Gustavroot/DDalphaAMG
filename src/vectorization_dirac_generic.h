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
 * Vectorized kernels of the Wilson operator for the setup of the coarse operator.
 */

#ifndef VECTORIZATION_DIRAC_PRECISION_HEADER
#define VECTORIZATION_DIRAC_PRECISION_HEADER

#ifdef SSE
#include "sse_dirac.h"
#endif

// caller is responsibel for checking that he needs coupling in this direction for this site
void d_neighbor_aggregate_PRECISION_vectorized( complex_PRECISION *eta1, complex_PRECISION *eta2,
                                                complex_PRECISION *phi, const int mu, schwarz_PRECISION_struct *s,
                                                level_struct *l, int site );

void d_plus_clover_aggregate_PRECISION_vectorized( complex_PRECISION *eta1, complex_PRECISION *eta2,
                                                   complex_PRECISION *phi, schwarz_PRECISION_struct *s, level_struct *l,
                                                   int site, int *direction_flags );

/**
   * eta = D phi for SIMD-length vectors (spinors vectorized, the same link for all).
   *
   * @param eta output vectors
   * @param D 3x3 link (the same for all the vectors)
   * @param phi input vectors
   */
static inline void mvm_PRECISION_vectorized_simd_length( const complex_PRECISION *eta, const complex_PRECISION *D,
                                                         const complex_PRECISION *phi ) {
#ifdef SSE
  sse_mvm_PRECISION_simd_length( eta, D, phi );
#endif
}
/**
   * eta = D phi for several vectors (spinors vectorized, the same link for all, use for multiple right-hand
   * sides).
   *
   * @param eta output vectors
   * @param D 3x3 link (the same for all the vectors)
   * @param phi input vectors
   * @param elements number of vectors (multiple of the SIMD length)
   */
static inline void mvm_PRECISION_vectorized( const complex_PRECISION *eta, const complex_PRECISION *D,
                                             const complex_PRECISION *phi, int elements ) {
#ifdef SSE
  sse_mvm_PRECISION( eta, D, phi, elements );
#endif
}

/**
   * eta = D^dagger phi for several vectors (spinors vectorized, the same link for all).
   *
   * @param eta output vectors
   * @param D 3x3 link (the same for all the vectors)
   * @param phi input vectors
   * @param elements number of vectors (multiple of the SIMD length)
   */
static inline void mvmh_PRECISION_vectorized( const complex_PRECISION *eta, const complex_PRECISION *D,
                                              const complex_PRECISION *phi, int elements ) {
#ifdef SSE
  sse_mvmh_PRECISION( eta, D, phi, elements );
#endif
}

/**
   * Spinwise out -= (1 - sign gamma_mu) in for several vectors, split in the spin 0, 1 and spin 2, 3 parts
   * (mu is according to the enum for T, Z, Y, X defined in clifford.h).
   *
   * @param out_spin0and1 output: contribution of the spin 0, 1 components
   * @param out_spin2and3 output: contribution of the spin 2, 3 components
   * @param in input vectors (one site)
   * @param elements number of vectors (multiple of the SIMD length)
   * @param mu direction (0..3)
   * @param sign sign of the term (+1 or -1)
   */
static inline void twospin_PRECISION_vectorized( complex_PRECISION *out_spin0and1, complex_PRECISION *out_spin2and3,
                                                 const complex_PRECISION *in, int elements, int mu, double sign ) {
#ifdef SSE
  sse_twospin_PRECISION( out_spin0and1, out_spin2and3, in, elements, mu, sign );
#endif
}
/**
   * Spinwise out -= (1 - gamma_T) in for several vectors, split in the spin 0, 1 and spin 2, 3 parts.
   *
   * @param out_spin0and1 output: contribution of the spin 0, 1 components
   * @param out_spin2and3 output: contribution of the spin 2, 3 components
   * @param in input vectors (one site)
   * @param elements number of vectors (multiple of the SIMD length)
   */
static inline void twospin_p_T_PRECISION_vectorized( complex_PRECISION *out_spin0and1, complex_PRECISION *out_spin2and3,
                                                     const complex_PRECISION *in, int elements ) {
  twospin_PRECISION_vectorized( out_spin0and1, out_spin2and3, in, elements, T, 1.0 );
}
/**
   * Spinwise out -= (1 + gamma_T) in for several vectors, split in the spin 0, 1 and spin 2, 3 parts.
   *
   * @param out_spin0and1 output: contribution of the spin 0, 1 components
   * @param out_spin2and3 output: contribution of the spin 2, 3 components
   * @param in input vectors (one site)
   * @param elements number of vectors (multiple of the SIMD length)
   */
static inline void twospin_n_T_PRECISION_vectorized( complex_PRECISION *out_spin0and1, complex_PRECISION *out_spin2and3,
                                                     const complex_PRECISION *in, int elements ) {
  twospin_PRECISION_vectorized( out_spin0and1, out_spin2and3, in, elements, T, -1.0 );
}
/**
   * Spinwise out -= (1 - gamma_Z) in for several vectors, split in the spin 0, 1 and spin 2, 3 parts.
   *
   * @param out_spin0and1 output: contribution of the spin 0, 1 components
   * @param out_spin2and3 output: contribution of the spin 2, 3 components
   * @param in input vectors (one site)
   * @param elements number of vectors (multiple of the SIMD length)
   */
static inline void twospin_p_Z_PRECISION_vectorized( complex_PRECISION *out_spin0and1, complex_PRECISION *out_spin2and3,
                                                     const complex_PRECISION *in, int elements ) {
  twospin_PRECISION_vectorized( out_spin0and1, out_spin2and3, in, elements, Z, 1.0 );
}
/**
   * Spinwise out -= (1 + gamma_Z) in for several vectors, split in the spin 0, 1 and spin 2, 3 parts.
   *
   * @param out_spin0and1 output: contribution of the spin 0, 1 components
   * @param out_spin2and3 output: contribution of the spin 2, 3 components
   * @param in input vectors (one site)
   * @param elements number of vectors (multiple of the SIMD length)
   */
static inline void twospin_n_Z_PRECISION_vectorized( complex_PRECISION *out_spin0and1, complex_PRECISION *out_spin2and3,
                                                     const complex_PRECISION *in, int elements ) {
  twospin_PRECISION_vectorized( out_spin0and1, out_spin2and3, in, elements, Z, -1.0 );
}
/**
   * Spinwise out -= (1 - gamma_Y) in for several vectors, split in the spin 0, 1 and spin 2, 3 parts.
   *
   * @param out_spin0and1 output: contribution of the spin 0, 1 components
   * @param out_spin2and3 output: contribution of the spin 2, 3 components
   * @param in input vectors (one site)
   * @param elements number of vectors (multiple of the SIMD length)
   */
static inline void twospin_p_Y_PRECISION_vectorized( complex_PRECISION *out_spin0and1, complex_PRECISION *out_spin2and3,
                                                     const complex_PRECISION *in, int elements ) {
  twospin_PRECISION_vectorized( out_spin0and1, out_spin2and3, in, elements, Y, 1.0 );
}
/**
   * Spinwise out -= (1 + gamma_Y) in for several vectors, split in the spin 0, 1 and spin 2, 3 parts.
   *
   * @param out_spin0and1 output: contribution of the spin 0, 1 components
   * @param out_spin2and3 output: contribution of the spin 2, 3 components
   * @param in input vectors (one site)
   * @param elements number of vectors (multiple of the SIMD length)
   */
static inline void twospin_n_Y_PRECISION_vectorized( complex_PRECISION *out_spin0and1, complex_PRECISION *out_spin2and3,
                                                     const complex_PRECISION *in, int elements ) {
  twospin_PRECISION_vectorized( out_spin0and1, out_spin2and3, in, elements, Y, -1.0 );
}
/**
   * Spinwise out -= (1 - gamma_X) in for several vectors, split in the spin 0, 1 and spin 2, 3 parts.
   *
   * @param out_spin0and1 output: contribution of the spin 0, 1 components
   * @param out_spin2and3 output: contribution of the spin 2, 3 components
   * @param in input vectors (one site)
   * @param elements number of vectors (multiple of the SIMD length)
   */
static inline void twospin_p_X_PRECISION_vectorized( complex_PRECISION *out_spin0and1, complex_PRECISION *out_spin2and3,
                                                     const complex_PRECISION *in, int elements ) {
  twospin_PRECISION_vectorized( out_spin0and1, out_spin2and3, in, elements, X, 1.0 );
}
/**
   * Spinwise out -= (1 + gamma_X) in for several vectors, split in the spin 0, 1 and spin 2, 3 parts.
   *
   * @param out_spin0and1 output: contribution of the spin 0, 1 components
   * @param out_spin2and3 output: contribution of the spin 2, 3 components
   * @param in input vectors (one site)
   * @param elements number of vectors (multiple of the SIMD length)
   */
static inline void twospin_n_X_PRECISION_vectorized( complex_PRECISION *out_spin0and1, complex_PRECISION *out_spin2and3,
                                                     const complex_PRECISION *in, int elements ) {
  twospin_PRECISION_vectorized( out_spin0and1, out_spin2and3, in, elements, X, -1.0 );
}

/**
   * Spinwise out = (1 - gamma_mu) in for SIMD-length vectors, split in the spin 0, 1 and spin 2, 3 parts (mu
   * is according to the enum for T, Z, Y, X defined in clifford.h).
   *
   * @param out_spin0and1 output: contribution of the spin 0, 1 components
   * @param out_spin2and3 output: contribution of the spin 2, 3 components
   * @param in input vectors (one site)
   * @param mu direction (0..3)
   */
static inline void twospin2_p_PRECISION_vectorized_simd_length( complex_PRECISION *out_spin0and1,
                                                                complex_PRECISION *out_spin2and3,
                                                                const complex_PRECISION *in, int mu ) {
#ifdef SSE
  sse_twospin2_p_PRECISION_simd_length( out_spin0and1, out_spin2and3, in, mu );
#endif
}
/**
   * Spinwise out = (1 - gamma_mu) in for several vectors, split in the spin 0, 1 and spin 2, 3 parts (mu is
   * according to the enum for T, Z, Y, X defined in clifford.h).
   *
   * @param out_spin0and1 output: contribution of the spin 0, 1 components
   * @param out_spin2and3 output: contribution of the spin 2, 3 components
   * @param in input vectors (one site)
   * @param elements number of vectors (multiple of the SIMD length)
   * @param mu direction (0..3)
   */
static inline void twospin2_p_PRECISION_vectorized( complex_PRECISION *out_spin0and1, complex_PRECISION *out_spin2and3,
                                                    const complex_PRECISION *in, int elements, int mu ) {
#ifdef SSE
  sse_twospin2_p_PRECISION( out_spin0and1, out_spin2and3, in, elements, mu );
#endif
}
/**
   * Spinwise out = (1 - gamma_T) in for several vectors, split in the spin 0, 1 and spin 2, 3 parts.
   *
   * @param out_spin0and1 output: contribution of the spin 0, 1 components
   * @param out_spin2and3 output: contribution of the spin 2, 3 components
   * @param in input vectors (one site)
   * @param elements number of vectors (multiple of the SIMD length)
   */
static inline void twospin2_p_T_PRECISION_vectorized( complex_PRECISION *out_spin0and1,
                                                      complex_PRECISION *out_spin2and3, const complex_PRECISION *in,
                                                      int elements ) {
  twospin2_p_PRECISION_vectorized( out_spin0and1, out_spin2and3, in, elements, T );
}
/**
   * Spinwise out = (1 - gamma_Z) in for several vectors, split in the spin 0, 1 and spin 2, 3 parts.
   *
   * @param out_spin0and1 output: contribution of the spin 0, 1 components
   * @param out_spin2and3 output: contribution of the spin 2, 3 components
   * @param in input vectors (one site)
   * @param elements number of vectors (multiple of the SIMD length)
   */
static inline void twospin2_p_Z_PRECISION_vectorized( complex_PRECISION *out_spin0and1,
                                                      complex_PRECISION *out_spin2and3, const complex_PRECISION *in,
                                                      int elements ) {
  twospin2_p_PRECISION_vectorized( out_spin0and1, out_spin2and3, in, elements, Z );
}
/**
   * Spinwise out = (1 - gamma_Y) in for several vectors, split in the spin 0, 1 and spin 2, 3 parts.
   *
   * @param out_spin0and1 output: contribution of the spin 0, 1 components
   * @param out_spin2and3 output: contribution of the spin 2, 3 components
   * @param in input vectors (one site)
   * @param elements number of vectors (multiple of the SIMD length)
   */
static inline void twospin2_p_Y_PRECISION_vectorized( complex_PRECISION *out_spin0and1,
                                                      complex_PRECISION *out_spin2and3, const complex_PRECISION *in,
                                                      int elements ) {
  twospin2_p_PRECISION_vectorized( out_spin0and1, out_spin2and3, in, elements, Y );
}
/**
   * Spinwise out = (1 - gamma_X) in for several vectors, split in the spin 0, 1 and spin 2, 3 parts.
   *
   * @param out_spin0and1 output: contribution of the spin 0, 1 components
   * @param out_spin2and3 output: contribution of the spin 2, 3 components
   * @param in input vectors (one site)
   * @param elements number of vectors (multiple of the SIMD length)
   */
static inline void twospin2_p_X_PRECISION_vectorized( complex_PRECISION *out_spin0and1,
                                                      complex_PRECISION *out_spin2and3, const complex_PRECISION *in,
                                                      int elements ) {
  twospin2_p_PRECISION_vectorized( out_spin0and1, out_spin2and3, in, elements, X );
}

/**
   * eta = the spin 0, 1 diagonal block of the clover term of one site applied to several vectors.
   *
   * @param eta output vectors
   * @param phi input vectors
   * @param clover clover term of the site
   * @param shift diagonal shift (used if csw = 0)
   * @param elements number of vectors (multiple of the SIMD length)
   */
static inline void spin0and1_site_clover_PRECISION_vectorized( const complex_PRECISION *eta,
                                                               const complex_PRECISION *phi,
                                                               const config_PRECISION clover, double shift,
                                                               int elements ) {
#ifdef SSE
  sse_spin0and1_site_clover_PRECISION( eta, phi, clover, shift, elements );
#endif
}

/**
   * eta = the spin 2, 3 diagonal block of the clover term of one site applied to several vectors.
   *
   * @param eta output vectors
   * @param phi input vectors
   * @param clover clover term of the site
   * @param shift diagonal shift (used if csw = 0)
   * @param elements number of vectors (multiple of the SIMD length)
   */
static inline void spin2and3_site_clover_PRECISION_vectorized( const complex_PRECISION *eta,
                                                               const complex_PRECISION *phi,
                                                               const config_PRECISION clover, double shift,
                                                               int elements ) {
#ifdef SSE
  sse_spin2and3_site_clover_PRECISION( eta, phi, clover, shift, elements );
#endif
}

#endif