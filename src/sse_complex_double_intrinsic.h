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
 * SSE complex arithmetic on de-interleaved double vectors.
 */

#ifndef COMPLEX_SSE_INTRINSIC_DOUBLE_H
#define COMPLEX_SSE_INTRINSIC_DOUBLE_H

#ifdef SSE
#include "sse_double_intrinsic.h"

/**
 * c = a*b
 *
 * @param a_real real parts of a
 * @param a_imag imaginary parts of a
 * @param b_real real parts of b
 * @param b_imag imaginary parts of b
 * @param c_real real parts of c (output)
 * @param c_imag imaginary parts of c (output)
 */
static inline void cmul_pd( __m128d a_real, __m128d a_imag, __m128d b_real, __m128d b_imag, __m128d *c_real,
                            __m128d *c_imag ) {
  *c_real = _mm_mul_pd( a_imag, b_imag );
  *c_imag = _mm_mul_pd( a_imag, b_real );
  *c_real = sse_fmsub_pd( a_real, b_real, *c_real );
  *c_imag = sse_fmadd_pd( a_real, b_imag, *c_imag );
}

/**
 * c = conj(a)*b
 *
 * @param a_real real parts of a
 * @param a_imag imaginary parts of a
 * @param b_real real parts of b
 * @param b_imag imaginary parts of b
 * @param c_real real parts of c (output)
 * @param c_imag imaginary parts of c (output)
 */
static inline void cmul_conj_pd( __m128d a_real, __m128d a_imag, __m128d b_real, __m128d b_imag, __m128d *c_real,
                                 __m128d *c_imag ) {
  *c_real = _mm_mul_pd( a_imag, b_imag );
  *c_imag = _mm_mul_pd( a_imag, b_real );
  *c_real = sse_fmadd_pd( a_real, b_real, *c_real );
  *c_imag = sse_fmsub_pd( a_real, b_imag, *c_imag );
}

/**
 * c = a*b + c
 *
 * @param a_real real parts of a
 * @param a_imag imaginary parts of a
 * @param b_real real parts of b
 * @param b_imag imaginary parts of b
 * @param c_real real parts of c (output)
 * @param c_imag imaginary parts of c (output)
 */
static inline void cfmadd_pd( __m128d a_real, __m128d a_imag, __m128d b_real, __m128d b_imag, __m128d *c_real,
                              __m128d *c_imag ) {
  *c_real = sse_fmsub_pd( a_imag, b_imag, *c_real );
  *c_imag = sse_fmadd_pd( a_imag, b_real, *c_imag );
  *c_real = sse_fmsub_pd( a_real, b_real, *c_real );
  *c_imag = sse_fmadd_pd( a_real, b_imag, *c_imag );
}


/**
 * c = conj(a)*b + c
 *
 * @param a_real real parts of a
 * @param a_imag imaginary parts of a
 * @param b_real real parts of b
 * @param b_imag imaginary parts of b
 * @param c_real real parts of c (output)
 * @param c_imag imaginary parts of c (output)
 */
static inline void cfmadd_conj_pd( __m128d a_real, __m128d a_imag, __m128d b_real, __m128d b_imag, __m128d *c_real,
                                   __m128d *c_imag ) {
  *c_real = sse_fmadd_pd( a_imag, b_imag, *c_real );
  *c_imag = sse_fmsub_pd( a_imag, b_real, *c_imag );
  *c_real = sse_fmadd_pd( a_real, b_real, *c_real );
  *c_imag = sse_fmsub_pd( a_real, b_imag, *c_imag );
}


/**
 * Loads two interleaved complex doubles into separate real and imaginary registers.
 *
 * @param data interleaved complex numbers
 * @param result_re output: real parts
 * @param result_im output: imaginary parts
 */
static inline void sse_complex_deinterleaved_load_pd( double *data, __m128d *result_re, __m128d *result_im ) {
  *result_re = _mm_setr_pd( data[0], data[2] );
  *result_im = _mm_setr_pd( data[1], data[3] );
}


/**
 * Stores separate real and imaginary registers as two interleaved complex doubles.
 *
 * @param data_re real parts
 * @param data_im imaginary parts
 * @param result output: interleaved complex numbers
 */
static inline void sse_complex_interleaved_store_pd( __m128d data_re, __m128d data_im, double *result ) {
  _mm_storeu_pd( result, _mm_unpacklo_pd( data_re, data_im ) );
  _mm_storeu_pd( result + SIMD_LENGTH_double, _mm_unpackhi_pd( data_re, data_im ) );
}

#endif
#endif
