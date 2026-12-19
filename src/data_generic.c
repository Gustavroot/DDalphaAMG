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
 * Definition of vectors: constant, random (per-thread splitmix64 generator), and related helpers.
 */

#include "main.h"
#include <stdint.h>

// Random numbers for vector_PRECISION_define_random: one splitmix64 stream per OpenMP thread, seeded from
// dd_rng_seed (set in init.c after srand, so it depends on the rank and on "randomize test vectors" as
// before) and from the thread number. Unlike rand(), no global state and no lock: several threads can
// fill parts of a vector at the same time, and one thread fills a large vector about 10x faster.
extern unsigned long long dd_rng_seed;
static __thread uint64_t rng_state_PRECISION;
static __thread int rng_ready_PRECISION = 0;

/**
 * One step of the splitmix64 generator: advances the state and returns 64 random bits.
 *
 * @param state generator state, updated
 * @return 64 random bits
 */
static inline uint64_t splitmix64_PRECISION( uint64_t *state ) {
  uint64_t z = ( *state += 0x9E3779B97F4A7C15ULL );
  z = ( z ^ ( z >> 30 ) ) * 0xBF58476D1CE4E5B9ULL;
  z = ( z ^ ( z >> 27 ) ) * 0x94D049BB133111EBULL;
  return z ^ ( z >> 31 );
}

/**
 * Uniform random number in [0,1) from the splitmix64 stream of the calling OpenMP thread (seeded from
 * dd_rng_seed and the thread number at the first call).
 * @return the random number
 */
static inline double random_uniform_PRECISION( void ) { // uniform in [0,1)
  if ( !rng_ready_PRECISION ) {
    rng_state_PRECISION = (uint64_t)dd_rng_seed ^ ( 0xD1B54A32D192ED03ULL * (uint64_t)( omp_get_thread_num() + 1 ) );
    rng_ready_PRECISION = 1;
  }
  return (double)( splitmix64_PRECISION( &rng_state_PRECISION ) >> 11 ) * ( 1.0 / 9007199254740992.0 );
}

/**
 * (vector storage for PRECISION precision) phi[i] = value for i = start..end-1.
 *
 * @param phi vector
 * @param value value
 * @param start first index
 * @param end index after the last
 * @param l level
 */
void vector_PRECISION_define( vector_PRECISION phi, complex_PRECISION value, int start, int end, level_struct *l ) {

  int thread = omp_get_thread_num();
  if ( thread == 0 && start != end ) PROF_PRECISION_START( _SET );
  if ( phi != NULL ) {
    int i;
    for ( i = start; i < end; i++ ) phi[i] = value;
  } else {
    error0( "Error in \"vector_PRECISION_define\": pointer is null\n" );
  }
  if ( thread == 0 && start != end ) PROF_PRECISION_STOP( _SET, 1 );
}


/**
 * phi[i] = random complex number with real and imaginary parts uniform in [-0.5, 0.5), i = start..end-1.
 *
 * @param phi vector
 * @param start first index
 * @param end index after the last
 * @param l level
 */
void vector_PRECISION_define_random( vector_PRECISION phi, int start, int end, level_struct *l ) {

  int thread = omp_get_thread_num();
  if ( thread == 0 && start != end ) PROF_PRECISION_START( _SET );
  if ( phi != NULL ) {
    int i;
    for ( i = start; i < end; i++ )
      phi[i] = (PRECISION)( random_uniform_PRECISION() - 0.5 ) +
          (PRECISION)( random_uniform_PRECISION() - 0.5 ) * _Complex_I;
  } else {
    error0( "Error in \"vector_PRECISION_define_random\": pointer is null\n" );
  }
  if ( thread == 0 && start != end ) PROF_PRECISION_STOP( _SET, 1 );
}
