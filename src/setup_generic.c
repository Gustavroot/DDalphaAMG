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
 * Adaptive multigrid setup: test vectors (inverse iteration, setup iterations, reading from file),
 * interpolation, coarse-grid correction, and the half-precision storage of the test vectors
 * (-DHALF_TEST_VECTORS).
 */

#include "main.h"
#include "proxies/interpolation_proxy_PRECISION.h"
#include "proxies/linsolve_proxy_PRECISION.h"
#include "proxies/operator_proxy_PRECISION.h"

#ifdef HALF_TEST_VECTORS
#if !defined( __FLT16_MAX__ )
#error "-DHALF_TEST_VECTORS needs a compiler with the _Float16 type"
#endif
// -----------------------------------------------------------------------------------------------------------
// Test vectors in half precision outside the setup (-DHALF_TEST_VECTORS). After the setup the test vectors
// are needed only by a later setup (iterative setup, re-setup), not by the solver, which uses the
// interpolation operator is_PRECISION.op. Between setups they are therefore stored in half precision:
// v = scale * h, h in [-1,1] (_Float16), one scale per chunk of TV_HALF_CHUNK complex entries, so that
// the relative error is ~5e-4 with respect to the largest entry of the chunk. The same holds for the
// interpolation vectors when they are allocated (layout without INTERPOLATION_SETUP_LAYOUT_OPTIMIZED).
// The setup functions convert them back to single/double precision before using them.
// -----------------------------------------------------------------------------------------------------------
#define TV_HALF_CHUNK 2048 // complex entries per scale
#define TV_HALF_BLOCK 256 // real entries converted at a time (local buffer)
#define TV_HALF_FIRST ( (size_t)1 << 16 ) // real entries of the first, sequential round

/**
 * Number of scales of the half-precision storage for a given number of complex entries (one per
 * TV_HALF_CHUNK entries).
 *
 * @param entries number of complex entries
 */
static size_t tv_half_scales( size_t entries ) {
  return ( entries + TV_HALF_CHUNK - 1 ) / TV_HALF_CHUNK;
}

/**
 * real entries [a, b) of x (PRECISION) -> h (_Float16, same index), one scale per 2*TV_HALF_CHUNK reals.
 * Each block is read completely before it is written, so h may overlap x as long as the bytes written belong
 * to entries already read (see vectors_to_half_PRECISION)
 *
 * @param x input real entries
 * @param h output half entries (may overlap x, see above)
 * @param scale scales, one per 2*TV_HALF_CHUNK reals
 * @param a first real entry
 * @param b end of the real entries (exclusive)
 */
static void tv_half_convert_PRECISION( const PRECISION *x, _Float16 *h, const float *scale, size_t a, size_t b ) {
  float buf[TV_HALF_BLOCK];
  for ( size_t i = a; i < b; i += TV_HALF_BLOCK ) {
    const size_t m = ( b - i < TV_HALF_BLOCK ) ? b - i : TV_HALF_BLOCK;
    for ( size_t k = 0; k < m; k++ ) buf[k] = (float)x[i + k];
    for ( size_t k = 0; k < m; k++ ) h[i + k] = (_Float16)( buf[k] / scale[( i + k ) / ( 2 * TV_HALF_CHUNK )] );
  }
}

/**
 * vectors v[0..n-1] (contiguous, length len each, v[0] allocated with MALLOC_HUGEPAGES) -> half precision,
 * in place: the half entries are written into the same buffer, which is then shrunk, so that the memory in
 * use never exceeds the float/double vectors. The half entry i takes the bytes [2i, 2i+2), i.e. part of real
 * entry 2i/sizeof(PRECISION) <= i/2. After a sequential first round on [0, F), the rounds convert [lo, 2 lo)
 * in parallel: they write only entries < lo, all read in the previous rounds, and read only entries >= lo,
 * which no thread of the round writes.
 *
 * @param v vectors (v[0] is shrunk in place, the pointers become invalid)
 * @param n number of vectors
 * @param len length of each vector (complex entries)
 * @param half output: the half-precision copy
 * @param scale output: the scales
 * @param threading thread information
 */
static void vectors_to_half_PRECISION( complex_PRECISION **v, int n, size_t len, void **half, float **scale,
                                       struct Thread *threading ) {
  const size_t E = 2 * (size_t)n * len, ns = tv_half_scales( (size_t)n * len );
  START_LOCKED_MASTER( threading )
  MALLOC( *scale, float, ns );
  END_LOCKED_MASTER( threading )
  const PRECISION *x = (const PRECISION *)v[0];
  _Float16 *h = (_Float16 *)v[0];
  // scales: largest |entry| of every chunk
  if ( threading->thread == 0 ) {
    const size_t c0 = ns * threading->core / threading->n_core, c1 = ns * ( threading->core + 1 ) / threading->n_core;
    for ( size_t c = c0; c < c1; c++ ) {
      const size_t j0 = c * 2 * TV_HALF_CHUNK, j1 = ( j0 + 2 * TV_HALF_CHUNK < E ) ? j0 + 2 * TV_HALF_CHUNK : E;
      float m = 0;
      for ( size_t j = j0; j < j1; j++ ) {
        float a = fabsf( (float)x[j] );
        if ( a > m ) m = a;
      }
      ( *scale )[c] = ( m > 0 ) ? m : 1;
    }
  }
  SYNC_CORES( threading )
  // first round, sequential
  START_MASTER( threading )
  tv_half_convert_PRECISION( x, h, *scale, 0, ( E < TV_HALF_FIRST ) ? E : TV_HALF_FIRST );
  END_MASTER( threading )
  SYNC_CORES( threading )
  // doubling rounds, in parallel
  for ( size_t lo = TV_HALF_FIRST; lo < E; lo *= 2 ) {
    const size_t hi = ( 2 * lo < E ) ? 2 * lo : E, w = hi - lo;
    if ( threading->thread == 0 )
      tv_half_convert_PRECISION( x, h, *scale, lo + w * threading->core / threading->n_core,
                                 lo + w * ( threading->core + 1 ) / threading->n_core );
    SYNC_CORES( threading )
  }
  START_LOCKED_MASTER( threading )
  void *p = realloc( v[0], E * sizeof( _Float16 ) ); // shrink to the half entries
  *half = ( p != NULL ) ? p : (void *)v[0];
  g.cur_storage -= ( E * ( sizeof( PRECISION ) - sizeof( _Float16 ) ) ) / ( 1024.0 * 1024.0 );
  for ( int k = 0; k < n; k++ ) v[k] = NULL;
  END_LOCKED_MASTER( threading )
}

/**
 * half copy -> vectors v[0..n-1] (allocated again with MALLOC_HUGEPAGES, aligned), the half copy is freed
 *
 * @param v output: the vectors, allocated again
 * @param n number of vectors
 * @param len length of each vector (complex entries)
 * @param half half-precision copy, freed
 * @param scale scales, freed
 * @param threading thread information
 */
static void vectors_to_float_PRECISION( complex_PRECISION **v, int n, size_t len, void **half, float **scale,
                                        struct Thread *threading ) {
  const size_t E = 2 * (size_t)n * len, ns = tv_half_scales( (size_t)n * len );
  START_LOCKED_MASTER( threading )
  v[0] = NULL;
  MALLOC_HUGEPAGES( v[0], complex_PRECISION, (size_t)n * len, 128 );
  for ( int k = 1; k < n; k++ ) v[k] = v[0] + k * len;
  END_LOCKED_MASTER( threading )
  if ( threading->thread == 0 ) {
    PRECISION *x = (PRECISION *)v[0];
    const _Float16 *h = (const _Float16 *)( *half );
    const size_t j0 = E * threading->core / threading->n_core, j1 = E * ( threading->core + 1 ) / threading->n_core;
    for ( size_t j = j0; j < j1; j++ ) x[j] = (PRECISION)( ( *scale )[j / ( 2 * TV_HALF_CHUNK )] * (float)h[j] );
  }
  START_LOCKED_MASTER( threading )
  FREE( *half, unsigned int, (size_t)n *len );
  FREE( *scale, float, ns );
  END_LOCKED_MASTER( threading )
}

/**
 * after a setup: test vectors (and interpolation vectors, if allocated) of level l to half precision
 *
 * @param l level
 * @param threading thread information
 */
void test_vectors_PRECISION_to_half( level_struct *l, struct Thread *threading ) {
  interpolation_PRECISION_struct *is = &( l->is_PRECISION );
  if ( is->test_vector != NULL && is->test_vector[0] != NULL )
    vectors_to_half_PRECISION( is->test_vector, l->num_eig_vect, (size_t)l->inner_vector_size, &( is->tv_half ),
                               &( is->tv_half_scale ), threading );
  if ( is->interpolation != NULL && is->interpolation[0] != NULL )
    vectors_to_half_PRECISION( is->interpolation, l->num_eig_vect, (size_t)l->vector_size, &( is->ip_half ),
                               &( is->ip_half_scale ), threading );
}

/**
 * before a setup: back to single/double precision (nothing to do if they are not in half precision)
 *
 * @param l level
 * @param threading thread information
 */
void test_vectors_PRECISION_to_float( level_struct *l, struct Thread *threading ) {
  interpolation_PRECISION_struct *is = &( l->is_PRECISION );
  if ( is->tv_half != NULL )
    vectors_to_float_PRECISION( is->test_vector, l->num_eig_vect, (size_t)l->inner_vector_size, &( is->tv_half ),
                                &( is->tv_half_scale ), threading );
  if ( is->ip_half != NULL )
    vectors_to_float_PRECISION( is->interpolation, l->num_eig_vect, (size_t)l->vector_size, &( is->ip_half ),
                                &( is->ip_half_scale ), threading );
}

/**
 * with the interpolation freed: frees the half copies (one thread)
 *
 * @param l level
 */
void test_vectors_PRECISION_half_free( level_struct *l ) {
  interpolation_PRECISION_struct *is = &( l->is_PRECISION );
  const int n = l->num_eig_vect;
  if ( is->tv_half != NULL ) {
    const size_t len = l->inner_vector_size;
    FREE( is->tv_half, unsigned int, (size_t)n *len );
    FREE( is->tv_half_scale, float, tv_half_scales( (size_t)n * len ) );
  }
  if ( is->ip_half != NULL ) {
    const size_t len = l->vector_size;
    FREE( is->ip_half, unsigned int, (size_t)n *len );
    FREE( is->ip_half_scale, float, tv_half_scales( (size_t)n * len ) );
  }
}
#endif

void inv_iter_2lvl_extension_setup_PRECISION( int setup_iter, level_struct *l, struct Thread *threading );
void inv_iter_inv_fcycle_PRECISION( int setup_iter, level_struct *l, struct Thread *threading );
void testvector_analysis_PRECISION( vector_PRECISION *test_vectors, level_struct *l, struct Thread *threading );
void read_tv_from_file_PRECISION( level_struct *l, struct Thread *threading );

/**
 * Sets up the coarse-grid correction of level l: coarse operator, Schwarz or coarsest-level structures and
 * the gathering of the next level, then the next level recursively (or the coarsest-level solver).
 *
 * @param l level
 * @param threading thread information
 */
void coarse_grid_correction_PRECISION_setup( level_struct *l, struct Thread *threading ) {

  if ( !l->idle ) {

    START_LOCKED_MASTER( threading )
    coarse_operator_PRECISION_alloc( l );
#ifndef INTERPOLATION_SETUP_LAYOUT_OPTIMIZED_PRECISION
    coarse_operator_PRECISION_setup( l->is_PRECISION.interpolation, l );
    END_LOCKED_MASTER( threading )
#else
    END_LOCKED_MASTER( threading )
    coarse_operator_PRECISION_setup_vectorized( l->is_PRECISION.op, l, threading );
#endif

    START_LOCKED_MASTER( threading )
    if ( !l->next_level->idle ) {
      if ( l->next_level->level > 0 ) {
        schwarz_PRECISION_alloc( &( l->next_level->s_PRECISION ), l->next_level );
        schwarz_layout_PRECISION_define( &( l->next_level->s_PRECISION ), l->next_level );
      } else {
        operator_PRECISION_alloc( &( l->next_level->s_PRECISION.op ), _ORDINARY, l->next_level );
        operator_PRECISION_define( &( l->next_level->s_PRECISION.op ), l->next_level );
        interpolation_PRECISION_alloc( l->next_level );
      }
    } else {
      interpolation_PRECISION_dummy_alloc( l->next_level );
    }

    conf_PRECISION_gather( &( l->next_level->s_PRECISION.op ), &( l->next_level->op_PRECISION ), l->next_level );

    END_LOCKED_MASTER( threading )

    if ( !l->next_level->idle && l->next_level->level > 0 ) {
      START_LOCKED_MASTER( threading )
      schwarz_PRECISION_boundary_update( &( l->next_level->s_PRECISION ), l->next_level );
      END_LOCKED_MASTER( threading )
      if ( g.method >= 4 && g.odd_even ) {
        START_LOCKED_MASTER( threading )
        coarse_oddeven_setup_PRECISION( &( l->next_level->s_PRECISION.op ), _REORDER, l->next_level );
        END_LOCKED_MASTER( threading )
      }
      coarse_operator_PRECISION_set_couplings( &( l->next_level->s_PRECISION.op ), l->next_level, threading );
      START_LOCKED_MASTER( threading )
      l->next_level->p_PRECISION.op = &( l->next_level->s_PRECISION.op );
      END_LOCKED_MASTER( threading )
    }
    if ( !l->next_level->idle && l->next_level->level == 0 && g.odd_even ) {
      START_LOCKED_MASTER( threading )
      coarse_oddeven_setup_PRECISION( &( l->next_level->s_PRECISION.op ), _NO_REORDERING, l->next_level );
      END_LOCKED_MASTER( threading )
    } else if ( !l->next_level->idle && l->next_level->level == 0 ) {
      coarse_operator_PRECISION_set_couplings( &( l->next_level->s_PRECISION.op ), l->next_level, threading );
    }
  }

  if ( l->next_level->level > 0 ) {
    next_level_setup( NULL, l->next_level, threading );
    START_LOCKED_MASTER( threading )
    if ( !l->next_level->idle ) interpolation_PRECISION_alloc( l->next_level );
    END_LOCKED_MASTER( threading )
    SYNC_HYPERTHREADS( threading )
    if ( !l->idle ) {
      for ( int i = 0; i < MIN( l->next_level->num_eig_vect, l->num_eig_vect ); i++ ) {
        restrict_PRECISION( l->next_level->is_PRECISION.test_vector[i], l->is_PRECISION.test_vector[i], l, threading );
      }
      START_LOCKED_MASTER( threading )
      for ( int i = MIN( l->next_level->num_eig_vect, l->num_eig_vect ); i < l->next_level->num_eig_vect; i++ ) {
        if ( !l->next_level->idle )
          vector_PRECISION_define_random( l->next_level->is_PRECISION.test_vector[i], 0,
                                          l->next_level->inner_vector_size, l->next_level );
      }
      END_LOCKED_MASTER( threading )
    }
    if ( !l->next_level->idle ) interpolation_PRECISION_define( NULL, l->next_level, threading );

    coarse_grid_correction_PRECISION_setup( l->next_level, threading );
  }
}


/**
 * Iterative setup phase: improves the test vectors with setup_iter iterations of the method selected by
 * g.interpolation (inverse iteration with F-cycles, 2-level extension or test vectors from a file), then
 * rebuilds the hierarchy.
 *
 * @param setup_iter number of setup iterations
 * @param l level
 * @param threading thread information
 */
void iterative_PRECISION_setup( int setup_iter, level_struct *l, struct Thread *threading ) {
  if ( l->depth == 0 ) {
    switch ( g.interpolation ) {
      case 2:
        inv_iter_inv_fcycle_PRECISION( setup_iter, l, threading );
        break;
      case 3:
        inv_iter_inv_fcycle_PRECISION( setup_iter, l, threading );
        break;
      case 4:
        read_tv_from_file_PRECISION( l, threading );
        break;
      default:
        inv_iter_2lvl_extension_setup_PRECISION( setup_iter, l, threading );
        break;
    }
  }

  level_struct *lp = l;
  while ( lp->level > 0 ) {
    testvector_analysis_PRECISION( lp->is_PRECISION.test_vector, lp, threading );
    lp = lp->next_level;
    if ( lp == NULL ) break;
  }
}


/**
 * Reads the test vectors of the finest level from file (one or several files) and builds the hierarchy from
 * them.
 *
 * @param l level
 * @param threading thread information
 */
void read_tv_from_file_PRECISION( level_struct *l, struct Thread *threading ) {

  if ( l->depth == 0 ) {
    if ( g.tv_io_single_file ) {
      START_LOCKED_MASTER( threading )
      vector_io_single_file( NULL, NULL, g.tv_io_file_name, _READ, l->num_eig_vect, "test vectors", l );
      END_LOCKED_MASTER( threading )
      re_setup_PRECISION( l, threading );
    } else {
      START_LOCKED_MASTER( threading )

      int n = l->num_eig_vect, i;
      //char filename[STRINGLENGTH+1];
      char filename[STRINGLENGTH + 11];
      vector_double tmp = NULL;

      MALLOC( tmp, complex_double, l->inner_vector_size );

      for ( i = 0; i < n; i++ ) {
        sprintf( filename, "%s.%02d", g.tv_io_file_name, i );
        printf0( "%s.%02d\n", g.tv_io_file_name, i );
        vector_io( (double *)tmp, filename, _READ, l );
        trans_PRECISION( l->is_PRECISION.test_vector[i], tmp, l->s_PRECISION.op.translation_table, l, no_threading );
      }

      FREE( tmp, complex_double, l->inner_vector_size );

      END_LOCKED_MASTER( threading )

      re_setup_PRECISION( l, threading );
    }
  }
}


/**
 * Frees the coarse-grid correction of level l (next levels first).
 *
 * @param l level
 */
void coarse_grid_correction_PRECISION_free( level_struct *l ) {

  next_level_free( l->next_level );

  if ( !l->idle ) {
    if ( !l->next_level->idle ) {
      if ( l->next_level->level > 0 ) {
        schwarz_PRECISION_free( &( l->next_level->s_PRECISION ), l->next_level );
        if ( g.method >= 4 && g.odd_even ) { coarse_oddeven_free_PRECISION( l->next_level ); }
      } else {
        operator_PRECISION_free( &( l->next_level->s_PRECISION.op ), _ORDINARY, l->next_level );
        interpolation_PRECISION_free( l->next_level );
        if ( g.odd_even ) coarse_oddeven_free_PRECISION( l->next_level );
      }
    } else {
      interpolation_PRECISION_dummy_free( l->next_level );
    }
    interpolation_PRECISION_free( l );
    coarse_operator_PRECISION_free( l );
  }
}


/**
 * Defines the interpolation of level l from the vectors V (initial setup: also builds the test vectors with
 * smoother iterations), orthonormalized on the aggregates.
 *
 * @param V vectors spanning the interpolation
 * @param l level
 * @param threading thread information
 */
void interpolation_PRECISION_define( vector_double *V, level_struct *l, struct Thread *threading ) {

  int k, i, n = l->num_eig_vect, pc = 0, pi = 1, pn = n * 10;
  vector_PRECISION *buffer = NULL;
  int start = threading->start_index[l->depth];
  int end = threading->end_index[l->depth];

  if ( V == NULL ) {

    PUBLIC_MALLOC( buffer, complex_PRECISION *, 3 );
    START_MASTER( threading )
    buffer[0] = NULL;
    END_MASTER( threading )
    PUBLIC_MALLOC( buffer[0], complex_PRECISION, l->vector_size * 3 );

    START_MASTER( threading )
    for ( i = 1; i < 3; i++ ) buffer[i] = buffer[0] + l->vector_size * i;
    if ( g.print > 0 ) printf0( "initial definition --- depth: %d\n", l->depth );
    if ( g.print > 0 ) {
      printf0( "\033[0;42m\033[1;37m|" );
      fflush( 0 );
    }
    END_MASTER( threading )


    for ( k = 0; k < n; k++ ) {
      //       if ( l->depth == 0 ) {
      START_LOCKED_MASTER( threading )
      vector_PRECISION_define_random( l->is_PRECISION.test_vector[k], 0, l->inner_vector_size, l );
      END_LOCKED_MASTER( threading )
      //       }

      // TODO : explore further error caused here by multiple OpenMP threads when GPU-enabled

      smoother_PRECISION( buffer[0], NULL, l->is_PRECISION.test_vector[k], 2, _NO_RES, _NO_SHIFT, l, threading );
      vector_PRECISION_copy( l->is_PRECISION.test_vector[k], buffer[0], start, end, l );

      smoother_PRECISION( buffer[0], NULL, l->is_PRECISION.test_vector[k], g.method >= 4 ? 1 : 3, _NO_RES, _NO_SHIFT, l,
                          threading );
      vector_PRECISION_copy( l->is_PRECISION.test_vector[k], buffer[0], start, end, l );

      smoother_PRECISION( buffer[0], NULL, l->is_PRECISION.test_vector[k], g.method >= 4 ? 1 : 5, _NO_RES, _NO_SHIFT, l,
                          threading );
      vector_PRECISION_copy( l->is_PRECISION.test_vector[k], buffer[0], start, end, l );

      pc += 10;
      START_MASTER( threading )
      if ( pc >= 0.2 * pi * pn ) {
        if ( g.print > 0 ) printf0( "%4d%% |", 20 * pi );
        if ( g.my_rank == 0 ) fflush( 0 );
        pi++;
      }
      END_MASTER( threading )
    }

    PUBLIC_FREE( buffer[0], complex_PRECISION, l->vector_size * 3 );
    PUBLIC_FREE( buffer, complex_PRECISION *, 3 );

    for ( k = 0; k < n; k++ ) {
      vector_PRECISION_real_scale(
          l->is_PRECISION.test_vector[k], l->is_PRECISION.test_vector[k],
          1.0 / global_norm_PRECISION( l->is_PRECISION.test_vector[k], 0, l->inner_vector_size, l, threading ), start,
          end, l );
    }

    START_MASTER( threading )
    if ( g.print > 0 ) printf0( "\033[0m\n" );
    END_MASTER( threading )

  } else {
    for ( i = 0; i < n; i++ ) {
      trans_PRECISION( l->is_PRECISION.test_vector[i], V[i], l->s_PRECISION.op.translation_table, l, threading );
    }
  }

#ifndef INTERPOLATION_SETUP_LAYOUT_OPTIMIZED_PRECISION
  for ( k = 0; k < n; k++ ) {
    vector_PRECISION_copy( l->is_PRECISION.interpolation[k], l->is_PRECISION.test_vector[k], start, end, l );
  }
#endif


  testvector_analysis_PRECISION( l->is_PRECISION.test_vector, l, threading );

#ifdef INTERPOLATION_SETUP_LAYOUT_OPTIMIZED_PRECISION
  define_interpolation_PRECISION_operator( l->is_PRECISION.test_vector, l, threading );
  gram_schmidt_on_aggregates_PRECISION_vectorized( l->is_PRECISION.op, n, l, threading );
#else
  gram_schmidt_on_aggregates_PRECISION( l->is_PRECISION.interpolation, n, l, threading );
  define_interpolation_PRECISION_operator( l->is_PRECISION.interpolation, l, threading );
#endif
}


/**
 * Rebuilds interpolation, coarse operators and coarse-grid corrections of all levels from the current test
 * vectors (half-precision test vectors converted back first).
 *
 * @param l level
 * @param threading thread information
 */
void re_setup_PRECISION( level_struct *l, struct Thread *threading ) {
#ifdef HALF_TEST_VECTORS
  if ( l->level > 0 ) test_vectors_PRECISION_to_float( l, threading );
#endif

  if ( l->level > 0 ) {
    if ( !l->idle ) {
#ifdef INTERPOLATION_SETUP_LAYOUT_OPTIMIZED_PRECISION
      define_interpolation_PRECISION_operator( l->is_PRECISION.test_vector, l, threading );
      gram_schmidt_on_aggregates_PRECISION_vectorized( l->is_PRECISION.op, l->num_eig_vect, l, threading );
      if ( l->depth > 0 )
        gram_schmidt_on_aggregates_PRECISION_vectorized( l->is_PRECISION.op, l->num_eig_vect, l, threading );
      coarse_operator_PRECISION_setup_vectorized( l->is_PRECISION.op, l, threading );
      START_LOCKED_MASTER( threading )
#else
      for ( int i = 0; i < l->num_eig_vect; i++ ) {
        vector_PRECISION_copy( l->is_PRECISION.interpolation[i], l->is_PRECISION.test_vector[i],
                               threading->start_index[l->depth], threading->end_index[l->depth], l );
      }
      gram_schmidt_on_aggregates_PRECISION( l->is_PRECISION.interpolation, l->num_eig_vect, l, threading );
      if ( l->depth > 0 )
        gram_schmidt_on_aggregates_PRECISION( l->is_PRECISION.interpolation, l->num_eig_vect, l, threading );
      define_interpolation_PRECISION_operator( l->is_PRECISION.interpolation, l, threading );
      START_LOCKED_MASTER( threading )
      coarse_operator_PRECISION_setup( l->is_PRECISION.interpolation, l );
#endif
      conf_PRECISION_gather( &( l->next_level->s_PRECISION.op ), &( l->next_level->op_PRECISION ), l->next_level );
      END_LOCKED_MASTER( threading )
      if ( !l->next_level->idle && l->next_level->level > 0 ) {
        START_LOCKED_MASTER( threading )
        schwarz_PRECISION_boundary_update( &( l->next_level->s_PRECISION ), l->next_level );
        END_LOCKED_MASTER( threading )
        if ( g.method >= 4 && g.odd_even ) {
          coarse_oddeven_re_setup_PRECISION( &( l->next_level->s_PRECISION.op ), _REORDER, l->next_level, threading );
        }
        //else {
        coarse_operator_PRECISION_set_couplings( &( l->next_level->s_PRECISION.op ), l->next_level, threading );
        //}
      }
      if ( !l->next_level->idle && l->next_level->level == 0 && g.odd_even ) {
        coarse_oddeven_re_setup_PRECISION( &( l->next_level->s_PRECISION.op ), _NO_REORDERING, l->next_level,
                                           threading );
      } else if ( !l->next_level->idle && l->next_level->level == 0 ) {
        coarse_operator_PRECISION_set_couplings( &( l->next_level->s_PRECISION.op ), l->next_level, threading );
      }
      re_setup_PRECISION( l->next_level, threading );
    }
  }
//#if defined(POLYPREC) || defined(GCRODR) || defined(BLOCK_JACOBI)
#if defined( POLYPREC ) || defined( GCRODR )
  else {

    SYNC_MASTER_TO_ALL( threading )
    SYNC_CORES( threading )

    START_MASTER( threading )

    // this runs on level 0 only
#ifdef POLYPREC
    l->p_PRECISION.polyprec_PRECISION.update_lejas = 1;
    l->p_PRECISION.polyprec_PRECISION.preconditioner = NULL;
#endif
#ifdef GCRODR
    l->p_PRECISION.gcrodr_PRECISION.update_CU = 1;
    l->p_PRECISION.gcrodr_PRECISION.upd_ctr = 0;
    l->p_PRECISION.gcrodr_PRECISION.CU_usable = 0;
#endif
//#ifdef BLOCK_JACOBI
#if 0
    l->p_PRECISION.block_jacobi_PRECISION.local_p.polyprec_PRECISION.update_lejas = 1;
    l->p_PRECISION.block_jacobi_PRECISION.BJ_usable = 0;
#endif

    END_MASTER( threading )

    // TODO : some flags being set within this function are redundant as of
    //        the ones set above
    coarsest_level_resets_PRECISION( l, threading );

    SYNC_MASTER_TO_ALL( threading )
    SYNC_CORES( threading )
  }
#endif
}


/**
 * Setup iterations of the 2-level extension: on each level the test vectors are improved with the
 * coarse-grid correction of the next level and smoothing, then the next level is set up.
 *
 * @param setup_iter number of setup iterations
 * @param l level
 * @param threading thread information
 */
void inv_iter_2lvl_extension_setup_PRECISION( int setup_iter, level_struct *l, struct Thread *threading ) {

  if ( !l->idle ) {
    vector_PRECISION buf1 = NULL;
    gmres_PRECISION_struct gmres;

    // TODO: bugfix - threading, etc

    START_LOCKED_MASTER( threading )
    MALLOC( buf1, complex_PRECISION, l->vector_size );
    fgmres_PRECISION_struct_init( &gmres );
    fgmres_PRECISION_struct_alloc( g.coarse_iter, g.coarse_restart, l->next_level->vector_size, g.coarse_tol,
                                   _COARSE_GMRES, _NOTHING, NULL, apply_coarse_operator_PRECISION, &gmres,
                                   l->next_level );

    if ( g.odd_even && l->next_level->level == 0 )
      gmres.v_end = l->next_level->oe_op_PRECISION.num_even_sites * l->next_level->num_lattice_site_var;
    END_LOCKED_MASTER( threading )

    for ( int k = 0; k < setup_iter; k++ ) {
      int pc = 0, pi = 1, pn = l->num_eig_vect * l->post_smooth_iter;
      START_MASTER( threading )
      printf0( "depth: %d, 2lvl correction step number %d...\n", l->depth, k + 1 );
      printf0( "\033[0;42m\033[1;37m|" );
      fflush( 0 );
      END_MASTER( threading )
      for ( int i = 0; i < l->num_eig_vect; i++ ) {
        restrict_PRECISION( gmres.b, l->is_PRECISION.test_vector[i], l, threading );
        if ( !l->next_level->idle ) {
          if ( g.odd_even && l->next_level->level == 0 ) {
            coarse_solve_odd_even_PRECISION( &gmres, &( l->next_level->oe_op_PRECISION ), l->next_level, threading );
          } else {
            fgmres_PRECISION( &gmres, l->next_level, threading );
          }
        }
        interpolate3_PRECISION( buf1, gmres.x, l, threading );
        smoother_PRECISION( buf1, NULL, l->is_PRECISION.test_vector[i], l->post_smooth_iter, _RES, _NO_SHIFT, l,
                            threading );
        vector_PRECISION_real_scale( l->is_PRECISION.test_vector[i], buf1,
                                     1.0 / global_norm_PRECISION( buf1, 0, l->inner_vector_size, l, threading ),
                                     threading->start_index[l->depth], threading->end_index[l->depth], l );
        pc += l->post_smooth_iter;
        START_MASTER( threading )
        if ( pc >= 0.2 * pi * pn ) {
          printf0( "%4d%% |", 20 * pi );
          fflush( 0 );
          pi++;
        }
        END_MASTER( threading )
      }
      START_MASTER( threading )
      printf0( "\033[0m\n" );
      END_MASTER( threading )

#ifdef INTERPOLATION_SETUP_LAYOUT_OPTIMIZED_PRECISION
      define_interpolation_PRECISION_operator( l->is_PRECISION.test_vector, l, threading );
      gram_schmidt_on_aggregates_PRECISION_vectorized( l->is_PRECISION.op, l->num_eig_vect, l, threading );
      if ( l->depth > 0 )
        gram_schmidt_on_aggregates_PRECISION_vectorized( l->is_PRECISION.op, l->num_eig_vect, l, threading );
      coarse_operator_PRECISION_setup_vectorized( l->is_PRECISION.op, l, threading );
      START_LOCKED_MASTER( threading )
#else
      for ( int i = 0; i < l->num_eig_vect; i++ )
        vector_PRECISION_copy( l->is_PRECISION.interpolation[i], l->is_PRECISION.test_vector[i],
                               threading->start_index[l->depth], threading->end_index[l->depth], l );
      gram_schmidt_on_aggregates_PRECISION( l->is_PRECISION.interpolation, l->num_eig_vect, l, threading );
      if ( l->depth > 0 )
        gram_schmidt_on_aggregates_PRECISION( l->is_PRECISION.interpolation, l->num_eig_vect, l, threading );
      define_interpolation_PRECISION_operator( l->is_PRECISION.interpolation, l, threading );
      START_LOCKED_MASTER( threading )
      coarse_operator_PRECISION_setup( l->is_PRECISION.interpolation, l );
#endif
      conf_PRECISION_gather( &( l->next_level->s_PRECISION.op ), &( l->next_level->op_PRECISION ), l->next_level );
      END_LOCKED_MASTER( threading )
      if ( !l->next_level->idle && l->next_level->level > 0 ) {
        START_LOCKED_MASTER( threading )
        schwarz_PRECISION_boundary_update( &( l->next_level->s_PRECISION ), l->next_level );
        END_LOCKED_MASTER( threading )
        if ( g.method >= 4 && g.odd_even ) {
          coarse_oddeven_re_setup_PRECISION( &( l->next_level->s_PRECISION.op ), _REORDER, l->next_level, threading );
        } else {
          coarse_operator_PRECISION_set_couplings( &( l->next_level->s_PRECISION.op ), l->next_level, threading );
        }
      }
      if ( !l->next_level->idle && l->next_level->level == 0 && g.odd_even ) {
        coarse_oddeven_re_setup_PRECISION( &( l->next_level->s_PRECISION.op ), _NO_REORDERING, l->next_level,
                                           threading );
      } else if ( !l->next_level->idle && l->next_level->level == 0 ) {
        coarse_operator_PRECISION_set_couplings( &( l->next_level->s_PRECISION.op ), l->next_level, threading );
      }
    }

    if ( l->level > 1 ) inv_iter_2lvl_extension_setup_PRECISION( setup_iter, l->next_level, threading );

    START_LOCKED_MASTER( threading )
    FREE( buf1, complex_PRECISION, l->vector_size );
    fgmres_PRECISION_struct_free( &gmres, l );
    END_LOCKED_MASTER( threading )
  }
}


/**
 * Sets the tolerance of the K-cycle solvers of level l and of all the coarser levels.
 *
 * @param tol relative tolerance
 * @param l level
 */
void set_kcycle_tol_PRECISION( PRECISION tol, level_struct *l ) {

  if ( !l->idle ) l->p_PRECISION.tol = tol;

  if ( l->level > 1 ) set_kcycle_tol_PRECISION( tol, l->next_level );
}


/**
 * Replaces test vector i with the normalized solution of the last solve, on level l and the coarser levels.
 *
 * @param i index of the test vector
 * @param l level
 * @param threading thread information
 */
void test_vector_PRECISION_update( int i, level_struct *l, struct Thread *threading ) {

  if ( l->level > 1 ) test_vector_PRECISION_update( i, l->next_level, threading );

  if ( !l->idle && i < l->num_eig_vect ) {
#ifdef CUDA_OPT
    if ( l->depth == 0 ) {
      vector_PRECISION_real_scale(
          l->is_PRECISION.test_vector[i], l->p_PRECISION.xtmp,
          1.0 / global_norm_PRECISION( l->p_PRECISION.xtmp, 0, l->inner_vector_size, l, threading ),
          threading->start_index[l->depth], threading->end_index[l->depth], l );
    } else {
      vector_PRECISION_real_scale( l->is_PRECISION.test_vector[i], l->p_PRECISION.x,
                                   1.0 /
                                       global_norm_PRECISION( l->p_PRECISION.x, 0, l->inner_vector_size, l, threading ),
                                   threading->start_index[l->depth], threading->end_index[l->depth], l );
    }
#else
    vector_PRECISION_real_scale( l->is_PRECISION.test_vector[i], l->p_PRECISION.x,
                                 1.0 / global_norm_PRECISION( l->p_PRECISION.x, 0, l->inner_vector_size, l, threading ),
                                 threading->start_index[l->depth], threading->end_index[l->depth], l );
#endif
  }
}


/**
 * Setup iterations with inverse iteration: each test vector is updated with an F-cycle (V-cycle) solve D x =
 * v, then the hierarchy is rebuilt.
 *
 * @param setup_iter number of setup iterations
 * @param l level
 * @param threading thread information
 */
void inv_iter_inv_fcycle_PRECISION( int setup_iter, level_struct *l, struct Thread *threading ) {

#ifdef CUDA_OPT
  if ( l->depth == 0 ) {
    START_LOCKED_MASTER( threading )
    cuda_safe_call(
        cudaMallocHost( (void **)&( l->p_PRECISION.xtmp ), l->inner_vector_size * sizeof( complex_PRECISION ) ) );
    END_LOCKED_MASTER( threading )
    SYNC_MASTER_TO_ALL( threading )
  }
#endif

  vector_PRECISION v_buf = NULL;
  complex_PRECISION *buffer = NULL;

  PUBLIC_MALLOC( buffer, complex_PRECISION, 2 * l->num_eig_vect );

  START_LOCKED_MASTER( threading )
  if ( l->depth == 0 ) set_kcycle_tol_PRECISION( g.coarse_tol, l );
  END_LOCKED_MASTER( threading )
  SYNC_MASTER_TO_ALL( threading )

  PUBLIC_MALLOC( v_buf, complex_PRECISION, l->vector_size );

  if ( !l->idle ) {
    for ( int j = 0; j < setup_iter; j++ ) {
      int pc = 0, pi = 1, pn = l->num_eig_vect * l->post_smooth_iter;

      START_LOCKED_MASTER( threading )
      if ( g.print > 0 ) printf0( "depth: %d, bootstrap step number %d...\n", l->depth, j + 1 );
      if ( g.print > 0 ) {
        printf0( "\033[0;42m\033[1;37m|" );
        if ( g.my_rank == 0 ) fflush( 0 );
      }
      END_LOCKED_MASTER( threading )

      gram_schmidt_PRECISION( l->is_PRECISION.test_vector, buffer, 0, l->num_eig_vect, l, threading );

      for ( int i = 0; i < l->num_eig_vect; i++ ) {
#ifdef CUDA_OPT
        if ( l->depth == 0 ) {
          vcycle_PRECISION( l->p_PRECISION.xtmp, NULL, l->is_PRECISION.test_vector[i], _NO_RES, l, threading );
        } else {
          vcycle_PRECISION( l->p_PRECISION.x, NULL, l->is_PRECISION.test_vector[i], _NO_RES, l, threading );
        }
#else
        vcycle_PRECISION( l->p_PRECISION.x, NULL, l->is_PRECISION.test_vector[i], _NO_RES, l, threading );
#endif
        test_vector_PRECISION_update( i, l, threading );

        pc += l->post_smooth_iter;
        START_MASTER( threading )
        if ( pc >= (int)( ( 0.2 * pi ) * pn ) ) {
          if ( g.print > 0 ) {
            printf0( "%4d%% |", 20 * pi );
            if ( g.my_rank == 0 ) fflush( 0 );
          }
          pi++;
        }
        END_MASTER( threading )
      }

      START_MASTER( threading )
      if ( g.print > 0 ) printf0( "\033[0m\n" );
      END_MASTER( threading )

      re_setup_PRECISION( l, threading );

      if ( l->depth == 0 && l->next_level->level > 0 ) {
        inv_iter_inv_fcycle_PRECISION(
            MAX( 1, round( ( (double)( j + 1 ) * l->next_level->setup_iter ) / ( (double)setup_iter ) ) ),
            l->next_level, threading );
      }
    }
    if ( l->depth > 0 && l->next_level->level > 0 ) {
      inv_iter_inv_fcycle_PRECISION(
          MAX( 1, round( (double)( l->next_level->setup_iter * setup_iter ) / ( (double)l->setup_iter ) ) ),
          l->next_level, threading );
    }
  }

  PUBLIC_FREE( v_buf, complex_PRECISION, l->vector_size );
  PUBLIC_FREE( buffer, complex_PRECISION, 2 * l->num_eig_vect );

  if ( l->depth == 0 ) {
    START_LOCKED_MASTER( threading )
    set_kcycle_tol_PRECISION( g.kcycle_tol, l );
    END_LOCKED_MASTER( threading )
  }
}


/**
 * Prints, for every test vector, the singular value estimate and the precision of the singular vector (only
 * with -DTESTVECTOR_ANALYSIS).
 *
 * @param test_vectors test vectors
 * @param l level
 * @param threading thread information
 */
void testvector_analysis_PRECISION( vector_PRECISION *test_vectors, level_struct *l, struct Thread *threading ) {
#ifdef TESTVECTOR_ANALYSIS
  START_UNTHREADED_FUNCTION( threading )
  if ( l->depth == 0 ) {

    complex_PRECISION lambda;
    PRECISION mu;
    printf0( "--------------------------------------- depth: %d ----------------------------------------\n", l->depth );
    for ( int i = 0; i < l->num_eig_vect; i++ ) {
      printf0( "vector #%02d: ", i + 1 );
      apply_operator_PRECISION( l->vbuf_PRECISION[3], test_vectors[i], &( l->p_PRECISION ), l, no_threading );
      coarse_gamma5_PRECISION( l->vbuf_PRECISION[0], l->vbuf_PRECISION[3], 0, l->inner_vector_size, l );
      lambda = global_inner_product_PRECISION_cpu( &( test_vectors[i] ), l->vbuf_PRECISION[0], NULL, 1, 0,
                                                   l->inner_vector_size, &( l->p_PRECISION ), l, no_threading );
      lambda /= global_inner_product_PRECISION_cpu( &( test_vectors[i] ), test_vectors[i], NULL, 1, 0,
                                                    l->inner_vector_size, &( l->p_PRECISION ), l, no_threading );
      vector_PRECISION_saxpy( l->vbuf_PRECISION[1], l->vbuf_PRECISION[0], test_vectors[i], -lambda, 0,
                              l->inner_vector_size, l );
      mu = global_norm_PRECISION( l->vbuf_PRECISION[1], 0, l->inner_vector_size, l, no_threading ) /
          global_norm_PRECISION( test_vectors[i], 0, l->inner_vector_size, l, no_threading );
      printf0( "singular value: %+lf%+lfi, singular vector precision: %le\n", (double)creal( lambda ),
               (double)cimag( lambda ), (double)mu );
    }
    printf0( "--------------------------------------- depth: %d ----------------------------------------\n", l->depth );
  }
  END_UNTHREADED_FUNCTION( threading )
#endif
}
