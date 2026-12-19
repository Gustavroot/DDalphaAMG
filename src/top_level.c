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
 * Top-level driver of the solver: right-hand side, solve (with the solve-phase switches of the
 * half-precision options) and the solution check.
 */

#include "main.h"
#include "proxies/linsolve_proxy.h"

/**
 * Defines the right-hand side of the solve according to g.rhs: 0 ones, 1 first unit vector, 2 random, 3 zero
 * (4: as set by the caller).
 *
 * @param rhs right-hand side (output)
 * @param l level
 * @param threading thread information
 */
void rhs_define( vector_double rhs, level_struct *l, struct Thread *threading ) {

  // no hyperthreading here
  if ( threading->thread != 0 ) return;

  int start = threading->start_index[l->depth];
  int end = threading->end_index[l->depth];

  if ( g.rhs == 0 ) {
    vector_double_define( rhs, 1, start, end, l );
    START_MASTER( threading )
    if ( g.print > 0 ) printf0( "rhs = ones\n" );
    END_MASTER( threading )
  } else if ( g.rhs == 1 ) {
    vector_double_define( rhs, 0, start, end, l );
    if ( g.my_rank == 0 ) {
      START_LOCKED_MASTER( threading )
      rhs[0] = 1.0;
      END_LOCKED_MASTER( threading )
    }
    START_MASTER( threading )
    if ( g.print > 0 ) printf0( "rhs = first unit vector\n" );
    END_MASTER( threading )
  } else if ( g.rhs == 2 ) {
    // this would yield different results if we threaded it, so we don't
    START_LOCKED_MASTER( threading )
    vector_double_define_random( rhs, 0, l->inner_vector_size, l );
    END_LOCKED_MASTER( threading )
    START_MASTER( threading )
    if ( g.print > 0 ) printf0( "rhs = random\n" );
    END_MASTER( threading )
  } else if ( g.rhs == 3 ) {
    vector_double_define( rhs, 0, start, end, l );
  } else {
    ASSERT( g.rhs >= 0 && g.rhs <= 4 );
  }
}


/**
 * Solves D solution = source with the outer FGMRES (mixed precision if g.mixed_precision == 2) and prints
 * the relative residual of the solution; with -DWILSON_BENCHMARK it times repeated applications of the
 * Wilson-Dirac operator instead.
 *
 * @param solution solution vector
 * @param source source (right-hand side) vector
 * @param l level
 * @param threading thread information
 */
int wilson_driver( vector_double solution, vector_double source, level_struct *l, struct Thread *threading ) {

  int iter = 0, start = threading->start_index[l->depth], end = threading->end_index[l->depth];

  vector_double rhs = g.mixed_precision == 2 ? g.p_MP.double_section.b : g.p.b;
  vector_double sol = g.mixed_precision == 2 ? g.p_MP.double_section.x : g.p.x;

#ifdef WILSON_BENCHMARK
  START_MASTER( threading )
  prof_init( l );
  END_MASTER( threading )
  double t = -MPI_Wtime();
  double t_min = 1000;
  for ( int i = 0; i < 100; i++ ) {
    double tmp_t = -MPI_Wtime();
#endif

    vector_double_copy( rhs, source, start, end, l );
    if ( g.method == -1 ) {
      cgn_double( &( g.p ), l, threading );
    } else if ( g.mixed_precision == 2 ) {
      iter = fgmres_MP( &( g.p_MP ), l, threading );
    } else {
      iter = outer_fgmres_double( &( g.p ), l, threading );
    }
    vector_double_copy( solution, sol, start, end, l );
#ifdef WILSON_BENCHMARK
    tmp_t += MPI_Wtime();
    if ( tmp_t < t_min ) t_min = tmp_t;
  }
  t += MPI_Wtime();
  START_MASTER( threading )
  printf0( "average over 100 solves: %lf seconds\n", t / 100 );
  printf0( "minimum out of 100 solves: %lf seconds\n", t_min );
  prof_print( l );
  END_MASTER( threading )
#endif

  return iter;
}


#ifdef HALF_COARSE_TEST
void coarse_half_test_float( level_struct *l, struct Thread *threading ); // coarse_oddeven_generic.c
#endif

#if defined( CUDA_OPT ) && defined( CUDA_HALF_TEST )
void cuda_half_ops_float_test( level_struct *l ); // gpu/cuda_half_ops_generic.cu
void cuda_coarse_half_float_test( level_struct *l ); // gpu/cuda_coarse_oddeven_generic.cu
#endif

/**
 * One solve: optional variable-table scan, the solve-phase switches of the half-precision options
 * (g.cuda_half_solve, g.coarse_half_solve, with their unit tests when requested), the solver, and the reset
 * of the switches.
 *
 * @param solution solution vector
 * @param source source (right-hand side) vector
 * @param l level
 * @param threading thread information
 */
void solve( vector_double solution, vector_double source, level_struct *l, struct Thread *threading ) {

  vector_double rhs = g.mixed_precision == 2 ? g.p_MP.double_section.b : g.p.b;

  if ( g.vt.evaluation ) {
    // this would yield different results if we threaded it, so we don't
    START_LOCKED_MASTER( threading )
    vector_double_define_random( rhs, 0, l->inner_vector_size, l );
    scan_var( &( g.vt ), l );
    END_LOCKED_MASTER( threading )
  } else {
#ifdef CUDA_OPT
    // the fine-level operators may be applied in half precision during the solve only
    // (and there only in the depth-0 smoother, see cuda_solve_oddeven_PRECISION)
    SYNC_MASTER_TO_ALL( threading )
    START_MASTER( threading )
    g.cuda_half_solve = 1;
#ifdef CUDA_HALF_TEST
    cuda_half_ops_float_test( l );
    cuda_coarse_half_float_test( l );
#endif
    END_MASTER( threading )
    SYNC_MASTER_TO_ALL( threading )
#endif
#ifdef HALF_COARSE_OPERATORS
    // the coarse odd-even smoothers and the coarsest-level solver on the CPU may use half-precision couplings
    // during the solve only
#ifdef HALF_COARSE_TEST
    for ( level_struct *lc = l->next_level; lc != NULL; lc = lc->next_level ) coarse_half_test_float( lc, threading );
#endif
    SYNC_MASTER_TO_ALL( threading )
    START_MASTER( threading )
    g.coarse_half_solve = 1;
    END_MASTER( threading )
    SYNC_MASTER_TO_ALL( threading )
#endif
    wilson_driver( solution, source, l, threading );
#ifdef HALF_COARSE_OPERATORS
    SYNC_MASTER_TO_ALL( threading )
    START_MASTER( threading )
    g.coarse_half_solve = 0;
    END_MASTER( threading )
    SYNC_MASTER_TO_ALL( threading )
#endif
#ifdef CUDA_OPT
    SYNC_MASTER_TO_ALL( threading )
    START_MASTER( threading )
    g.cuda_half_solve = 0;
    END_MASTER( threading )
    SYNC_MASTER_TO_ALL( threading )
#endif
  }
}


/**
 * Allocates solution and source, defines the right-hand side, runs solve, optionally writes the solution,
 * and frees the vectors.
 *
 * @param l level
 * @param threading thread information
 */
void solve_driver( level_struct *l, struct Thread *threading ) {

  vector_double solution = NULL, source = NULL;

  START_MASTER( threading )
  MALLOC( solution, complex_double, l->inner_vector_size );
  MALLOC( source, complex_double, l->inner_vector_size );
  // use threading->workspace to distribute pointer to newly allocated memory to all threads
  ( (vector_double *)threading->workspace )[0] = solution;
  ( (vector_double *)threading->workspace )[1] = source;
  END_MASTER( threading )
  SYNC_MASTER_TO_ALL( threading )
  solution = ( (vector_double *)threading->workspace )[0];
  source = ( (vector_double *)threading->workspace )[1];

  rhs_define( source, l, threading );

  //coarsest_level_resets( l, threading );

  solve( solution, source, l, threading );

  START_MASTER( threading )
  printf0( "avg coarsest iters = %f\n", g.avg_crst );
  END_MASTER( threading )

  START_LOCKED_MASTER( threading )
  FREE( solution, complex_double, l->inner_vector_size );
  FREE( source, complex_double, l->inner_vector_size );
  END_LOCKED_MASTER( threading )
}
