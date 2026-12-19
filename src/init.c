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
 * Initialization of the method: reading of the input file, parameter validation, global and level
 * structures, setup and update of the hierarchy, and finalization.
 */

#include "main.h"

// seed of the per-thread random generators of vector_*_define_random (set after srand)
unsigned long long dd_rng_seed = 0;
#include "proxies/dirac_proxy_double.h"
#include "proxies/dirac_proxy_float.h"
#include "proxies/interpolation_proxy_double.h"
#include "proxies/interpolation_proxy_float.h"
#include "proxies/linsolve_proxy.h"
#include "proxies/linsolve_proxy_double.h"
#include "proxies/linsolve_proxy_float.h"
#include "proxies/operator_proxy_double.h"
#include "proxies/operator_proxy_float.h"


/**
 * Sets up the next levels recursively: level structures, interpolation from the vectors V (or from scratch),
 * coarse operators, smoothers and coarse-grid solvers.
 *
 * @param V initial vectors for the interpolation (NULL: random test vectors)
 * @param l level
 * @param threading thread information
 */
void next_level_setup( vector_double *V, level_struct *l, struct Thread *threading ) {

  if ( l->level > 0 ) {
    int mu;

    START_LOCKED_MASTER( threading )

    // allocate storage for next level parameters and initialize them
    MALLOC( l->next_level, level_struct, 1 );
    l_init( l->next_level );

    // define next level parameters
    l->next_level->level = l->level - 1;
    l->next_level->depth = l->depth + 1;
    l->next_level->real_shift = l->real_shift;
    l->next_level->dirac_shift = l->dirac_shift;
    l->next_level->tol = l->tol;
    l->next_level->post_smooth_iter = g.post_smooth_iter[l->depth + 1];
    l->next_level->relax_fac = g.relax_fac[l->depth + 1];
    l->next_level->block_iter = g.block_iter[l->depth + 1];
    l->next_level->setup_iter = g.setup_iter[l->depth + 1];
    l->next_level->num_eig_vect = l->level == 1 ? l->num_eig_vect : g.num_eig_vect[l->depth + 1];
    l->next_level->num_lattice_site_var = 2 * l->num_eig_vect;
    l->next_level->n_cy = g.ncycle[l->depth + 1];
    l->next_level->global_lattice = g.global_lattice[l->depth + 1];
    l->next_level->local_lattice = g.local_lattice[l->depth + 1];
    l->next_level->block_lattice = g.block_lattice[l->depth + 1];
    l->next_level->num_processes = 1;

    for ( mu = 0; mu < 4; mu++ ) {
      if ( l->depth + 2 < g.num_levels )
        l->next_level->coarsening[mu] = g.global_lattice[l->depth + 1][mu] / g.global_lattice[l->depth + 2][mu];
      else
        l->next_level->coarsening[mu] = g.local_lattice[l->depth + 1][mu];

      l->next_level->num_processes_dir[mu] = l->next_level->global_lattice[mu] / l->next_level->local_lattice[mu];
      l->next_level->comm_offset[mu] =
          ( l->num_processes_dir[mu] / l->next_level->num_processes_dir[mu] ) * l->comm_offset[mu];
      l->next_level->global_splitting[mu] = l->next_level->global_lattice[mu] / l->next_level->local_lattice[mu];
      l->next_level->periodic_bc[mu] = l->periodic_bc[mu];
      l->next_level->num_processes *= l->next_level->num_processes_dir[mu];
    }

    data_layout_init( l->next_level );
    neighbor_define( l->next_level );

    // update threading struct with size info of level
    update_threading( no_threading, l );

    END_LOCKED_MASTER( threading )
    SYNC_MASTER_TO_ALL( threading )

    // update threading struct with size info of level
    update_threading( threading, l );

    if ( g.mixed_precision ) {
      START_LOCKED_MASTER( threading )
      if ( l->depth == 0 ) fine_level_float_alloc( l );
      level_float_init( l->next_level );
      next_level_float_setup( l );
      END_LOCKED_MASTER( threading )
      if ( l->depth == 0 ) {
        START_LOCKED_MASTER( threading )
        interpolation_float_alloc( l );
        END_LOCKED_MASTER( threading )
        interpolation_float_define( V, l, threading );
        coarse_grid_correction_float_setup( l, threading );
      }
    } else {
      START_LOCKED_MASTER( threading )
      if ( l->depth == 0 ) fine_level_double_alloc( l );
      level_double_init( l->next_level );
      next_level_double_setup( l );
      END_LOCKED_MASTER( threading )
      if ( l->depth == 0 ) {
        START_LOCKED_MASTER( threading )
        interpolation_double_alloc( l );
        END_LOCKED_MASTER( threading )
        interpolation_double_define( V, l, threading );
        coarse_grid_correction_double_setup( l, threading );
      }
    }
  }

  START_MASTER( threading )
  if ( l->depth == 0 ) printf0( "\ninitial coarse grid correction is defined\n" );
  END_MASTER( threading )
}


/**
 * Frees the next levels recursively (mixed precision: the float structures).
 *
 * @param l level
 */
void next_level_free( level_struct *l ) {

  if ( l->level > 0 ) {
    if ( g.mixed_precision ) {
      if ( l->depth == 0 ) fine_level_float_free( l );
      next_level_float_free( l );
    } else {
      if ( l->depth == 0 ) fine_level_double_free( l );
      next_level_double_free( l );
    }
    FREE( l->next_level, level_struct, 1 );
  }
}


/**
 * Sets up the method: smoother and solver structures of the finest level and, for g.method > 0 with
 * g.interpolation, the hierarchy of the next levels (initial setup from the vectors V, NULL for random test
 * vectors), then the setup iterations.
 *
 * @param V initial vectors for the interpolation (NULL: random test vectors)
 * @param l level
 * @param threading thread information
 */
void method_setup( vector_double *V, level_struct *l, struct Thread *threading ) {

  double t0 = 0, t1 = 0;

  START_LOCKED_MASTER( threading )
  if ( g.vt.evaluation ) {
    l->dirac_shift = l->real_shift;
    l->level = g.num_levels - 1;
  }

  prof_float_init( l );
  prof_double_init( l );
  if ( l->depth == 0 ) prof_init( l );

  if ( g.method > 0 ) {
    if ( g.mixed_precision == 2 ) {
      fgmres_MP_struct_alloc( g.restart, g.max_restart, l->inner_vector_size, g.tol, _RIGHT, vcycle_float, &( g.p_MP ),
                              l );
      g.p.op = &( g.op_double );
#if defined( DEBUG ) || defined( TEST_VECTOR_ANALYSIS )
      MALLOC( g.p.b, complex_double, l->inner_vector_size );
      MALLOC( g.p.x, complex_double, l->inner_vector_size );
#endif
    } else {
      fgmres_double_struct_alloc( g.restart, g.max_restart, l->inner_vector_size, g.tol, _GLOBAL_FGMRES, _RIGHT,
                                  preconditioner, g.method == 6 ? g5D_plus_clover_double : d_plus_clover_double,
                                  &( g.p ), l );
    }
  } else if ( g.method == 0 ) {
    if ( g.mixed_precision == 2 ) {
      fgmres_MP_struct_alloc( g.restart, g.max_restart, l->inner_vector_size, g.tol, _NOTHING, NULL, &( g.p_MP ), l );
      g.p.op = &( g.op_double );
#if defined( DEBUG ) || defined( TEST_VECTOR_ANALYSIS )
      MALLOC( g.p.b, complex_double, l->inner_vector_size );
      MALLOC( g.p.x, complex_double, l->inner_vector_size );
#endif
    } else {
      fgmres_double_struct_alloc( g.restart, g.max_restart, l->inner_vector_size, g.tol, _GLOBAL_FGMRES, _NOTHING, NULL,
                                  d_plus_clover_double, &( g.p ), l );
    }
  } else if ( g.method == -1 ) {
    fgmres_double_struct_alloc( 4, g.restart * g.max_restart, l->inner_vector_size, g.tol, _GLOBAL_FGMRES, _NOTHING,
                                NULL, d_plus_clover_double, &( g.p ), l );
    fine_level_double_alloc( l );
  }
  END_LOCKED_MASTER( threading )
  SYNC_MASTER_TO_ALL( threading )

  if ( g.method >= 0 ) {
    START_LOCKED_MASTER( threading )
    t0 = MPI_Wtime();
    if ( g.mixed_precision ) {
      smoother_float_def( l );
#ifdef CUDA_OPT
      if ( l->depth == 0 ) smoother_float_def_CUDA( l );
#endif
      if ( g.method >= 4 && g.odd_even ) {
#ifdef CUDA_OPT
        cuda_oddeven_setup_float_init( &( g.op_double ), l );
        cuda_oddeven_setup_float_alloc( &( g.op_double ), l );
#endif
        oddeven_setup_float( &( g.op_double ), l );
#ifdef CUDA_OPT
        cuda_oddeven_setup_float_setup( &( g.op_double ), l );
#endif
      }
    } else {
      smoother_double_def( l );
#ifdef CUDA_OPT
      if ( l->depth == 0 ) smoother_double_def_CUDA( l );
#endif
      if ( g.method >= 4 && g.odd_even ) oddeven_setup_double( &( g.op_double ), l );
    }
    END_LOCKED_MASTER( threading )
    SYNC_MASTER_TO_ALL( threading )
    if ( g.method > 0 )
      if ( g.interpolation && g.num_levels > 1 ) next_level_setup( V, l, threading );
    START_LOCKED_MASTER( threading )
    t1 = MPI_Wtime();
    g.total_time = t1 - t0;
    printf0( "elapsed time: %lf seconds\n", t1 - t0 );
    END_LOCKED_MASTER( threading )
  }
  START_LOCKED_MASTER( threading )
#ifdef PARAMOUTPUT
  if ( g.method >= -1 && g.print > 0 && !( g.vt.evaluation && g.vt.re_setup ) ) {
    if ( threading->n_core > 1 ) { printf0( "\nrunning with %d openmp threads per core", threading->n_core ); }
    printf0( "\n+----------------------------------------------------------+\n" );
    if ( g.method > 0 ) {
      printf0( "| %d-level method                                           |\n", l->level + 1 );
      if ( l->level > 0 )
        printf0( "| postsmoothing %s-cycle                                    |\n",
                 g.kcycle ? "K" : ( l->n_cy > 1 ? "W" : "V" ) );
    }
    switch ( g.method ) {
      case -1:
        printf0( "| pure CGN                                                 |\n" );
        break;
      case 0:
        printf0( "| pure GMRES                                               |\n" );
        break;
      case 1:
        printf0( "| FGMRES + additive Schwarz                                |\n" );
        break;
      case 2:
        printf0( "| FGMRES + red-black multiplicative Schwarz                |\n" );
        break;
      case 3:
        printf0( "| FGMRES + sixteen color multiplicative Schwarz            |\n" );
        break;
      default:
        printf0( "| FGMRES + GMRES                                           |\n" );
        break;
    }
    if ( g.method >= 0 ) printf0( "|          restart length: %-3d                             |\n", g.restart );
    printf0( "|                      m0: %+9.6lf                       |\n", creal( l->dirac_shift ) );
    printf0( "|                     csw: %+9.6lf                       |\n", g.csw );
    if ( g.method > 0 ) {
      printf0( "+----------------------------------------------------------+\n" );
      printf0( "|%17s cycles: %-6d                          |\n", "preconditioner", l->n_cy );
      printf0( "|            inner solver: %-26s      |\n", g.method == 4 ? "GMRES" : "minimal residual iteration" );
      printf0( "|               precision: %6s                          |\n", g.mixed_precision ? "single" : "double" );
    }
    for ( int i = 0; i < g.num_levels; i++ ) {
      int *gl = g.global_lattice[i], *ll = g.local_lattice[i], *bl = g.block_lattice[i];
      printf0( "+---------------------- depth %2d --------------------------+\n", i );
      printf0( "|          global lattice: %-3d %-3d %-3d %-3d                 |\n", gl[0], gl[1], gl[2], gl[3] );
      printf0( "|           local lattice: %-3d %-3d %-3d %-3d                 |\n", ll[0], ll[1], ll[2], ll[3] );
      if ( g.method > 0 ) {
        printf0( "|           block lattice: %-3d %-3d %-3d %-3d                 |\n", bl[0], bl[1], bl[2], bl[3] );
        if ( i + 1 < g.num_levels ) {
          printf0( "|        post smooth iter: %-3d                             |\n", g.post_smooth_iter[i] );
          printf0( "|     smoother inner iter: %-3d                             |\n", g.block_iter[i] );
          printf0( "|              setup iter: %-3d                             |\n", g.setup_iter[i] );
          printf0( "|            test vectors: %-3d                             |\n", g.num_eig_vect[i] );
        } else {
          printf0( "|      coarge grid solver: %-30s  |\n", g.odd_even ? "odd even GMRES" : "GMRES" );
          printf0( "|              iterations: %-6d                          |\n", g.coarse_iter );
          printf0( "|                  cycles: %-6d                          |\n", g.coarse_restart );
          printf0( "|               tolerance: %-5.0le                           |\n", g.coarse_tol );
        }
      }
    }
    if ( g.method > 0 && g.kcycle > 0 ) {
      printf0( "+----------------------------------------------------------+\n" );
      printf0( "|          K-cycle length: %-6d                          |\n", g.kcycle_restart );
      printf0( "|        K-cycle restarts: %-6d                          |\n", g.kcycle_max_restart );
      printf0( "|       K-cycle tolerance: %-5.0le                           |\n", g.kcycle_tol );
    }
    printf0( "+----------------------------------------------------------+\n" );
    printf0( "\n" );
  }
#endif
  END_LOCKED_MASTER( threading )


#ifdef DEBUG
  test_routine( l, threading );
#endif
  START_LOCKED_MASTER( threading )
  g.mg_setup_status.gauge_updates_since_last_setup = 0;
  g.mg_setup_status.gauge_updates_since_last_setup_update = 0;
  if ( l->depth == 0 ) prof_print( l );
  END_LOCKED_MASTER( threading )
}


/**
 * Frees the structures of the method (smoother, odd-even structures, next levels, outer solver).
 *
 * @param l level
 */
void method_free( level_struct *l ) {

  if ( g.method >= 0 ) {
    if ( g.mixed_precision ) {
      if ( g.method >= 4 && g.odd_even ) {
        oddeven_free_float( l );
#ifdef CUDA_OPT
        cuda_oddeven_setup_float_free( l );
#endif
      }
#ifdef CUDA_OPT
      if ( l->depth == 0 ) smoother_float_free_CUDA( l );
#endif
      smoother_float_free( l );
    } else {
      if ( g.method >= 4 && g.odd_even ) oddeven_free_double( l );
#ifdef CUDA_OPT
      if ( l->depth == 0 ) smoother_double_free_CUDA( l );
#endif
      smoother_double_free( l );
    }
    if ( g.method > 0 )
      if ( g.interpolation ) next_level_free( l );
  } else if ( g.method == -1 ) {
    fine_level_double_free( l );
  }

  if ( g.mixed_precision == 2 && g.method >= 0 ) {
    fgmres_MP_struct_free( &( g.p_MP ) );
#if defined( DEBUG ) || defined( TEST_VECTOR_ANALYSIS )
    FREE( g.p.b, complex_double, l->inner_vector_size );
    FREE( g.p.x, complex_double, l->inner_vector_size );
#endif
  } else {
    fgmres_double_struct_free( &( g.p ), l );
  }
}


/**
 * Frees and sets up the method again (from random test vectors).
 *
 * @param l level
 * @param threading thread information
 */
void method_re_setup( level_struct *l, struct Thread *threading ) {
  START_LOCKED_MASTER( threading )
  method_free( l );
  END_LOCKED_MASTER( threading )
  SYNC_MASTER_TO_ALL( threading )
  method_setup( NULL, l, threading );
}


#ifdef HALF_TEST_VECTORS
/**
 * test vectors of every level with an interpolation to half precision (to_half = 1) or back (0)
 *
 * @param to_half 1: to half precision, 0: back
 * @param l level
 * @param threading thread information
 */
static void test_vectors_convert( int to_half, level_struct *l, struct Thread *threading ) {
  if ( !( g.method > 0 && g.interpolation && g.num_levels > 1 ) ) return;
  for ( level_struct *lv = l; lv != NULL && lv->level > 0; lv = lv->next_level ) {
    if ( g.mixed_precision ) {
      if ( to_half )
        test_vectors_float_to_half( lv, threading );
      else
        test_vectors_float_to_float( lv, threading );
    } else {
      if ( to_half )
        test_vectors_double_to_half( lv, threading );
      else
        test_vectors_double_to_float( lv, threading );
    }
  }
}
#endif

/**
 * Additional setup iterations (setup_iter) on top of the existing hierarchy, then the hierarchy is rebuilt.
 *
 * @param setup_iter number of setup iterations
 * @param l level
 * @param threading thread information
 */
void method_update( int setup_iter, level_struct *l, struct Thread *threading ) {

#ifdef HALF_TEST_VECTORS
  test_vectors_convert( 0, l, threading );
#endif
  if ( g.method > 0 && g.interpolation && g.num_levels > 1 && setup_iter > 0 ) {

    double t0 = 0, t1 = 0, shift = creal( l->dirac_shift );

    START_LOCKED_MASTER( threading )
    g.in_setup = 1;
    if ( l->depth == 0 ) prof_init( l );
    END_LOCKED_MASTER( threading )

    START_MASTER( threading )
    t0 = MPI_Wtime();
    END_MASTER( threading )

    if ( g.setup_m0 != shift ) shift_update( (complex_double)g.setup_m0, l, threading );

    if ( g.mixed_precision )
      iterative_float_setup( setup_iter, l, threading );
    else
      iterative_double_setup( setup_iter, l, threading );

    if ( g.setup_m0 != shift ) shift_update( (complex_double)shift, l, threading );

    START_MASTER( threading )
    t1 = MPI_Wtime();
    g.total_time = t1 - t0;
    printf0( "\nperformed %d iterative setup steps\n", setup_iter );
    printf0( "elapsed time: %lf seconds (%lf seconds on coarse grid)\n\n", t1 - t0, g.coarse_time );
    END_MASTER( threading )

#ifdef DEBUG
    test_routine( l, threading );
#endif

    START_LOCKED_MASTER( threading )
    g.in_setup = 0;
    g.mg_setup_status.gauge_updates_since_last_setup_update = 0;
    if ( l->depth == 0 ) prof_print( l );
    END_LOCKED_MASTER( threading )
  }
#ifdef HALF_TEST_VECTORS
  // the solver does not need the test vectors: half precision until the next setup
  test_vectors_convert( 1, l, threading );
  START_MASTER( threading )
  if ( g.print > 0 )
    printf0( "test vectors stored in half precision until the next setup (memory in use: %.2lf GB per process)\n",
             g.cur_storage / 1024.0 );
  END_MASTER( threading )
#endif
}


/**
 * Sets up the global and level struct for the method and assigns values according to the input file (argv[1]
 * if given, otherwise sample.ini). CAUTION: changes in this function have no influence on the interface
 * library, cf. dd_alpha_amg_init.
 *
 * @param argc number of command-line arguments
 * @param argv command-line arguments
 * @param l level
 */
void method_init( int *argc, char ***argv, level_struct *l ) {

  /********************************************************************************* 
* Sets up the global and level struct for the method and assignes values 
* according to the inputfile. 
* - int *argc: Argument count of main function. Determines if inputfile is 
*   provided.
* - char ***argv: In case inputfile is provided, contains name of this file.
* 
* CAUTION: changes in this function have no influence on the interface         
* library, cf. dd_alpha_amg_init.                                                    
*********************************************************************************/

  char inputfile[STRINGLENGTH];

  if ( *argc > 1 ) {
    strcpy( inputfile, ( *argv )[1] );
  } else {
    strcpy( inputfile, "sample.ini" );
  }

#ifdef WRITE_LOGFILE
  g.logfile = fopen( "output.log", "w" );
  fprintf( g.logfile, "---------- log file -----------\n\n" );
  fflush( g.logfile );
#endif

  predefine_rank();
  l_init( l );
  g_init( l );
  lg_in( inputfile, l );
  cart_define( l );
  data_layout_init( l );
  operator_double_alloc( &( g.op_double ), _ORDINARY, l );
  operator_double_define( &( g.op_double ), l );
  MALLOC( g.odd_even_table, int, l->num_inner_lattice_sites );
  define_odd_even_table( l );

#ifdef CUDA_OPT

  // globally-setting some GPU device properties
  get_device_properties();

  // For now, block lattice dimensions other than multiples of 4 are disabled. The reason for
  // this is the use of the value 96 within the CUDA code. This 96 represents the amount of
  // "basic" GPU work, in the sense of: due to gamma 5 symmetry, we can compute 6 out of 12
  // lattice site components "independently", and then, to accomodate with the 32 threads per
  // warp, if we choose 16 lattice sites per CUDA block, that means 96 threads are associated
  // to 16 lattice sites. This is convenient, because 96 is divisible by both 6 and 32. Incidently,
  // the number 12 appears in the GPU code, due to 96/6 = 12.

  // To fix all of this (i.e. to generalize the code to be able to use not only >4^4 and multiples
  // of 4):

  //	1. change the number 12 by its corresponding variable-representation
  //	2. change the number 96 to be somehow retrieved (directly or indirectly) from the .ini file
  //	3. in particular, change the code to be able to use multiples of 3. From there, we might
  //	   still restrict >=4 and >=3. Then, the user might for example be able to use 3^4 or 6^4,
  //	   and in both cases the "base" size of the CUDA blocks would be (4^4)*6 = (81)*6, instead of
  //	   (96)*6
  //	4. add some if statements, because the user is still not allowed to put whatever comes to mind,
  //	   both for DD block as for CUDA block sizes

  {
    bool examine_block = 1;
    int i;

    // examine_csw = (g.csw == 0.0);
    examine_block = 1;
    for ( i = 0; i < 4; i++ ) {
      if ( ( l->block_lattice[i] < 4 ) || ( l->block_lattice[i] % 4 != 0 ) ) examine_block &= 0;
    }

    if ( examine_block != 1 ) {
      error0( "only supporting 'block lattice _ mu' a multiple of 4 at the finest level for now.\n" );
    }

    if ( g.method != 2 && g.method != 0 && g.method != 4 ) {
      // method 0 (GMRES only) mostly falls back to CPU calculations for now.
      error0( "only supporting method=2 and method=0 for now when -DCUDA_OPT enabled. "
              "Check your .ini file.\n" );
    }
    if ( g.odd_even != 1 ) {
      error0( "only supporting odd_even=1 for now when -DCUDA_OPT enabled. Check your .ini file.\n" );
    }

    // restrict/recommend the use of ntv%32==0 test vectors at any level
    for ( i = 0; i < ( g.num_levels - 1 ); i++ ) {
      if ( g.num_eig_vect[i] > g.warp_size ) {
        warning0(
            "number of test vectors (ntv) at level %d is %d (>%d). We recommend to use as close to ntv mod %d == 0 as possible.\n",
            i, g.num_eig_vect[i], g.warp_size, g.warp_size );
      }
    }

    // checking some tuning parameters for CUDA runs

    i = 0;
    // TYPE1
    if ( g.CUDA_threads_per_lattice_site_type1[i] == 6 ) {
      // in this case, the threads per CUDA block must be a multiple of 96
      if ( g.CUDA_threads_per_CUDA_block_type1[i] % 96 != 0 ) {
        error0(
            "'d0 CUDA threads per CUDA block type1' must be a multiple of 96 when using 6 threads per lattice site at level 0\n" );
      }
    } else if ( g.CUDA_threads_per_lattice_site_type1[i] == 2 ) {
      // in this case, the threads per CUDA block must be a multiple of 32
      if ( g.CUDA_threads_per_CUDA_block_type1[i] % 32 != 0 ) {
        error0(
            "'d0 CUDA threads per CUDA block type1' must be a multiple of 32 when using 2 threads per lattice site at level 0\n" );
      }
    } else {
      error0( "'d0 CUDA threads per lattice site type1' must be either 2 or 6 at level 0\n" );
    }
    // TYPE2
    if ( g.CUDA_threads_per_lattice_site_type2[i] != 1 )
      error0( "'d0 CUDA threads per lattice site type2' can only be 1 at level 0 for now.\n" );
    if ( g.CUDA_threads_per_CUDA_block_type2[i] % 32 != 0 )
      error0( "'d0 CUDA threads per CUDA block type2' must be a multiple of 32 at level 0\n" );

    //for( i=1; i<g.num_levels; i++ ){
    // TODO : add restrictions here similar to i=0 (see immediately above of here)
    //}
  }
#endif
}


/**
 * Frees the global structures of the method (operators, tables, parameter arrays) and closes the log file.
 *
 * @param l level
 */
void method_finalize( level_struct *l ) {

  int ls = MAX( g.num_desired_levels, 2 );

  operator_double_free( &( g.op_double ), _ORDINARY, l );
  FREE( g.odd_even_table, int, l->num_inner_lattice_sites );
  FREE( g.global_lattice[0], int, 4 * ls );
  FREE( g.local_lattice[0], int, 4 * ls );
  FREE( g.block_lattice[0], int, 4 * ls );
  FREE( g.global_lattice, int *, ls );
  FREE( g.local_lattice, int *, ls );
  FREE( g.block_lattice, int *, ls );
  FREE( g.post_smooth_iter, int, ls );
  FREE( g.ncycle, int, ls );
  FREE( g.relax_fac, double, ls );
  FREE( g.block_iter, int, ls );
  FREE( g.setup_iter, int, ls );
  FREE( g.num_eig_vect, int, ls );
#ifdef CUDA_OPT
  FREE( g.CUDA_threads_per_CUDA_block_type1, int, ls );
  FREE( g.CUDA_threads_per_lattice_site_type1, int, ls );
  FREE( g.CUDA_threads_per_CUDA_block_type2, int, ls );
  FREE( g.CUDA_threads_per_lattice_site_type2, int, ls );
#endif

  cart_free( l );
  var_table_free( &( g.vt ) );

  if ( g.cur_storage ) warning0( "amount of not freed memory/MPIproc: %lf MB\n", g.cur_storage );
#ifdef CUDA_OPT
  if ( g.cur_gpu_storage ) warning0( "amount of not freed memory/GPU: %lf MB\n", g.cur_gpu_storage );
#endif

#ifdef WRITE_LOGFILE
  fprintf( g.logfile, "---------- end of log file -----------\n\n" );
  fflush( g.logfile );
  fclose( g.logfile );
#endif
}


/**
 * Reads input parameters from the provided input file (for examples, see lg_in(...) further below).
 *
 * @param save_at points to the variable where the parameters are stored
 * @param search_pattern name of the parameter to be read
 * @param read_format data type of the parameter (scanf format)
 * @param number how many numbers need to be read
 * @param read_from the input file
 * @param set_default _NO_DEFAULT_SET: no default value, the parameter MUST be set in the input file;
 *                    _DEFAULT_SET: a default value is assigned
 * @return 1 if the parameter was found, 0 otherwise
 */
int read_parameter( void **save_at, char *search_pattern, char *read_format, int number, FILE *read_from,
                    int set_default ) {

  /********************************************************************************* 
* Reads input parameters from provided inputfile.                                                                                                         
* - void **save_at: Points to variable, where parameters are stored.               
* - char *search_pattern: Gives the name of parameter to be read.                      
* - char *read_format: Specifies datatype of parameter.                                
* - int number: Specifies how many numbers need to be read.  
* - FILE *read_from: The inputfile.                         
* - int set_default: Either _NO_DEFAULT_SET for no default value, or DEFAULT_SET,  
*   if a default value is assigned to this parameter.                            
*   If set_default = _NO_DEFAULT_SET, then this parameter MUST be set in the     
*   inputfile.
*                                                                   
* For examples, see lg_in(...) further below.                                  
*********************************************************************************/

  int i = 0, j, k, n = strlen( search_pattern ), match = 0;
  char read_pattern[100000], *read_pattern_pt, buffer[50];
  var_table_entry e;

  fseek( read_from, 0L, SEEK_SET );

  while ( !match && fgets( read_pattern, 100000, read_from ) ) {

    k = strlen( read_pattern );
    j = 0;
    for ( i = 0; i < k && !match; i++ ) {
      if ( search_pattern[j] == read_pattern[i] )
        j++;
      else
        j = 0;
      if ( j == n ) { match = 1; }
    }
  }

  read_pattern_pt = read_pattern + i;
  while ( *read_pattern_pt == ' ' ) read_pattern_pt++;

  if ( match ) {
    if ( strcmp( read_format, "%s" ) != 0 ) {
      e.pt = *save_at;
      for ( i = 0; i < n - 1; i++ ) { e.name[i] = search_pattern[i]; }
      e.name[n - 1] = '\0';
      if ( strcmp( read_format, "%d" ) == 0 ) {
        // int
        for ( j = 0; j < number; j++ ) {
          sscanf( read_pattern_pt, read_format, &( ( (int *)*save_at )[j] ) );
          sscanf( read_pattern_pt, "%s", buffer );
          read_pattern_pt += strlen( buffer );
          while ( *read_pattern_pt == ' ' ) read_pattern_pt++;
        }
        sprintf( e.datatype, "int" );
      } else {
        // double
        for ( j = 0; j < number; j++ ) {
          sscanf( read_pattern_pt, read_format, &( ( (double *)*save_at )[j] ) );
          sscanf( read_pattern_pt, "%s", buffer );
          read_pattern_pt += strlen( buffer );
          while ( *read_pattern_pt == ' ' ) read_pattern_pt++;
        }
        sprintf( e.datatype, "double" );
      }
      if ( number == 1 ) { var_table_insert( &( g.vt ), e ); }
    } else {
      // string
      sprintf( ( (char *)*save_at ), "%s", read_pattern_pt );
      ( (char *)*save_at )[strlen( read_pattern_pt ) - 1] = '\0';
    }
  } else {
    if ( !set_default ) error0( "unable to find string \"%s\" --- fatal error\n", search_pattern );
  }
  return match;
}


/**
 * Initializes all the pointers of the level structure with NULL.
 *
 * @param l level
 */
void l_init( level_struct *l ) {

  level_double_init( l );
  level_float_init( l );

  l->x = NULL;
  l->next_level = NULL;
  l->reqs = NULL;

#if defined( GCRODR ) || defined( POLYPREC )
  l->dup_H = 0;
#endif
}


/**
 * Initializes the pointers of the global structure with NULL (variable table, operators, solver structures).
 *
 * @param l level
 */
void g_init( level_struct *l ) {

  var_table_init( &( g.vt ) );
  operator_double_init( &( g.op_double ) );
  operator_float_init( &( g.op_float ) );
  fgmres_double_struct_init( &( g.p ) );
  fgmres_MP_struct_init( &( g.p_MP ) );
  g.global_lattice = NULL;
  g.local_lattice = NULL;
  g.block_lattice = NULL;
  g.post_smooth_iter = NULL;
  g.block_iter = NULL;
  g.setup_iter = NULL;
  g.relax_fac = NULL;
  g.gamma = NULL;
  g.odd_even_table = NULL;
  g.two_cnfgs = 0;
  g.cur_storage = 0;
  g.max_storage = 0;
#ifdef CUDA_OPT
  g.cur_gpu_storage = 0;
  g.max_gpu_storage = 0;
  g.oddeven_copy_nt_2_gpu = 0;
#endif
  g.in_setup = 0;
}


/**
 * Copies the level-dependent parameters of the global structure (iteration counts, sizes, tolerances) into
 * the level structure, for this level and recursively the coarser ones.
 *
 * @param l level
 */
void parameter_update( level_struct *l ) {

  l->level = g.num_levels - 1 - l->depth;
  l->post_smooth_iter = g.post_smooth_iter[l->depth];
  l->block_iter = g.block_iter[l->depth];
  l->setup_iter = g.setup_iter[l->depth];
  l->num_eig_vect = g.num_eig_vect[l->depth];

  if ( l->level > 0 ) parameter_update( l->next_level );
}


/**
 * Default values of the general parameters (configuration, right-hand side, propagator coordinates).
 */
void set_default_global_info() {

  g.in[0] = '\0';
  g.rhs = 1;
  g.propagator_coords[0] = 0;
  g.propagator_coords[1] = 0;
  g.propagator_coords[2] = 0;
  g.propagator_coords[3] = 0;
  g.anti_pbc = 1;
}

/**
 * Reads the general parameters from the input file: configuration, format, number of levels, right-hand
 * side, solver tolerance, etc.
 *
 * @param in input file
 */
void read_global_info( FILE *in ) {

  void *save_pt;
  int match;

  // Note: There is actually no default set for the three following values
  // Though, when using the code as a library, no configuration paths are required.
  save_pt = &( g.in );
  match = read_parameter( &save_pt, "configuration:", "%s", 1, in, _DEFAULT_SET );
  if ( !match ) {
    save_pt = &( g.in );
    match = read_parameter( &save_pt, "hopp cnfg:", "%s", 1, in, _DEFAULT_SET );
    save_pt = &( g.in_clov );
    match = match && read_parameter( &save_pt, "clov cnfg:", "%s", 1, in, _DEFAULT_SET );
    g.two_cnfgs = 1;
    if ( !match ) { printf00( "Caution: No configuration read from disk!\n" ); }
  }
  save_pt = &( g.in_format );
  g.in_format = _STANDARD;
  read_parameter( &save_pt, "format:", "%d", 1, in, _DEFAULT_SET );

  save_pt = &( g.rhs );
  read_parameter( &save_pt, "right hand side:", "%d", 1, in, _DEFAULT_SET );
  save_pt = g.propagator_coords;
  read_parameter( &save_pt, "propagator coordinates:", "%d", 4, in, _DEFAULT_SET );

  if ( g.rhs == 4 ) {
    save_pt = &( g.source_list );
    read_parameter( &save_pt, "source list:", "%s", 1, in, _NO_DEFAULT_SET );
  }

  save_pt = &( g.num_levels );
  g.num_levels = 2;
  read_parameter( &save_pt, "number of levels:", "%d", 1, in, _DEFAULT_SET );
  g.num_desired_levels = g.num_levels;
  save_pt = &( g.anti_pbc );
  g.anti_pbc = 0;
  read_parameter( &save_pt, "antiperiodic boundary conditions:", "%d", 1, in, _DEFAULT_SET );

  save_pt = &( g.num_openmp_processes );
  g.num_openmp_processes = 1;
  read_parameter( &save_pt, "number of openmp threads:", "%d", 1, in, _DEFAULT_SET );
}

/**
 * General parameters from the interface parameters.
 *
 * @param amg_params DDalphaAMG parameters of the interface
 */
void set_global_info( struct dd_alpha_amg_parameters *amg_params ) {
  g.num_levels = amg_params->number_of_levels;
  g.anti_pbc = 0;
}


/**
 * Index of the smallest entry of a four-component array.
 *
 * @param data four-component array
 * @return the direction mu with the smallest data[mu]
 */
int shortest_dir( int *data ) {
  int min = 0, mu;
  for ( mu = 1; mu < 4; mu++ )
    if ( data[mu] < data[min] ) min = mu;
  return min;
}


/**
 * Greatest common divisor (Euclid).
 *
 * @param a first integer
 * @param b second integer
 * @return gcd(a, b)
 */
int gcd( int a, int b ) {
  if ( b == 0 ) return a;
  return gcd( b, a % b );
}
/**
 * Least common multiple.
 *
 * @param a first integer
 * @param b second integer
 * @return lcm(a, b)
 */
int lcm( int a, int b ) {
  return ( a * b / gcd( a, b ) );
}


/**
 * Reads the lattice, process grid and block sizes of every level from the input file (defaults for the
 * coarse levels derived from the finer ones).
 *
 * @param in input file
 * @param ls number of levels
 */
void read_geometry_data( FILE *in, int ls ) {

  void *save_pt;
  char inputstr[STRINGLENGTH];
  int i, mu, nb, nls, nlls, flag;

  for ( i = 0; i < ls; i++ ) {

    // global lattice
    sprintf( inputstr, "d%d global lattice:", i );
    save_pt = g.global_lattice[i];
    if ( i > 0 ) {
      if ( !read_parameter( &save_pt, inputstr, "%d", 4, in, _DEFAULT_SET ) ) {
        nls = 1;
        for ( mu = 0; mu < 4; mu++ ) {
          g.global_lattice[i][mu] = g.global_lattice[i - 1][mu] / g.block_lattice[i - 1][mu];
          nls *= g.global_lattice[i][mu];
        }
        if ( g.odd_even && nls < 2 ) {
          warning0( "lattice dimensions not valid for a %d-level method, choosing a %d-level method\n", g.num_levels,
                    i );
          g.num_levels = i;
          ls = i;
          break;
        }
      }
    } else {
      read_parameter( &save_pt, inputstr, "%d", 4, in, _NO_DEFAULT_SET );
    }

    // local lattice
    sprintf( inputstr, "d%d local lattice:", i );
    save_pt = g.local_lattice[i];
    if ( i > 0 ) {
      if ( !read_parameter( &save_pt, inputstr, "%d", 4, in, _DEFAULT_SET ) ) {
        nls = 1;
        nlls = 1;
        for ( mu = 0; mu < 4; mu++ ) {
          g.local_lattice[i][mu] = g.local_lattice[i - 1][mu] / g.block_lattice[i - 1][mu];
          nlls *= g.local_lattice[i][mu];
          nls *= g.global_lattice[i][mu];
        }
        if ( g.odd_even && nlls < 2 ) {
          if ( nls / nlls > 1 ) {
            mu = shortest_dir( g.local_lattice[i] );
            if ( g.global_lattice[i][mu] > g.local_lattice[i][mu] ) {
              g.local_lattice[i][mu] *= lcm( g.local_lattice[i][mu], g.global_lattice[i][mu] / g.local_lattice[i][mu] );
            }
          }
        }
      }
    } else {
      read_parameter( &save_pt, inputstr, "%d", 4, in, _NO_DEFAULT_SET );
    }

    // block lattice
    for ( mu = 0; mu < 4; mu++ ) g.block_lattice[i][mu] = 1;
    if ( i < ls - 1 ) {
      sprintf( inputstr, "d%d block lattice:", i );
      save_pt = g.block_lattice[i];
      if ( i > 0 ) {
        if ( !read_parameter( &save_pt, inputstr, "%d", 4, in, _DEFAULT_SET ) ) {
          nls = 1;
          nb = 1;
          flag = 1;
          for ( mu = 0; mu < 4; mu++ ) {
            if ( DIVIDES( 2, g.global_lattice[i][mu] ) ) {
              g.block_lattice[i][mu] = 2;
            } else if ( DIVIDES( 3, g.global_lattice[i][mu] ) ) {
              g.block_lattice[i][mu] = 3;
            } else {
              warning0( "lattice dimensions not valid for a %d-level method, choosing a %d-level method\n",
                        g.num_levels, i + 1 );
              g.num_levels = i + 1;
              ls = i + 1;
              g.block_lattice[i][mu] = 1;
              flag = 0;
              break;
            }
            nb *= g.local_lattice[i][mu] / g.block_lattice[i][mu];

            if ( g.local_lattice[i][mu] < g.block_lattice[i][mu] ) {
              g.local_lattice[i][mu] *= g.block_lattice[i][mu];
              if ( !DIVIDES( g.local_lattice[i][mu], g.global_lattice[i][mu] ) ) {
                g.local_lattice[i][mu] /= g.block_lattice[i][mu];
              }
              warning0( "lattice dimensions not valid for a %d-level method, choosing a %d-level method\n",
                        g.num_levels, i + 1 );
              g.num_levels = i + 1;
              ls = i + 1;
              g.block_lattice[i][mu] = 1;
              flag = 0;
              break;
            }
          }

          if ( flag == 1 && g.method == 2 && nb == 1 ) {
            mu = shortest_dir( g.local_lattice[i] );
            if ( g.global_lattice[i][mu] > g.local_lattice[i][mu] ) {
              g.local_lattice[i][mu] *= lcm( g.local_lattice[i][mu], g.global_lattice[i][mu] / g.local_lattice[i][mu] );
            }
          }
        }
      } else {
        read_parameter( &save_pt, inputstr, "%d", 4, in, _NO_DEFAULT_SET );
      }
    }

#ifdef DEBUG
    printf00( "level: %d, gl: %3d %3d %3d %3d\n", i, g.global_lattice[i][0], g.global_lattice[i][1],
              g.global_lattice[i][2], g.global_lattice[i][3] );

    printf00( "level: %d, ll: %3d %3d %3d %3d\n", i, g.local_lattice[i][0], g.local_lattice[i][1],
              g.local_lattice[i][2], g.local_lattice[i][3] );

    printf00( "level: %d, bl: %3d %3d %3d %3d\n\n", i, g.block_lattice[i][0], g.block_lattice[i][1],
              g.block_lattice[i][2], g.block_lattice[i][3] );
#endif


    sprintf( inputstr, "d%d post smooth iter:", i );
    save_pt = &( g.post_smooth_iter[i] );
    g.post_smooth_iter[i] = 2;
    read_parameter( &save_pt, inputstr, "%d", 1, in, _DEFAULT_SET );

    sprintf( inputstr, "d%d preconditioner cycles:", i );
    save_pt = &( g.ncycle[i] );
    g.ncycle[i] = 1;
    read_parameter( &save_pt, inputstr, "%d", 1, in, _DEFAULT_SET );

    sprintf( inputstr, "d%d relaxation factor:", i );
    save_pt = &( g.relax_fac[i] );
    g.relax_fac[i] = 1.0;
    read_parameter( &save_pt, inputstr, "%lf", 1, in, _DEFAULT_SET );

    sprintf( inputstr, "d%d block iter:", i );
    save_pt = &( g.block_iter[i] );
    g.block_iter[i] = 4;
    read_parameter( &save_pt, inputstr, "%d", 1, in, _DEFAULT_SET );

    sprintf( inputstr, "d%d setup iter:", i );
    save_pt = &( g.setup_iter[i] );
    if ( i == 0 )
      g.setup_iter[i] = 6;
    else if ( i == 1 )
      g.setup_iter[i] = 3;
    else if ( i > 1 )
      g.setup_iter[i] = 2;
    read_parameter( &save_pt, inputstr, "%d", 1, in, _DEFAULT_SET );

#ifdef CUDA_OPT
    sprintf( inputstr, "d%d CUDA threads per CUDA block type1:", i );
    save_pt = &( g.CUDA_threads_per_CUDA_block_type1[i] );
    if ( i == 0 ) {
      g.CUDA_threads_per_CUDA_block_type1[i] = 96;
    } else {
      g.CUDA_threads_per_CUDA_block_type1[i] = 32;
    }
    read_parameter( &save_pt, inputstr, "%d", 1, in, _DEFAULT_SET );

    sprintf( inputstr, "d%d CUDA threads per lattice site type1:", i );
    save_pt = &( g.CUDA_threads_per_lattice_site_type1[i] );
    if ( i == 0 ) {
      g.CUDA_threads_per_lattice_site_type1[i] = 6;
    } else {
      g.CUDA_threads_per_lattice_site_type1[i] = 1;
    }
    read_parameter( &save_pt, inputstr, "%d", 1, in, _DEFAULT_SET );

    sprintf( inputstr, "d%d CUDA threads per CUDA block type2:", i );
    save_pt = &( g.CUDA_threads_per_CUDA_block_type2[i] );
    if ( i == 0 ) {
      g.CUDA_threads_per_CUDA_block_type2[i] = 32;
    } else {
      g.CUDA_threads_per_CUDA_block_type2[i] = 32;
    }
    read_parameter( &save_pt, inputstr, "%d", 1, in, _DEFAULT_SET );

    sprintf( inputstr, "d%d CUDA threads per lattice site type2:", i );
    save_pt = &( g.CUDA_threads_per_lattice_site_type2[i] );
    if ( i == 0 ) {
      g.CUDA_threads_per_lattice_site_type2[i] = 1;
    } else {
      g.CUDA_threads_per_lattice_site_type2[i] = 1;
    }
    read_parameter( &save_pt, inputstr, "%d", 1, in, _DEFAULT_SET );
#endif

    sprintf( inputstr, "d%d test vectors:", i );

    save_pt = &( g.num_eig_vect[i] );
    if ( i == 0 )
      g.num_eig_vect[i] = 20;
    else
#ifdef SSE
      g.num_eig_vect[i] =
          MAX( 4, ( (int)( 1.5 * g.num_eig_vect[0] ) - ( ( (int)( 1.5 * g.num_eig_vect[0] ) ) % SIMD_LENGTH_float ) ) );
#else
      g.num_eig_vect[i] = 1.5 * g.num_eig_vect[0];
#endif
    read_parameter( &save_pt, inputstr, "%d", 1, in, _DEFAULT_SET );
  }
}

/**
 * Lattice, process grid and block sizes of every level from the interface parameters (x, y, z, t order
 * reversed).
 *
 * @param amg_params DDalphaAMG parameters of the interface
 */
void set_geometry_data( struct dd_alpha_amg_parameters *amg_params ) {
  int ls = MAX( g.num_levels, 2 );
  for ( int i = 0; i < ls; i++ ) {
    for ( int mu = 0; mu < 4; mu++ ) {
      g.global_lattice[i][mu] = amg_params->global_lattice[i][3 - mu];
      g.local_lattice[i][mu] = amg_params->local_lattice[i][3 - mu];
      g.block_lattice[i][mu] = amg_params->block_lattice[i][3 - mu];
    }
    g.num_eig_vect[i] = amg_params->mg_basis_vectors[i];
  }
}

/**
 * Reads the solver parameters: mixed precision, method, odd-even, interpolation, setup, smoother and
 * coarse-grid iterations, tolerances, etc.
 *
 * @param in input file
 * @param l level
 */
void read_solver_parameters( FILE *in, level_struct *l ) {

  void *save_pt;

  save_pt = &( g.mixed_precision );
  g.mixed_precision = 2;
  read_parameter( &save_pt, "mixed precision:", "%d", 1, in, _DEFAULT_SET );
  if ( g.num_levels == 1 )
    g.interpolation = 0;
  else {
    save_pt = &( g.interpolation );
    g.interpolation = 2;
    read_parameter( &save_pt, "interpolation:", "%d", 1, in, _DEFAULT_SET );
  }

  save_pt = &( g.randomize );
  g.randomize = 0;
  read_parameter( &save_pt, "randomize test vectors:", "%d", 1, in, _DEFAULT_SET );
  save_pt = &( g.coarse_iter );
  g.coarse_iter = 25;
  read_parameter( &save_pt, "coarse grid iterations:", "%d", 1, in, _DEFAULT_SET );
  save_pt = &( g.coarse_restart );
  g.coarse_restart = 40;
  read_parameter( &save_pt, "coarse grid restarts:", "%d", 1, in, _DEFAULT_SET );
  save_pt = &( g.coarse_tol );
  g.coarse_tol = 5E-2;
  read_parameter( &save_pt, "coarse grid tolerance:", "%le", 1, in, _DEFAULT_SET );
  save_pt = &( g.odd_even );
  g.odd_even = 1;
  read_parameter( &save_pt, "odd even preconditioning:", "%d", 1, in, _DEFAULT_SET );

#ifdef GCRODR
  save_pt = &( g.gcrodr_k );
  g.gcrodr_k = 15;
  read_parameter( &save_pt, "coarse grid gcrodr_k:", "%d", 1, in, _DEFAULT_SET );

  save_pt = &( g.gcrodr_k_setup );
  g.gcrodr_k_setup = 15;
  read_parameter( &save_pt, "coarse grid gcrodr_k_setup:", "%d", 1, in, _DEFAULT_SET );

  save_pt = &( g.gcrodr_k_solve );
  g.gcrodr_k_solve = 15;
  read_parameter( &save_pt, "coarse grid gcrodr_k_solve:", "%d", 1, in, _DEFAULT_SET );

  save_pt = &( g.gcrodr_upd_itrs_setup );
  g.gcrodr_upd_itrs_setup = 5;
  read_parameter( &save_pt, "coarse grid gcrodr_upd_itrs_setup:", "%d", 1, in, _DEFAULT_SET );

  save_pt = &( g.gcrodr_upd_itrs_solve );
  g.gcrodr_upd_itrs_solve = 5;
  read_parameter( &save_pt, "coarse grid gcrodr_upd_itrs_solve:", "%d", 1, in, _DEFAULT_SET );

#endif

#ifdef POLYPREC
  save_pt = &( g.polyprec_d );
  g.polyprec_d = 5;
  read_parameter( &save_pt, "coarse grid polyprec_d:", "%d", 1, in, _DEFAULT_SET );
  g.polyprec_d++;

  save_pt = &( g.polyprec_d_setup );
  g.polyprec_d_setup = 5;
  read_parameter( &save_pt, "coarse grid polyprec_d_setup:", "%d", 1, in, _DEFAULT_SET );
  g.polyprec_d_setup++;

  save_pt = &( g.polyprec_d_solve );
  g.polyprec_d_solve = 5;
  read_parameter( &save_pt, "coarse grid polyprec_d_solve:", "%d", 1, in, _DEFAULT_SET );
  g.polyprec_d_solve++;
#endif

//#ifdef BLOCK_JACOBI
#if 0
  save_pt = &(g.local_polyprec_d); g.local_polyprec_d = 5;
  read_parameter( &save_pt, "coarse grid local_polyprec_d:", "%d", 1, in, _DEFAULT_SET );
  g.local_polyprec_d++;
#endif

  save_pt = &( l->real_shift );
  read_parameter( &save_pt, "m0:", "%lf", 1, in, _NO_DEFAULT_SET ); // ensuring downward compatibility
  read_parameter( &save_pt, "solver m0:", "%lf", 1, in, _DEFAULT_SET );

  save_pt = &( g.csw );
  read_parameter( &save_pt, "csw:", "%lf", 1, in, _NO_DEFAULT_SET );

#ifdef TM_COARSEST
  save_pt = &( g.mu_coarsest );
  g.mu_coarsest = 0.0001;
  read_parameter( &save_pt, "mu coarsest:", "%lf", 1, in, _DEFAULT_SET );
#endif

  save_pt = &( g.setup_m0 );
  read_parameter( &save_pt, "setup m0:", "%lf", 1, in, _DEFAULT_SET );

  save_pt = &( g.method );
  g.method = 2;
  read_parameter( &save_pt, "method:", "%d", 1, in, _DEFAULT_SET );
#if defined( GCR_SMOOTHER ) || defined( RICHARDSON_SMOOTHER )
  // GCR and Richardson can only be used as smoothers in combination with g.method=4
  if ( g.method != 4 ) {
    error0( "GCR and/or Richardson can only be used as smoothers in combination with g.method=4\n" );
  }
#endif

#if defined( RICHARDSON_SMOOTHER )
  save_pt = &( g.smoother_richardson_BPI_iters );
  g.smoother_richardson_BPI_iters = 10;
  read_parameter( &save_pt, "smoother richardson BPI iters:", "%d", 1, in, _DEFAULT_SET );
  save_pt = &( g.richardson_sub_degree );
  g.richardson_sub_degree = 1;
  read_parameter( &save_pt, "richardson sub degree:", "%d", 1, in, _DEFAULT_SET );
  save_pt = &( g.richardson_factor );
  g.richardson_factor = 1.5;
  read_parameter( &save_pt, "richardson factor:", "%lf", 1, in, _DEFAULT_SET );
#endif

  save_pt = &( g.restart );
  g.restart = 10;
  read_parameter( &save_pt, "iterations between restarts:", "%d", 1, in, _DEFAULT_SET );
  save_pt = &( g.max_restart );
  g.max_restart = 100;
  read_parameter( &save_pt, "maximum of restarts:", "%d", 1, in, _DEFAULT_SET );
  save_pt = &( g.tol );
  g.tol = 1E-10;
  read_parameter( &save_pt, "tolerance for relative residual:", "%le", 1, in, _DEFAULT_SET );
  save_pt = &( g.print );
  g.print = 0;
  read_parameter( &save_pt, "print mode:", "%d", 1, in, _DEFAULT_SET );

  if ( g.randomize ) {
    srand( time( 0 ) + 1000 * g.my_rank );
  } else
    srand( 1000 * g.my_rank );
  dd_rng_seed = (unsigned long long)rand();
}

/**
 * Solver parameters from the interface parameters.
 *
 * @param amg_params DDalphaAMG parameters of the interface
 * @param l level
 */
void set_solver_parameters( struct dd_alpha_amg_parameters *amg_params, level_struct *l ) {

  g.mixed_precision = 1;
  g.interpolation = 2;
  g.randomize = 0;
  g.coarse_iter = amg_params->coarse_grid_iterations;
  g.coarse_restart = amg_params->coarse_grid_maximum_number_of_restarts;
  g.coarse_tol = amg_params->coarse_grid_tolerance;
  g.odd_even = 1;

  l->real_shift = amg_params->solver_mass;
  g.setup_m0 = amg_params->setup_mass;
  g.csw = amg_params->c_sw;

  g.method = 2;
  l->n_cy = 1;
  // outer solver in MG not used not used, -1 should disable allocations
  g.restart = -1;
  g.max_restart = 100;
  g.tol = 1e-10;
  g.print = 1;

  // setting status to maximum to force initial setup
  g.mg_setup_status.gauge_updates_since_last_setup = amg_params->discard_setup_after;
  g.mg_setup_status.gauge_updates_since_last_setup_update = amg_params->update_setup_after;
}


/**
 * Reads the test-vector file parameters if the test vectors are read from file (g.interpolation = 4).
 *
 * @param in input file
 */
void read_testvector_io_data_if_necessary( FILE *in ) {

  void *save_pt;
  if ( g.interpolation == 4 ) {
    save_pt = &( g.tv_io_single_file );
    g.tv_io_single_file = 1;
    read_parameter( &save_pt, "test vector io from single file:", "%d", 1, in, _DEFAULT_SET );
    save_pt = &( g.tv_io_file_name );
    read_parameter( &save_pt, "test vector io file name:", "%s", 1, in, _NO_DEFAULT_SET );
  }
}
/**
 * Reads the parameter scan settings of the variable table (evaluation mode).
 *
 * @param in input file
 */
void read_evaluation_parameters_if_necessary( FILE *in ) {

  void *save_pt;
  save_pt = &( g.vt.evaluation );
  g.vt.evaluation = 0;
  read_parameter( &save_pt, "evaluation:", "%d", 1, in, _DEFAULT_SET );
  if ( g.vt.evaluation ) {
    save_pt = &( g.vt.scan_var );
    read_parameter( &save_pt, "scan variable:", "%s", 1, in, _NO_DEFAULT_SET );
    save_pt = &( g.vt.start_val );
    read_parameter( &save_pt, "start value:", "%lf", 1, in, _NO_DEFAULT_SET );
    save_pt = &( g.vt.end_val );
    read_parameter( &save_pt, "end value:", "%lf", 1, in, _NO_DEFAULT_SET );
    save_pt = &( g.vt.step_size );
    read_parameter( &save_pt, "step size:", "%lf", 1, in, _NO_DEFAULT_SET );
    save_pt = &( g.vt.multiplicative );
    read_parameter( &save_pt, "multiplicative:", "%d", 1, in, _NO_DEFAULT_SET );
    save_pt = &( g.vt.shift_update );
    read_parameter( &save_pt, "shift update:", "%d", 1, in, _NO_DEFAULT_SET );
    save_pt = &( g.vt.re_setup );
    read_parameter( &save_pt, "setup update:", "%d", 1, in, _NO_DEFAULT_SET );
    save_pt = &( g.vt.track_error );
    g.vt.track_error = 0;
    read_parameter( &save_pt, "track error:", "%d", 1, in, _NO_DEFAULT_SET );
    save_pt = &( g.vt.track_cgn_error );
    g.vt.track_cgn_error = 0;
    read_parameter( &save_pt, "compare with CGN error:", "%d", 1, in, _DEFAULT_SET );
    save_pt = &( g.vt.average_over );
    g.vt.average_over = 1;
    read_parameter( &save_pt, "average over:", "%d", 1, in, _DEFAULT_SET );
  }
}

/**
 * Reads the K-cycle parameters (on/off, restart length, number of restarts, tolerance).
 *
 * @param in input file
 */
void read_kcycle_data( FILE *in ) {

  void *save_pt;
  save_pt = &( g.kcycle );
  g.kcycle = 1;
  read_parameter( &save_pt, "kcycle:", "%d", 1, in, _DEFAULT_SET );
  save_pt = &( g.kcycle_restart );
  g.kcycle_restart = 5;
  read_parameter( &save_pt, "kcycle length:", "%d", 1, in, _DEFAULT_SET );
  save_pt = &( g.kcycle_max_restart );
  g.kcycle_max_restart = 2;
  read_parameter( &save_pt, "kcycle restarts:", "%d", 1, in, _DEFAULT_SET );
  save_pt = &( g.kcycle_tol );
  g.kcycle_tol = 1E-1;
  read_parameter( &save_pt, "kcycle tolerance:", "%le", 1, in, _DEFAULT_SET );
}

/**
 * Default K-cycle parameters of the interface (K-cycle on, restart 5, 2 restarts, tolerance 1e-1).
 */
void set_kcycle_data() {

  g.kcycle = 1;
  g.kcycle_restart = 5;
  g.kcycle_max_restart = 2;
  g.kcycle_tol = 1e-1;
}

/**
 * Checks the consistency of the parameters (lattice, process grid, block and aggregate sizes, number of test
 * vectors, SSE restrictions) and stops with an error message if they are inconsistent.
 *
 * @param ls number of levels
 * @param l level
 */
void validate_parameters( int ls, level_struct *l ) {

  int i;
  int mu;

#ifdef SSE
  if ( !g.odd_even )
    warning0( "The SSE implementation is based on the odd-even preconditioned code.\
    \n         Switch on odd-even preconditioning in the input file.\n" );
  ASSERT( g.odd_even );
#endif

  if ( g.method == 5 && g.interpolation != 0 ) {
    warning0(
        "Multigrid with BiCGstab smoothing is not supported.\n         Switching to FGMRES preconditioned with BiCGstab (g.interpolation=0).\n" );
    g.interpolation = 0;
  }

  if ( g.method == -1 && g.mixed_precision == 2 ) {
    error0( "Mixed precision 2 is a (F)GMRES option and thus only compatible with methods"
            ">= 0 (i.e. pure GMRES and FGMRES)." );
  }

  ASSERT( ASCENDING( 0, g.rhs, 2 ) );
  ASSERT( ASCENDING( -1, g.method, 5 ) );

  ASSERT( IMPLIES( g.vt.evaluation, g.rhs <= 2 ) );
#ifdef _20TV
  ASSERT( g.num_eig_vect == 20 );
#endif

  for ( i = 0; i < g.num_levels; i++ )
    for ( mu = 0; mu < 4; mu++ ) ASSERT( DIVIDES( g.local_lattice[i][mu], g.global_lattice[i][mu] ) );

  for ( i = 0; i < g.num_levels - 1; i++ )
    for ( mu = 0; mu < 4; mu++ ) {
      ASSERT( DIVIDES( g.global_lattice[i + 1][mu], g.global_lattice[i][mu] ) );
      ASSERT( DIVIDES( g.block_lattice[i][mu], g.local_lattice[i][mu] ) );
      ASSERT( DIVIDES( g.global_lattice[i][mu] / g.global_lattice[i + 1][mu], g.local_lattice[i][mu] ) );
      ASSERT( DIVIDES( g.block_lattice[i][mu], g.global_lattice[i][mu] / g.global_lattice[i + 1][mu] ) );
#ifdef SSE
      if ( !( g.block_lattice[i][mu] == g.global_lattice[i][mu] / g.global_lattice[i + 1][mu] ) )
        warning0( "when using SSE, Schwarz block size and aggregate size have to match.\n" );
      ASSERT( g.block_lattice[i][mu] == g.global_lattice[i][mu] / g.global_lattice[i + 1][mu] );
#endif
    }

  //for ( i=0; i<g.num_levels-2; i++ )
  //  ASSERT( g.num_eig_vect[i] <= g.num_eig_vect[i+1] );

  if ( g.odd_even ) {
    int coarse_sites_per_core = 1;
    for ( mu = 0; mu < 4; mu++ ) {
      ASSERT( DIVIDES( 2, g.global_lattice[g.num_levels - 1][mu] ) );
      coarse_sites_per_core *= g.local_lattice[g.num_levels - 1][mu];
    }
    ASSERT( DIVIDES( 2, coarse_sites_per_core ) );
  }

  if ( g.method == 2 ) {
    for ( i = 0; i < ls - 1; i++ ) {
      int num_blocks = 1;
      for ( mu = 0; mu < 4; mu++ ) { num_blocks *= ( g.local_lattice[i][mu] / g.block_lattice[i][mu] ); }
      ASSERT( num_blocks >= 2 );
    }
  }

  for ( mu = 0; mu < 4; mu++ )
    ASSERT( IMPLIES( g.rhs == 3, ASCENDING( 0, g.propagator_coords[mu], l->global_lattice[mu] - 1 ) ) );

  ASSERT( IMPLIES( g.method > 0 && g.interpolation > 0, g.coarse_iter > 0 ) );
  ASSERT( IMPLIES( g.method > 0 && g.interpolation > 0, g.coarse_restart > 0 ) );
  ASSERT( IMPLIES( g.method > 0 && g.interpolation > 0, 0 < g.coarse_tol && g.coarse_tol < 1 ) );
  ASSERT( IMPLIES( g.method > 0, l->n_cy > 0 ) );
  ASSERT( g.max_restart > 0 );
  ASSERT( 0 < g.tol && g.tol < 1 );
  ASSERT( ASCENDING( 0, g.kcycle, 1 ) );
  ASSERT( IMPLIES( g.kcycle && g.method > 0, g.kcycle_restart > 0 ) );
  ASSERT( IMPLIES( g.kcycle && g.method > 0, g.kcycle_max_restart > 0 ) );
  ASSERT( IMPLIES( g.kcycle && g.method > 0, 0 < g.kcycle_tol && g.kcycle_tol < 1 ) );

#ifdef SSE
  ASSERT( g.mixed_precision );
//   ASSERT( DIVIDES( 4, g.num_eig_vect[0] ) );
#endif
}

/**
 * Allocates the level-dependent parameter arrays of the global structure once the number of levels is known.
 *
 * @param ls number of levels
 */
void allocate_for_global_struct_after_read_global_info( int ls ) {

  int i;
  MALLOC( g.global_lattice, int *, ls );
  MALLOC( g.local_lattice, int *, ls );
  MALLOC( g.block_lattice, int *, ls );
  g.global_lattice[0] = NULL;
  g.local_lattice[0] = NULL;
  g.block_lattice[0] = NULL;
  MALLOC( g.global_lattice[0], int, 4 * ls );
  MALLOC( g.local_lattice[0], int, 4 * ls );
  MALLOC( g.block_lattice[0], int, 4 * ls );
  MALLOC( g.post_smooth_iter, int, ls );
  MALLOC( g.ncycle, int, ls );
  MALLOC( g.relax_fac, double, ls );
  MALLOC( g.block_iter, int, ls );
  MALLOC( g.setup_iter, int, ls );
  MALLOC( g.num_eig_vect, int, ls );
#ifdef CUDA_OPT
  MALLOC( g.CUDA_threads_per_CUDA_block_type1, int, ls );
  MALLOC( g.CUDA_threads_per_lattice_site_type1, int, ls );
  MALLOC( g.CUDA_threads_per_CUDA_block_type2, int, ls );
  MALLOC( g.CUDA_threads_per_lattice_site_type2, int, ls );
#endif

  for ( i = 1; i < ls; i++ ) {
    g.global_lattice[i] = g.global_lattice[0] + i * 4;
    g.local_lattice[i] = g.local_lattice[0] + i * 4;
    g.block_lattice[i] = g.block_lattice[0] + i * 4;
  }
}

/**
 * Sets the finest level structure and the derived global values (lattice sizes, process grid, splittings,
 * number of processes) from the parameters.
 *
 * @param l level
 */
void set_level_and_global_structs_according_to_global_struct( level_struct *l ) {

  int mu;

  l->level = g.num_levels - 1;
  l->depth = 0;
  l->idle = 0;
  l->global_lattice = g.global_lattice[0];
  l->local_lattice = g.local_lattice[0];
  l->block_lattice = g.block_lattice[0];
  l->post_smooth_iter = g.post_smooth_iter[0];
  l->n_cy = g.ncycle[0];
  l->relax_fac = g.relax_fac[0];
  l->block_iter = g.block_iter[0];
  l->setup_iter = g.setup_iter[0];
  l->num_eig_vect = g.num_eig_vect[0];

  // compute some additional values
  l->num_lattice_site_var = 12;
  g.num_processes = 1;
  for ( mu = 0; mu < 4; mu++ ) {
    l->comm_offset[mu] = 1;
    l->coarsening[mu] = g.global_lattice[0][mu] / MAX( 1, g.global_lattice[1][mu] );
    l->global_splitting[mu] = l->global_lattice[mu] / l->local_lattice[mu];
    g.process_grid[mu] = l->global_splitting[mu];
    l->periodic_bc[mu] = 1;
    g.num_processes *= l->global_splitting[mu];
  }

  l->dirac_shift = l->real_shift;
  l->even_shift = l->dirac_shift;
  l->odd_shift = l->dirac_shift;
  g.solve_m0 = l->dirac_shift;
  g.setup_m0 = l->dirac_shift;
}

/**
 * Reads all the parameters from the input file, validates them and sets the global and level structures.
 *
 * @param inputfile name of the input file
 * @param l level
 */
void lg_in( char *inputfile, level_struct *l ) {

  FILE *in;

  ASSERT( ( in = fopen( inputfile, "r" ) ) != NULL );

  set_default_global_info();
  read_global_info( in );

  int ls = MAX( g.num_levels, 2 );
  allocate_for_global_struct_after_read_global_info( ls );

  read_solver_parameters( in, l );
  read_geometry_data( in, ls );

  ls = MAX( g.num_levels, 2 );

  set_level_and_global_structs_according_to_global_struct( l );

  read_testvector_io_data_if_necessary( in );
  read_evaluation_parameters_if_necessary( in );
  read_kcycle_data( in );

  validate_parameters( ls, l );

  printf00( "configuration: %s\n", g.in );
  if ( g.rhs == 4 ) printf00( "source list: %s\n", g.source_list );
  fclose( in );
}

/**
 * Changes only the parameters that can also be changed after the initial setup (smoothing and setup
 * iterations, tolerances).
 *
 * @param amg_params DDalphaAMG parameters of the interface
 */
void update_parameters_in_global_struct( const struct dd_alpha_amg_parameters *amg_params ) {
  // changes only parameters that can also be changed after initial setup
  int ls = MAX( g.num_levels, 2 );
  for ( int i = 0; i < ls; i++ ) {
    g.post_smooth_iter[i] = amg_params->post_smooth_iterations[i];
    g.block_iter[i] = amg_params->post_smooth_block_iterations[i];
    g.setup_iter[i] = amg_params->setup_iterations[i];
  }
  g.mass_for_next_solve = amg_params->solver_mass;
}
/**
 * Copies the parameters that can change after the initial setup into the level structures (all levels).
 *
 * @param l level
 */
void update_parameters_in_level_structs( level_struct *l ) {

  l->post_smooth_iter = g.post_smooth_iter[l->depth];
  l->block_iter = g.block_iter[l->depth];
  l->setup_iter = g.setup_iter[l->depth];

  // for some reason coarser levels are initialized late, so we cannot always recurse here
  if ( l->level > 0 && l->next_level != NULL ) update_parameters_in_level_structs( l->next_level );
}

/**
 * Sets all the parameters from the interface parameters (library use, instead of the input file).
 *
 * @param amg_params DDalphaAMG parameters of the interface
 * @param l level
 */
void set_dd_alpha_amg_parameters( struct dd_alpha_amg_parameters *amg_params, level_struct *l ) {

  g.amg_params = *amg_params;
  set_default_global_info();
  set_global_info( amg_params );
  int ls = MAX( g.num_levels, 2 );
  allocate_for_global_struct_after_read_global_info( ls );

  set_geometry_data( amg_params );
  update_parameters_in_global_struct( amg_params );
  set_solver_parameters( amg_params, l );

  set_level_and_global_structs_according_to_global_struct( l );

  set_kcycle_data();

  validate_parameters( ls, l );
}

/**
 * Updates the parameters that can change after the initial setup (library use).
 *
 * @param amg_params DDalphaAMG parameters of the interface
 * @param l level
 */
void update_dd_alpha_amg_parameters( const struct dd_alpha_amg_parameters *amg_params, level_struct *l ) {
  update_parameters_in_global_struct( amg_params );
  update_parameters_in_level_structs( l );
}
