/**
 * @file
 * Level structure: lattice and block sizes, operators, smoother, interpolation, solvers and buffers of one
 * level of the hierarchy.
 */
#ifndef LEVEL_STRUCT_H
#define LEVEL_STRUCT_H

#ifndef IMPORT_FROM_EXTERN_C
#include <mpi.h>
#endif
#include "algorithm_structs_float.h"
#include "algorithm_structs_double.h"
#include "profiling_old_float.h"
#include "profiling_old_double.h"


/**
 * One level of the multigrid hierarchy. Distributed: non-idling processes of the previous level; gathered:
 * non-idling processes of the current level.
 */
typedef struct level_struct {

  /** Operator of the level, double precision (distributed). */
  operator_double_struct op_double;
  /** Operator of the level, single precision (distributed). */
  operator_float_struct op_float;
  /** Odd-even operator, double precision. */
  operator_double_struct oe_op_double;
  /** Odd-even operator, single precision. */
  operator_float_struct oe_op_float;
  /** Schwarz smoother, double precision (gathered). */
  schwarz_double_struct s_double;
  /** Schwarz smoother, single precision (gathered). */
  schwarz_float_struct s_float;
  /** Interpolation / aggregation, double precision. */
  interpolation_double_struct is_double;
  /** Interpolation / aggregation, single precision. */
  interpolation_float_struct is_float;
  /** Gathering parameters and buffers, double precision. */
  gathering_double_struct gs_double;
  /** Gathering parameters and buffers, single precision. */
  gathering_float_struct gs_float;
  /** K-cycle solver (or coarsest-level solver), single precision. */
  gmres_float_struct p_float;
  /** K-cycle solver (or coarsest-level solver), double precision. */
  gmres_double_struct p_double;
  /** GMRES as a smoother, single precision. */
  gmres_float_struct sp_float;
  /** GMRES as a smoother, double precision. */
  gmres_double_struct sp_double;
  /** Dummy GMRES structure, single precision. */
  gmres_float_struct dummy_p_float;
  /** Dummy GMRES structure, double precision. */
  gmres_double_struct dummy_p_double;
  /** Profiling, single precision. */
  profiling_float_struct prof_float;
  /** Profiling, double precision. */
  profiling_double_struct prof_double;

  /** Communication: MPI requests. */
  MPI_Request *reqs;
  /**
   * parent_rank: rank that gathers this process on the next level; idle: 1 if the process has no part of this
   * level; neighbor_rank: neighbor ranks per direction and orientation; num_processes(_dir): number of
   * processes of the level (per direction).
   */
  int parent_rank, idle, neighbor_rank[8], num_processes, num_processes_dir[4];
  /** Global lattice size per direction. */
  int *global_lattice;
  /** Local lattice size per direction. */
  int *local_lattice;
  /** Schwarz block size per direction. */
  int *block_lattice;
  /** Number of test vectors (the next level has 2*num_eig_vect variables per site). */
  int num_eig_vect;
  /** Aggregate size per direction. */
  int coarsening[4];
  /** Number of processes per direction. */
  int global_splitting[4];
  /** Periodic boundary conditions per direction. */
  int periodic_bc[4];
  /** Offset of the process coordinates of the level. */
  int comm_offset[4];
  /**
   * Degrees of freedom on a site: 12 on the fine lattice (complex d.o.f.), 2*num_eig_vect on coarser
   * lattices.
   */
  int num_lattice_site_var;
  /** Level index, 0 = coarsest. */
  int level;
  /** Depth, 0 = finest. */
  int depth;
  /** Number of sites in local volume + ghost shell (either fw or bw). */
  int num_lattice_sites;
  /** Number of sites in local volume. */
  int num_inner_lattice_sites;
  /** Number of boundary sites per direction. */
  int num_boundary_sites[4];
  /** Complex d.o.f. in local volume + ghost shell = num_lattice_sites * num_lattice_site_var. */
  int vector_size;
  /** Complex d.o.f. in local volume = num_inner_lattice_sites * num_lattice_site_var. */
  int inner_vector_size;
  /** Complex d.o.f. of a vector in the Schwarz layout (with the block boundaries). */
  int schwarz_vector_size;
  /** Number of entries of the neighbor couplings. */
  int D_size;
  /** Number of entries of the self couplings. */
  int clover_size;
  /** Operator: real part of the shift. */
  double real_shift;
  /** Shifts of the operator (twisted mass: even and odd sites). */
  complex_double dirac_shift, even_shift, odd_shift;
  /** Buffer vectors, single precision. */
  vector_float vbuf_float[9], sbuf_float[2];
  /** Buffer vectors, double precision. */
  vector_double vbuf_double[9], sbuf_double[2];
  /** Storage + daggered-operator buffers. */
  vector_double x;
  /** Local solver parameters: tolerance and relaxation factor of the smoother. */
  double tol, relax_fac;
  /** Number of cycles, smoothing iterations, block solver iterations, setup iterations. */
  int n_cy, post_smooth_iter, block_iter, setup_iter;

  /** Next coarser level. */
  struct level_struct *next_level;

  /** Threading of the level. */
  struct Thread *threading;

#if defined( GCRODR ) || defined( POLYPREC )
  /** "bool", if on H will be copied. */
  int dup_H;
#endif

} level_struct;

#endif // LEVEL_STRUCT_H
