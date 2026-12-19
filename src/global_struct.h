/**
 * @file
 * Global structure: parameters of the method, finest-level operators, outer solvers, timings and counters.
 */
#ifndef GLOBAL_STRUCT_H
#define GLOBAL_STRUCT_H

#ifndef IMPORT_FROM_EXTERN_C
#include <mpi.h>
#endif

#include <stdio.h>
#include "global_defs.h"
#include "algorithm_structs_double.h"
#include "algorithm_structs_float.h"
#include "algorithm_structs.h"
#include "var_table.h"
#include "dd_alpha_amg_parameters.h"
#include "dd_alpha_amg_setup_status.h"

/**
 * Global structure (one instance, g): parameters of the method, finest-level operators, outer solvers,
 * communication, timings and counters.
 */
typedef struct global_struct
{

    /** Log file (-DWRITE_LOGFILE). */
    FILE *logfile;

    /** Outer solver, double precision. */
    gmres_double_struct p;
    /** Outer solver, mixed precision. */
    gmres_MP_struct p_MP;
    /** Operator of the finest level, double precision. */
    operator_double_struct op_double;
    /** Operator of the finest level, single precision. */
    operator_float_struct op_float;

    /** Communication: Cartesian communicator. */
    MPI_Comm comm_cart;
    /** Group of all the processes. */
    MPI_Group global_comm_group;
    /** Send and receive requests. */
    MPI_Request sreqs[8], rreqs[8];
    /**
     * num_processes, my_rank, my_coords: process grid; two_cnfgs: hopping and clover terms read from two
     * files; tv_io_single_file: test vectors in one file; num_openmp_processes: number of OpenMP threads.
     */
    int num_processes, my_rank, my_coords[4], two_cnfgs, tv_io_single_file, num_openmp_processes;
    /**
     * String buffers: configuration file (hopping term), clover-term file, list of sources, test-vector file.
     */
    char in[STRINGLENGTH], in_clov[STRINGLENGTH], source_list[STRINGLENGTH], tv_io_file_name[STRINGLENGTH];
    /**
     * Geometry and method parameters: number of levels, lattices and blocks per level, iterations per level,
     * method, odd-even, boundary conditions, right-hand side, interpolation, number of test vectors per
     * level, K-cycle, mixed precision, restarts and iterations of the outer and coarsest-level solvers.
     */
    int num_levels, num_desired_levels, process_grid[4], in_format,
        **global_lattice, **local_lattice, **block_lattice,
        *post_smooth_iter, *block_iter, *setup_iter, *ncycle,
        method, odd_even, anti_pbc, rhs, propagator_coords[4],
        interpolation, randomize, *num_eig_vect, num_coarse_eig_vect, kcycle, mixed_precision,
        restart, max_restart, kcycle_restart, kcycle_max_restart, coarse_iter, coarse_restart;
    /**
     * Tolerances of the outer solver, the coarsest level and the K-cycle; clover coefficient csw; rho;
     * relaxation factors per level.
     */
    double tol, coarse_tol, kcycle_tol, csw, rho, *relax_fac;

    /**
     * Profiling, analysis, output: coarsest-level and outer iteration counts, output level, configuration
     * changed, setup done, setup phase running.
     */
    int coarse_iter_count, iter_count, iterator, print, conf_flag, setup_flag, in_setup;
    /**
     * Times, current and maximum memory (MB), plaquettes, final residual norm, masses of the setup and of the
     * solve, BiCGStab tolerance.
     */
    double coarse_time, prec_time, *output_table[8], cur_storage, max_storage, total_time,
        plaq_hopp, plaq_clov, norm_res, plaq, setup_m0, solve_m0, bicgstab_tol;

#ifdef CUDA_OPT
    /** Current and maximum GPU memory (MB). */
    double cur_gpu_storage, max_gpu_storage;

    /** Some CUDA-specific values: warp size. */
    int warp_size;
    /** Number of GPUs of the node. */
    int num_devices;
    /** GPU of this process. */
    int device_id;

    /** CUDA threads per block, per level (kernels of type 1). */
    int *CUDA_threads_per_CUDA_block_type1;
    /** CUDA threads per lattice site, per level (kernels of type 1). */
    int *CUDA_threads_per_lattice_site_type1;
    /** CUDA threads per block, per level (kernels of type 2). */
    int *CUDA_threads_per_CUDA_block_type2;
    /** CUDA threads per lattice site, per level (kernels of type 2). */
    int *CUDA_threads_per_lattice_site_type2;

    /**
     * With -DCUDA_HALF_OPERATORS the fine-level operators are applied from their half-precision copies only
     * inside the depth-0 smoother (cuda_half_smoother, set in cuda_solve_oddeven_PRECISION) during the solve
     * phase (cuda_half_solve, set in solve()), so the setup is unchanged.
     */
    int cuda_half_solve, cuda_half_smoother;
    /**
     * With -DCUDA_HALF_COARSE_OPERATORS the same for the couplings of the coarse levels on the GPU: half-
     * precision copies only inside the coarse odd-even smoother (cuda_half_coarse_smoother, set in
     * cuda_coarse_solve_odd_even_PRECISION) during the solve phase (cuda_half_solve).
     */
    int cuda_half_coarse_smoother;
#endif
    /**
     * With -DHALF_COARSE_OPERATORS the odd-even smoother of the coarse levels and the odd-even coarsest-level
     * solver on the CPU read half-precision copies of their couplings, during the solve phase only (set in
     * solve(), see coarse_oddeven_generic.c).
     */
    int coarse_half_solve;

    /** Index functions for external usage (layout of the configuration and of the vectors of the caller). */
    int (*conf_index_fct)(), (*vector_index_fct)();
    /** _EVEN or _ODD for every local site. */
    int *odd_even_table;

    /** bc: 0 Dirichlet, 1 periodic, 2 anti-periodic. */
    int bc;

    /** Gamma matrices and the shift of the gamma5 D formulation. */
    complex_double **gamma, g5D_shift;
    /** Variable table of the parameter scans. */
    var_table vt;

    /** 1 during the solve. */
    int on_solve;
    /** Number of threads (cores). */
    int nr_threads;

    /** Parameters of the library interface. */
    struct dd_alpha_amg_parameters amg_params;
    /** Setup status of the library interface. */
    struct dd_alpha_amg_setup_status mg_setup_status;
    /** Mass of the next solve (library interface). */
    double mass_for_next_solve;

#ifdef CUDA_OPT
    /** 1 while the odd-even neighbor table is copied to the GPU. */
    int oddeven_copy_nt_2_gpu;
#endif

#ifdef TM_COARSEST
    /** Twisted mass on the coarsest level. */
    double mu_coarsest;
#endif

#ifdef GCRODR
    /** Dimension of the recycled subspace of GCRO-DR (current, setup, solve). */
    int gcrodr_k, gcrodr_k_setup, gcrodr_k_solve;
    /** Solve iterations between updates of the recycled subspace. */
    int gcrodr_upd_itrs_solve;
    /** Setup iterations between updates of the recycled subspace. */
    int gcrodr_upd_itrs_setup;
    /** 1 if GCRO-DR is called during the setup. */
    int gcrodr_calling_from_setup;
#endif

#ifdef POLYPREC
    /** Degree of the polynomial preconditioner (current, setup, solve). */
    int polyprec_d, polyprec_d_setup, polyprec_d_solve;
#endif

//#ifdef BLOCK_JACOBI
#if 0
    int local_polyprec_d;
#endif

//#ifdef BLOCK_JACOBI
#if 0
    double bj_time;
#endif
#ifdef GCRODR
    /** Times of the parts of GCRO-DR. */
    double gcrodr_LSP_time, gcrodr_buildAB_time, gcrodr_buildCU_time;
#endif

#ifdef RICHARDSON_SMOOTHER
    /** Richardson smoother: block power iterations for the step lengths, steps per sweep. */
    int smoother_richardson_BPI_iters, richardson_sub_degree;
    /** Scaling of the Richardson step lengths. */
    double richardson_factor;
#endif

    /** Time in the coarsest-level solver. */
    double coarsest_time;
    /** Time in the operator application of the coarsest level. */
    double matmul_time;

    /** Sum of the coarsest-level iterations (for avg_crst). */
    double avg_b1;
    /** Number of coarsest-level solves (for avg_crst). */
    double avg_b2;
    /** Average number of coarsest-level iterations. */
    double avg_crst;
} global_struct;

extern global_struct g;

#endif // GLOBAL_STRUCT_H
