/**
 * \file algorithm_structs_generic.h
 * 
 * \brief Contains structs related to various methods applied throughout the application.
 */

#ifndef ALGORITHM_STRUCTS_PRECISION_H
#define ALGORITHM_STRUCTS_PRECISION_H

#ifdef CUDA_OPT
#include <cuda_runtime.h>
#include "gpu/cuda_vectors_PRECISION.h"
#include "gpu/cuda_algorithm_structs_PRECISION.h"
#include "gpu/cuda_communication_PRECISION.h"
#endif

#include "block_struct.h"
#include "complex_types_PRECISION.h"
#include "communication_PRECISION.h"
#include "vectorization_control.h"

/**
 * Operator of a level: couplings, odd-even data, index tables, buffers and communication (CPU, and GPU copies
 * with -DCUDA_OPT).
 */
typedef struct
{
    /**
     * D: neighbor couplings (links); clover: self couplings; oe_clover: self couplings in the odd-even layout
     * (factorized odd blocks); clover_oo_copy: copy of the odd-odd self couplings (finest level, odd-even).
     */
    config_PRECISION D, clover, oe_clover, clover_oo_copy;
#ifdef CUDA_OPT
    cuda_config_PRECISION
        /** Self coupling coefficients on the GPU. */
        clover_gpu,
        clover_gpu_oo_copy,
        /** Self coupling coefficients in componentwise ordering on the GPU.*/
        clover_componentwise_gpu, clover_componentwise_gpu_oo_copy,
        /** Neighbor coupling coefficients on the GPU. */
        D_gpu;
    /** Neighbor coupling coefficients in componentwise ordering on the GPU.
     * 
     *  This is an array of four pointers to the coefficients in each direction.
     *  Indices are T, Z, Y and X.
     */
    cu_cmplx_PRECISION * Ds_componentwise_gpu[4];
    /** Half-precision copies (__half2, one scale per array) of Ds_componentwise_gpu and
     *  clover_componentwise_gpu, used in the solve phase with -DCUDA_HALF_OPERATORS
     *  (see cuda_half_ops_generic.h). void* because this header is also compiled as C. */
    void *Ds_half_gpu[4], *clover_half_gpu;
    float Ds_half_scale[4], clover_half_scale;
    /** 1 if the half-precision copies match the current float arrays. */
    int half_valid;

    // Local vectors to apply the operator w = w + Dx on the GPU.
    cuda_vector_PRECISION
        /** x in D x = w for the iterative solution.
         * 
         *  Vector is used for a copy of x in componentwise ordering.
         */
        x_componentwise_gpu,
        /** w in D x = w for the iterative solution.
         * 
         *  Vector is used for a copy of w in componentwise ordering.
         */
        w_componentwise_gpu,
        /** Temporary buffer used to store intermediate results. */
        pbuf_gpu;
    /** Projection buffers of the hopping terms on the GPU (positive directions). */
    cuda_vector_PRECISION prpT_gpu, prpZ_gpu, prpY_gpu, prpX_gpu;
    /** Projection buffers of the hopping terms on the GPU (negative directions). */
    cuda_vector_PRECISION prnT_gpu, prnZ_gpu, prnY_gpu, prnX_gpu;

    /** Work vectors on the GPU. */
    cuda_vector_PRECISION buffer_gpu[2];

    /** \see neighbor_table */
    int * neighbor_table_gpu;

    /**
     * Odd-even operator of a coarse level (depth > 0) on the GPU, see gpu/cuda_coarse_oddeven_generic.cu:
     * copies of D_vectorized, D_transformed_vectorized and clover_vectorized (same layout).
     */
    OPERATOR_TYPE_PRECISION *D_vectorized_gpu, *D_transformed_vectorized_gpu, *clover_vectorized_gpu;
    /**
     * Half-precision copies of the three (__half, void* because this header is also compiled as C) with one
     * scale per n x n matrix (-DCUDA_HALF_COARSE_OPERATORS, coarse odd-even smoother in the solve phase).
     */
    void *coarse_half_D_gpu, *coarse_half_Dt_gpu, *coarse_half_clover_gpu;
    /** Scales of the half-precision copies, one per n x n matrix. */
    float *coarse_half_D_scale_gpu, *coarse_half_Dt_scale_gpu, *coarse_half_clover_scale_gpu;
    /** 1 if the half-precision copies match the current float couplings. */
    int coarse_half_valid;
    /**
     * Copies of the first 5*num_inner_lattice_sites entries of neighbor_table and backward_neighbor_table.
     */
    int *neighbor_fw_gpu, *neighbor_bw_gpu;
    /** Two vectors (with ghost sites) for the copies of the input and output of the host vectors. */
    cuda_vector_PRECISION coarse_in_gpu, coarse_out_gpu;
    /**
     * GMRES of the odd-even smoother of a coarse level on the GPU: basis (gmres_V_cols columns of
     * l->vector_size entries), right-hand side, solution, residual and small vector.
     */
    cuda_vector_PRECISION gmres_V_gpu, gmres_b_gpu, gmres_x_gpu, gmres_r_gpu, gmres_h_gpu;
    /** Number of columns of gmres_V_gpu. */
    int gmres_V_cols;
    /**
     * -DCUDA_HALF_COARSE_OPERATORS: half-precision copy of the basis (gmres_V_cols columns of l->vector_size
     * __half2, single precision only).
     */
    void *gmres_Vh_gpu;
    /** Partial sums of the inner products (gmres_part_cols x 64). */
    cuda_vector_PRECISION gmres_part_gpu;
#endif
    /**
     * -DHALF_COARSE_OPERATORS: half-precision copies (_Float16, void* because this header is also compiled as
     * C++) of D_vectorized, D_transformed_vectorized and clover_vectorized of the odd-even operator of a
     * coarse level, with one scale per n x n matrix (see coarse_oddeven_generic.c).
     */
    void *cpu_half_D, *cpu_half_Dt, *cpu_half_clover;
    /** Scales of the half-precision copies, one per n x n matrix. */
    float *cpu_half_D_scale, *cpu_half_Dt_scale, *cpu_half_clover_scale;
    /**
     * valid: the half-precision copies match the float couplings; active: the odd-even smoother (or coarsest-
     * level solver) of this level is running in the solve phase.
     */
    int cpu_half_valid, cpu_half_active;
    /**
     * oe_offset: parity offset of the local lattice (global parity of the first site); num_even_sites,
     * num_odd_sites: number of even and odd sites; index_table: lexicographic index -> site index;
     * translation_table: site index -> layout index; table_dim, table_mod_dim: dimensions of the index
     * tables; backward_neighbor_table: neighbors in the negative directions.
     */
    int oe_offset, self_coupling, num_even_sites, num_odd_sites,
        *index_table,
        /**
         * \brief Gives the indices of neighboring lattice sites in each dimension.
         * 
         * *Disclaimer*: This documentation is from Tilmann Matthaei and added way after this was
         * initially introduced. So this might be slightly incorrect or not in the spirit of the
         * original author.
         * 
         * The neighbor_table looks something like this: 512, 64, 8, 1, 513, 65, 9, 2...
         * It gives the indices of the neighboring lattice sites in groups of 4. E.g. in the above
         * example the lattice site with index 0 has neighbors:
         * 
         * T: 512, Z: 64, Y: 8, X: 1
         * 
         * That is followed by the neighbors of the lattice site with index 1 in all 4 directions.
         */
        *neighbor_table, *translation_table, table_dim[4],
        *backward_neighbor_table,
        table_mod_dim[4];
    /** Diagonal shift (mass term) of the operator. */
    complex_PRECISION shift;
    /**
     * buffer: work vectors; prn*, prp*: projection buffers of the hopping terms (negative and positive
     * directions), communicated to the neighbors.
     */
    vector_PRECISION *buffer, prnT, prnZ, prnY, prnX, prpT, prpZ, prpY, prpX;
    /** Ghost-cell communication of the level. */
    comm_PRECISION_struct c;
#ifdef CUDA_OPT
    /** Ghost-cell communication of the GPU vectors. */
    cuda_comm_PRECISION_struct cuda_c;
#endif
    /** Neighbor couplings in the vectorized layout (column major, padded columns). */
    OPERATOR_TYPE_PRECISION *D_vectorized;
    /**
     * Neighbor couplings in the transformed vectorized layout (for the hopping from the negative directions).
     */
    OPERATOR_TYPE_PRECISION *D_transformed_vectorized;
    /** Self couplings in the vectorized layout (full matrices). */
    OPERATOR_TYPE_PRECISION *clover_vectorized;
    /** Odd-even self couplings in the vectorized layout. */
    OPERATOR_TYPE_PRECISION *oe_clover_vectorized;
} operator_PRECISION_struct;

struct level_struct;
struct Thread;

#if defined(POLYPREC) || defined(GCRODR)
  /** LAPACK direct solver of a small dense system. */
  typedef struct
  {
    /** LAPACK parameters: size, number of right-hand sides, leading dimensions, return code. */
    int N, nrhs, lda, ldb, info;

    /** Pivots of the LU decomposition. */
    int *ipiv;
    /** Solution and right-hand side. */
    vector_PRECISION x, b;
    /** Matrix of the system (column major). */
    complex_PRECISION *Hcc;  

    /** LAPACK direct solver. */
    void (*dirctslvr_PRECISION)();

  } dirctslvr_PRECISION_struct;
#endif

#if defined(GCRODR) || defined(POLYPREC)
  /** This is both eigensolver and generalized eigensolver (LAPACK wrappers and work data). */
  typedef struct {
    /** LAPACK: compute the left / right eigenvectors. */
    char jobvl, jobvr;

    /** LAPACK parameters of the eigensolvers and of the QR factorization. */
    int N, lda, ldb, ldvl, ldvr, info, qr_m, qr_n, qr_lda, qr_k;

    /** Indices of the eigenvalues in increasing order. */
    int *ordr_idxs;

    /** ordr_keyscpy: copy of the sort keys; qr_tau: Householder factors of the QR factorization. */
    complex_PRECISION *ordr_keyscpy, *qr_tau;
    /**
     * Left and right eigenvectors, eigenvalues (w / beta for the generalized problem) and the matrices A, B.
     */
    vector_PRECISION vl, vr, w, beta, A, B;

    /** QR factorization: packed QR, Q, R and R^-1. */
    complex_PRECISION **qr_QR, **qr_Q, **qr_R, **qr_Rinv;
    /** Copy of the Hessenberg matrix. */
    complex_PRECISION **Hc;

    /** LAPACK eigensolver. */
    void (*eigslvr_PRECISION)();
    /** LAPACK generalized eigensolver. */
    void (*gen_eigslvr_PRECISION)();
  } eigslvr_PRECISION_struct;
#endif

#ifdef GCRODR
  /** GCRO-DR (flexible GMRES with deflated restarting and subspace recycling) of the coarsest level. */
  typedef struct {
    /**
     * k: dimension of the recycled subspace; CU_usable: C and U available from a previous solve; syst_size:
     * size of the system; update_CU: recompute the recycled subspace; upd_ctr: counter of the updates; the
     * remaining fields are flags of the pipelined variants.
     */
    int i, k, CU_usable, syst_size, finish, orth_against_Ck, update_CU, recompute_DPCk_poly, recompute_DPCk_plain, upd_ctr;

    /** Norms of the right-hand side and of the initial residual. */
    PRECISION b_norm, norm_r0;

    /**
     * Recycled subspace U (with C = A U orthonormal) and work vectors of its construction from the harmonic
     * Ritz vectors.
     */
    vector_PRECISION *Pk, *C, *Cc, *U, *Yk, *hatZ, *hatW;
//#ifdef BLOCK_JACOBI
#if 0
    vector_PRECISION r_aux;
#endif
    /** Small least-squares problem: solution, diagonal of G and Hessenberg matrix. */
    complex_PRECISION *lsp_x, *lsp_diag_G, **lsp_H;
    /**
     * Matrices of the generalized eigenvalue problem (harmonic Ritz vectors), QR factorization and G (Gc is
     * used to copy G).
     */
    complex_PRECISION **gev_A, **gev_B, **Bbuff, **QR, **Q, **R, **Rinv, **ort_B, **G, **Gc;

    /** Eigensolver. */
    eigslvr_PRECISION_struct eigslvr;

#if defined(SINGLE_ALLREDUCE_ARNOLDI) && defined(PIPELINED_ARNOLDI)
    /** P C and D P C of the pipelined Arnoldi. */
    vector_PRECISION *PC, *DPC;
#endif
  } gcrodr_PRECISION_struct;
#endif

#ifdef POLYPREC
  /** Polynomial preconditioner: Leja points of the harmonic Ritz values and work data. */
  typedef struct
  {
    /** 1: recompute the Leja points at the next opportunity. */
    int update_lejas;
    /** Degree of the polynomial preconditioner (+1). */
    int d_poly;
    /** Size of the system. */
    int syst_size;
      
    /** Hessenberg matrix of the Arnoldi process used to build the polynomial. */
    complex_PRECISION **Hc;
    /** Copy of the Hessenberg matrix (column major) for LAPACK. */
    complex_PRECISION *Hcc;
    /** Work matrix of the Leja ordering. */
    complex_PRECISION **L;
    /** Column products of the Leja ordering. */
    complex_PRECISION *col_prods;
    /** Harmonic Ritz values. */
    vector_PRECISION h_ritz;
    /** Harmonic Ritz values in Leja order (roots of the polynomial). */
    vector_PRECISION lejas;
    /** Random right-hand side of the Arnoldi process. */
    vector_PRECISION random_rhs;
    /** Work vectors of the application of the polynomial. */
    vector_PRECISION accum_prod, product, temp, xtmp;

    /** Preconditioner (the polynomial, applied after preconditioner_bare). */
    void (*preconditioner)();
    /** Preconditioner without the polynomial. */
    void (*preconditioner_bare)();

    /** Eigensolver (harmonic Ritz values). */
    eigslvr_PRECISION_struct eigslvr;
    /** Direct solver (harmonic Ritz values). */
    dirctslvr_PRECISION_struct dirctslvr;
  } polyprec_PRECISION_struct;
#endif

//#ifdef BLOCK_JACOBI
#if 0
  typedef struct {
    vector_PRECISION x, b, r, w, *V, *Z;
    complex_PRECISION **H, *y, *gamma, *c, *s;
    config_PRECISION *D, *clover;
    operator_PRECISION_struct *op;
    PRECISION tol;
    int num_restart, restart_length, timing, print, kind,
      initial_guess_zero, layout, v_start, v_end;
    long int total_storage;
    void (*eval_operator)();

    polyprec_PRECISION_struct polyprec_PRECISION;
  } local_gmres_PRECISION_struct;

  typedef struct {
    int BJ_usable, syst_size;
    vector_PRECISION b_backup;
    vector_PRECISION xtmp;
    local_gmres_PRECISION_struct local_p;

    // for direct solves
    OPERATOR_TYPE_PRECISION* bj_op_inv_vectorized;
    OPERATOR_TYPE_PRECISION* bj_op_vectorized;
    OPERATOR_TYPE_PRECISION* bj_doublet_op_inv_vectorized;
    OPERATOR_TYPE_PRECISION* bj_doublet_op_vectorized;

    //vector_PRECISION xxxtmp[4];

  } block_jacobi_PRECISION_struct;
#endif

/**
 * (F)GMRES solver structure, also used by the smoothers and the coarsest-level solver (GCRO-DR, polynomial
 * preconditioner).
 */
typedef struct
{
    /**
     * Solution, right-hand side, residual, work vector, Arnoldi basis and preconditioned vectors (flexible
     * variant).
     */
    vector_PRECISION x, b, r, w, *V, *Z;
#ifdef CUDA_OPT
    /** Size of the system on the GPU. */
    int gpu_syst_size;

    /** <streams> are objects that live on the CPU, and help the CPU to control the GPU kernels ordering. */
    cudaStream_t *streams;

    /** Host work vector (pinned memory). */
    vector_PRECISION xtmp;

    /**
     * Right-hand side, solution, work vector, residual and Arnoldi basis on the GPU (componentwise: in the
     * componentwise layout).
     */
    cuda_vector_PRECISION b_gpu, b_componentwise_gpu, x_gpu,
                          x_componentwise_gpu, w_componentwise_gpu,
                          r_componentwise_gpu, *V_componentwise_gpu;
    /**
     * -DCUDA_HALF_OPERATORS: Arnoldi basis of the depth-0 GPU smoother in half precision, restart_length+1
     * vectors of gpu_syst_size __half2 in one allocation (gpu/cuda_linalg_generic.cu).
     */
    void *Vh_gpu;
#endif
    /**
     * -DHALF_COARSE_OPERATORS: half-precision copy (_Float16, void* because this header is also compiled as
     * C++) of the Arnoldi basis of the CPU GMRES of the coarse levels, restart_length+1 vectors of cpu_Vh_len
     * complex entries, allocated at the first use (see linsolve_generic.c).
     */
    void *cpu_Vh;
    /** Length of each vector of cpu_Vh. */
    long int cpu_Vh_len;
    /**
     * Hessenberg matrix, coefficients of the solution, rotated residual norms, cosines and sines of the
     * Givens rotations, shift of the operator.
     */
    complex_PRECISION **H, *y, *gamma, *c, *s, shift;
    /** Couplings of the operator (unused by most solvers). */
    config_PRECISION *D, *clover;
    /** Operator of the solver. */
    operator_PRECISION_struct *op;
    /** Relative tolerance. */
    PRECISION tol;
    /**
     * num_restart: maximum number of restarts; restart_length: restart length; timing, print: output flags;
     * kind: _LEFT, _RIGHT or _NOTHING preconditioning; initial_guess_zero: start from zero; layout: data
     * layout; v_start, v_end: index range of the vectors; total_storage: memory in use (MB).
     */
    int num_restart, restart_length, timing, print, kind,
        initial_guess_zero, layout, v_start, v_end, total_storage;
    /**
     * w, V, Z and r of the outer FGMRES when allocated on first CPU use (see fgmres_PRECISION_basis_alloc).
     */
    vector_PRECISION basis;
    /** Length of the vectors of basis. */
    long int basis_vl;
    /** Number of vectors of basis. */
    int basis_k;
    /** Preconditioner (NULL: none). */
    void (*preconditioner)();
    /** Operator of the solver: eta = D phi. */
    void (*eval_operator)(vector_PRECISION eta, vector_PRECISION phi, operator_PRECISION_struct *op,
                          struct level_struct *l, struct Thread *threading);
#ifdef GCR_SMOOTHER
    /** 1: GCR instead of GMRES (smoother). */
    int use_gcr;
#endif

    /** Inner products of the GCR. */
    complex_PRECISION *gcr_buffer_dotprods;
    /** Coefficients of the GCR. */
    complex_PRECISION *gcr_betas_dotprods;

#ifdef RICHARDSON_SMOOTHER
    /** Richardson smoother: on/off, recompute the step lengths, number of steps per sweep. */
    int use_richardson,richardson_update_omega,richardson_sub_degree;
    /** Step lengths of the Richardson smoother. */
    PRECISION *omega;
    /** Scaling of the step lengths. */
    double richardson_factor;
#endif

#ifdef GCRODR
    /** GCRO-DR data (coarsest level). */
    gcrodr_PRECISION_struct gcrodr_PRECISION;
    /** 1 if the last coarsest-level solve stagnated. */
    int was_there_stagnation;
    /** Backup of the right-hand side. */
    vector_PRECISION rhs_bk;
#endif
#ifdef POLYPREC
    /** Polynomial preconditioner (coarsest level). */
    polyprec_PRECISION_struct polyprec_PRECISION;
#endif
//#ifdef BLOCK_JACOBI
#if 0
    block_jacobi_PRECISION_struct block_jacobi_PRECISION;
#endif
#if defined(SINGLE_ALLREDUCE_ARNOLDI) && defined(PIPELINED_ARNOLDI)
    int syst_size;
    /** Basis vectors of the pipelined Arnoldi. */
    vector_PRECISION *Va, *Za;
#endif

#ifdef CUDA_OPT
  /** Size of the buffers of the inner products on the GPU. */
  int gpu_dotprods_memsize;
  /** Partial sums of the inner products (host). */
  vector_PRECISION *gpu_dotprods_partial_sums;
  /** Partial sums of the inner products (device). */
  cuda_vector_PRECISION *gpu_dotprods_dev_partial_sums;
  /** Reduced inner products. */
  vector_PRECISION gpu_dotprods_global_sums;
#endif
} gmres_PRECISION_struct;

/** Schwarz smoother: operator in the block layout, blocks, colors, index tables and buffers. */
typedef struct
{
    /** Operator in the Schwarz layout (blocks contiguous). */
    operator_PRECISION_struct op;
    /** Work vectors of the Schwarz iterations and of the block solves. */
    vector_PRECISION buf1, buf2, buf3, buf4, buf5, bbuf1, bbuf2, bbuf3, oe_bbuf[6];
    /** Work vectors of the odd-even block solves. */
    vector_PRECISION oe_buf[4];
    /** Work vectors of the minimal residual block solver. */
    vector_PRECISION local_minres_buffer[3];
    /**
     * num_blocks: number of blocks; num_colors: number of colors; index, dir_length(_even/_odd), oe_index:
     * sites with a neighbor in the block per direction; num_block_(even/odd_)sites: sites per block;
     * num_aggregates: aggregates of the level; block_vector_size: entries per block; block_boundary_length:
     * offsets of the boundary tables per direction; block_list, block_list_length: blocks of each color.
     */
    int block_oe_offset, *index[4], dir_length[4], num_blocks, num_colors,
        dir_length_even[4], dir_length_odd[4], *oe_index[4],
        num_block_even_sites, num_block_odd_sites, num_aggregates,
        block_vector_size, num_block_sites, block_boundary_length[9],
        **block_list, *block_list_length;
    /** The blocks. */
    block_struct *block;
#ifdef CUDA_OPT
    /** CUDA streams of the GPU smoother. */
    cudaStream_t *streams;
    /** Number of CUDA streams. */
    int nr_streams;
    /**
     * The elements of this struct will be accessed from the CPU, but their content are pointers pointing to
     * GPU data.
     */
    cuda_schwarz_PRECISION_struct cu_s;
    /**
     * There is a good reason for having two of these: s_on_gpu_cpubuff always lives on the CPU and is created
     * to then be copied to the GPU; s_on_gpu points to data on the GPU, a copy of s_on_gpu_cpubuff.
     */
    schwarz_PRECISION_struct_on_gpu s_on_gpu_cpubuff;
    schwarz_PRECISION_struct_on_gpu *s_on_gpu;
    /** Total amount of boundary work of the GPU smoother. */
    int tot_num_boundary_work;
    /** Number of boundary sites per direction and orientation. */
    int num_boundary_sites[8];
    /** Number of blocks (per color) that do / do not depend on communication. */
    int *nr_DD_blocks_in_comms, *nr_DD_blocks_notin_comms;
    /** Lists of the blocks that do / do not depend on communication. */
    int **DD_blocks_in_comms, **DD_blocks_notin_comms;
    /** Number of blocks per color. */
    int *nr_DD_blocks;
    /** Blocks of each color. */
    int **DD_blocks;
    /** Number of blocks and offsets of this thread in the two lists. */
    int nr_thrDD_blocks_notin_comms_[2], nr_thrDD_blocks_in_comms_[2], DD_thr_offset_notin_comms_[2], DD_thr_offset_in_comms_[2];
#endif
} schwarz_PRECISION_struct;

/** Interpolation of a level: aggregates, test vectors, interpolation vectors and GPU buffers. */
typedef struct
{
    /**
     * num_agg: number of aggregates; agg_index, agg_length: sites of the aggregates per direction;
     * agg_boundary_index, agg_boundary_neighbor, agg_boundary_length: sites on the aggregate boundary and
     * their neighbors per direction; num_bootstrap_vect: number of bootstrap vectors.
     */
    int num_agg, *agg_index[4], agg_length[4], *agg_boundary_index[4],
        *agg_boundary_neighbor[4], agg_boundary_length[4], num_bootstrap_vect;
    /**
     * Test vectors, interpolation vectors (orthonormal on the aggregates), bootstrap vectors and a work
     * vector.
     */
    vector_PRECISION *test_vector, *interpolation, *bootstrap_vector, tmp;
    /**
     * op: interpolation operator in the vectorized layout; eigenvalue estimates of the test and bootstrap
     * vectors.
     */
    complex_PRECISION *op, *eigenvalues, *bootstrap_eigenvalues;
#ifdef CUDA_OPT
    cuda_vector_PRECISION op_gpu, phi_gpu, phi_c_gpu; // device buffers for restriction
    /**
     * Depth 0: the input of the last restriction (eta_gpu) and the result of the last interpolation (phi_gpu)
     * stay on the GPU for the smoother.
     */
    cuda_vector_PRECISION eta_gpu;
    /** Host vectors whose copies phi_gpu and eta_gpu hold (NULL: none). */
    vector_PRECISION phi_gpu_host, eta_gpu_host;
    /** Block site -> odd-even site. */
    int *oe_perm_gpu;
    /**
     * Outer FGMRES on the GPU: eta_preloaded_host is the host vector whose values the caller has already
     * written into eta_gpu (the restriction then does not copy it); eta_host_stale is the host vector whose
     * current values are only in eta_gpu (NULL: none).
     */
    vector_PRECISION eta_preloaded_host, eta_host_stale;
    /**
     * Outer FGMRES on the GPU: with keep_phi_on_gpu set, the depth-0 smoother on the GPU leaves its result in
     * phi_gpu and does not copy it to the host.
     */
    int keep_phi_on_gpu;
    /** The host vector of the result left in phi_gpu. */
    vector_PRECISION phi_result_host;
    /**
     * Outer FGMRES on the GPU: with defer_phi_copy set, the next interpolation (phi = P phi_c) leaves its
     * result only in phi_gpu.
     */
    int defer_phi_copy;
    /** The host vector that is not up to date (its values are in phi_gpu). */
    vector_PRECISION phi_host_stale;
#endif
#ifdef HALF_TEST_VECTORS
    /**
     * -DHALF_TEST_VECTORS: between setups the test vectors (and the interpolation vectors, when they are
     * allocated) are kept only in half precision (_Float16, value = scale * stored value, one scale per chunk
     * of TV_HALF_CHUNK complex entries); test_vector[0] (interpolation[0]) is NULL meanwhile.
     */
    void *tv_half, *ip_half;
    /** Scales of the half-precision copies. */
    float *tv_half_scale, *ip_half_scale;
#endif
} interpolation_PRECISION_struct;

#endif // ALGORITHM_STRUCTS_PRECISION_H
