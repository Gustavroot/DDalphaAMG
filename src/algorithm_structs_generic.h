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

typedef struct
{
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
    cuda_vector_PRECISION prpT_gpu, prpZ_gpu, prpY_gpu, prpX_gpu;
    cuda_vector_PRECISION prnT_gpu, prnZ_gpu, prnY_gpu, prnX_gpu;

    cuda_vector_PRECISION buffer_gpu[2];

    /** \see neighbor_table */
    int * neighbor_table_gpu;

    // odd-even operator of a coarse level (depth > 0) on the GPU, see gpu/cuda_coarse_oddeven_generic.cu:
    // copies of D_vectorized, D_transformed_vectorized and clover_vectorized (same layout),
    // of the first 5*num_inner_lattice_sites entries of neighbor_table and backward_neighbor_table,
    // and two vectors (with ghost sites) for the copies of the input and output of the host vectors
    OPERATOR_TYPE_PRECISION *D_vectorized_gpu, *D_transformed_vectorized_gpu, *clover_vectorized_gpu;
    // half-precision copies of the three (__half, void* because this header is also compiled as C)
    // with one scale per n x n matrix (-DCUDA_HALF_COARSE_OPERATORS, coarse odd-even smoother in the
    // solve phase), and 1 if they match the current float couplings
    void *coarse_half_D_gpu, *coarse_half_Dt_gpu, *coarse_half_clover_gpu;
    float *coarse_half_D_scale_gpu, *coarse_half_Dt_scale_gpu, *coarse_half_clover_scale_gpu;
    int coarse_half_valid;
    int *neighbor_fw_gpu, *neighbor_bw_gpu;
    cuda_vector_PRECISION coarse_in_gpu, coarse_out_gpu;
    // GMRES of the odd-even smoother of a coarse level on the GPU: basis (gmres_V_cols columns of
    // l->vector_size entries), right-hand side, solution, residual and small vector
    cuda_vector_PRECISION gmres_V_gpu, gmres_b_gpu, gmres_x_gpu, gmres_r_gpu, gmres_h_gpu;
    int gmres_V_cols;
    // -DCUDA_HALF_COARSE_OPERATORS: half-precision copy of the basis (gmres_V_cols columns of l->vector_size
    // __half2, single precision only) and partial sums of the inner products (gmres_part_cols x 64)
    void *gmres_Vh_gpu;
    cuda_vector_PRECISION gmres_part_gpu;
#endif
    // -DHALF_COARSE_OPERATORS: half-precision copies (_Float16, void* because this header is also compiled
    // as C++) of D_vectorized, D_transformed_vectorized and clover_vectorized of the odd-even operator of a
    // coarse level, with one scale per n x n matrix; valid = they match the float couplings, active = the
    // odd-even smoother (or coarsest-level solver) of this level is running in the solve phase
    // (see coarse_oddeven_generic.c)
    void *cpu_half_D, *cpu_half_Dt, *cpu_half_clover;
    float *cpu_half_D_scale, *cpu_half_Dt_scale, *cpu_half_clover_scale;
    int cpu_half_valid, cpu_half_active;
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
    complex_PRECISION shift;
    vector_PRECISION *buffer, prnT, prnZ, prnY, prnX, prpT, prpZ, prpY, prpX;
    comm_PRECISION_struct c;
#ifdef CUDA_OPT
    cuda_comm_PRECISION_struct cuda_c;
#endif
    OPERATOR_TYPE_PRECISION *D_vectorized;
    OPERATOR_TYPE_PRECISION *D_transformed_vectorized;
    OPERATOR_TYPE_PRECISION *clover_vectorized;
    OPERATOR_TYPE_PRECISION *oe_clover_vectorized;
} operator_PRECISION_struct;

struct level_struct;
struct Thread;

#if defined(POLYPREC) || defined(GCRODR)
  typedef struct
  {
    int N, nrhs, lda, ldb, info;

    int *ipiv;
    vector_PRECISION x, b;
    complex_PRECISION *Hcc;  

    void (*dirctslvr_PRECISION)();

  } dirctslvr_PRECISION_struct;
#endif

#if defined(GCRODR) || defined(POLYPREC)
  // this is both eigensolver and generalized eigensolver
  typedef struct {
    char jobvl, jobvr;

    int N, lda, ldb, ldvl, ldvr, info, qr_m, qr_n, qr_lda, qr_k;

    int *ordr_idxs;

    complex_PRECISION *ordr_keyscpy, *qr_tau;
    vector_PRECISION vl, vr, w, beta, A, B;

    complex_PRECISION **qr_QR, **qr_Q, **qr_R, **qr_Rinv;
    complex_PRECISION **Hc;

    void (*eigslvr_PRECISION)();
    void (*gen_eigslvr_PRECISION)();
  } eigslvr_PRECISION_struct;
#endif

#ifdef GCRODR
  typedef struct {
    int i, k, CU_usable, syst_size, finish, orth_against_Ck, update_CU, recompute_DPCk_poly, recompute_DPCk_plain, upd_ctr;

    PRECISION b_norm, norm_r0;

    vector_PRECISION *Pk, *C, *Cc, *U, *Yk, *hatZ, *hatW;
//#ifdef BLOCK_JACOBI
#if 0
    vector_PRECISION r_aux;
#endif
    // Gc is used to copy G
    complex_PRECISION *lsp_x, *lsp_diag_G, **lsp_H;
    complex_PRECISION **gev_A, **gev_B, **Bbuff, **QR, **Q, **R, **Rinv, **ort_B, **G, **Gc;

    eigslvr_PRECISION_struct eigslvr;

#if defined(SINGLE_ALLREDUCE_ARNOLDI) && defined(PIPELINED_ARNOLDI)
    vector_PRECISION *PC, *DPC;
#endif
  } gcrodr_PRECISION_struct;
#endif

#ifdef POLYPREC
  typedef struct
  {
    int update_lejas;
    int d_poly;
    int syst_size;
      
    complex_PRECISION **Hc;
    complex_PRECISION *Hcc;
    complex_PRECISION **L;
    complex_PRECISION *col_prods;
    vector_PRECISION h_ritz;
    vector_PRECISION lejas;
    vector_PRECISION random_rhs;
    vector_PRECISION accum_prod, product, temp, xtmp;

    void (*preconditioner)();
    void (*preconditioner_bare)();

    eigslvr_PRECISION_struct eigslvr;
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

typedef struct
{
    vector_PRECISION x, b, r, w, *V, *Z;
#ifdef CUDA_OPT
    int gpu_syst_size;

    // <streams> are objects that live on the CPU, and help the CPU to
    // control the GPU kernels ordering
    cudaStream_t *streams;

    vector_PRECISION xtmp;

    cuda_vector_PRECISION b_gpu, b_componentwise_gpu, x_gpu,
                          x_componentwise_gpu, w_componentwise_gpu,
                          r_componentwise_gpu, *V_componentwise_gpu;
    // -DCUDA_HALF_OPERATORS: Arnoldi basis of the depth-0 GPU smoother in half precision,
    // restart_length+1 vectors of gpu_syst_size __half2 in one allocation (gpu/cuda_linalg_generic.cu)
    void *Vh_gpu;
#endif
    // -DHALF_COARSE_OPERATORS: half-precision copy (_Float16, void* because this header is also compiled as
    // C++) of the Arnoldi basis of the CPU GMRES of the coarse levels, restart_length+1 vectors of cpu_Vh_len
    // complex entries, allocated at the first use (see linsolve_generic.c)
    void *cpu_Vh;
    long int cpu_Vh_len;
    complex_PRECISION **H, *y, *gamma, *c, *s, shift;
    config_PRECISION *D, *clover;
    operator_PRECISION_struct *op;
    PRECISION tol;
    int num_restart, restart_length, timing, print, kind,
        initial_guess_zero, layout, v_start, v_end, total_storage;
    // w, V, Z and r of the outer FGMRES when allocated on first CPU use (see fgmres_PRECISION_basis_alloc)
    vector_PRECISION basis;
    long int basis_vl;
    int basis_k;
    void (*preconditioner)();
    void (*eval_operator)(vector_PRECISION eta, vector_PRECISION phi, operator_PRECISION_struct *op,
                          struct level_struct *l, struct Thread *threading);
#ifdef GCR_SMOOTHER
    int use_gcr;
#endif

    complex_PRECISION *gcr_buffer_dotprods;
    complex_PRECISION *gcr_betas_dotprods;

#ifdef RICHARDSON_SMOOTHER
    int use_richardson,richardson_update_omega,richardson_sub_degree;
    PRECISION *omega;
    double richardson_factor;
#endif

#ifdef GCRODR
    gcrodr_PRECISION_struct gcrodr_PRECISION;
    int was_there_stagnation;
    vector_PRECISION rhs_bk;
#endif
#ifdef POLYPREC
    polyprec_PRECISION_struct polyprec_PRECISION;
#endif
//#ifdef BLOCK_JACOBI
#if 0
    block_jacobi_PRECISION_struct block_jacobi_PRECISION;
#endif
#if defined(SINGLE_ALLREDUCE_ARNOLDI) && defined(PIPELINED_ARNOLDI)
    int syst_size;
    vector_PRECISION *Va, *Za;
#endif

#ifdef CUDA_OPT
  int gpu_dotprods_memsize;
  vector_PRECISION *gpu_dotprods_partial_sums;
  cuda_vector_PRECISION *gpu_dotprods_dev_partial_sums;
  vector_PRECISION gpu_dotprods_global_sums;
#endif
} gmres_PRECISION_struct;

typedef struct
{
    operator_PRECISION_struct op;
    vector_PRECISION buf1, buf2, buf3, buf4, buf5, bbuf1, bbuf2, bbuf3, oe_bbuf[6];
    vector_PRECISION oe_buf[4];
    vector_PRECISION local_minres_buffer[3];
    int block_oe_offset, *index[4], dir_length[4], num_blocks, num_colors,
        dir_length_even[4], dir_length_odd[4], *oe_index[4],
        num_block_even_sites, num_block_odd_sites, num_aggregates,
        block_vector_size, num_block_sites, block_boundary_length[9],
        **block_list, *block_list_length;
    block_struct *block;
#ifdef CUDA_OPT
    // <streams> are objects that live on the CPU, and help the CPU to
    // control the GPU kernels ordering
    cudaStream_t *streams;
    int nr_streams;
    // the elements of this struct will be accessed from the CPU, but their content
    // are pointers pointing to GPU-data
    cuda_schwarz_PRECISION_struct cu_s;
    // there's a good reason for having two of these:
    //		s_on_gpu_cpubuff: this one lives (always) on the CPU, and it's created
    //				  to then be copied to the GPU
    //		s_on_gpu:         this one will point to data on the GPU, corresponding
    //				  to a copy of s_on_gpu_cpubuff
    schwarz_PRECISION_struct_on_gpu s_on_gpu_cpubuff;
    schwarz_PRECISION_struct_on_gpu *s_on_gpu;
    int tot_num_boundary_work;
    int num_boundary_sites[8];
    int *nr_DD_blocks_in_comms, *nr_DD_blocks_notin_comms;
    int **DD_blocks_in_comms, **DD_blocks_notin_comms;
    int *nr_DD_blocks;
    int **DD_blocks;
    int nr_thrDD_blocks_notin_comms_[2], nr_thrDD_blocks_in_comms_[2], DD_thr_offset_notin_comms_[2], DD_thr_offset_in_comms_[2];
#endif
} schwarz_PRECISION_struct;

typedef struct
{
    int num_agg, *agg_index[4], agg_length[4], *agg_boundary_index[4],
        *agg_boundary_neighbor[4], agg_boundary_length[4], num_bootstrap_vect;
    vector_PRECISION *test_vector, *interpolation, *bootstrap_vector, tmp;
    complex_PRECISION *op, *eigenvalues, *bootstrap_eigenvalues;
#ifdef CUDA_OPT
    cuda_vector_PRECISION op_gpu, phi_gpu, phi_c_gpu; // device buffers for restriction
    // depth 0: the input of the last restriction (eta_gpu) and the result of the last
    // interpolation (phi_gpu) stay on the GPU for the smoother; *_gpu_host is the host vector
    // whose copy they hold (NULL: none). oe_perm_gpu: block site -> odd-even site.
    cuda_vector_PRECISION eta_gpu;
    vector_PRECISION phi_gpu_host, eta_gpu_host;
    int *oe_perm_gpu;
    // outer FGMRES on the GPU: eta_preloaded_host is the host vector whose values the caller has
    // already written into eta_gpu (the restriction then does not copy it); eta_host_stale is the
    // host vector whose current values are only in eta_gpu (NULL: none)
    vector_PRECISION eta_preloaded_host, eta_host_stale;
    // outer FGMRES on the GPU: with keep_phi_on_gpu set, the depth-0 smoother on the GPU leaves its
    // result in phi_gpu and does not copy it to the host; phi_result_host is then that host vector
    int keep_phi_on_gpu;
    vector_PRECISION phi_result_host;
    // outer FGMRES on the GPU: with defer_phi_copy set, the next interpolation (phi = P phi_c) leaves
    // its result only in phi_gpu; phi_host_stale is then the host vector that is not up to date
    int defer_phi_copy;
    vector_PRECISION phi_host_stale;
#endif
#ifdef HALF_TEST_VECTORS
    // -DHALF_TEST_VECTORS: between setups the test vectors (and the interpolation vectors, when they are
    // allocated) are kept only in half precision (_Float16, value = scale * stored value, one scale per
    // chunk of TV_HALF_CHUNK complex entries); test_vector[0] (interpolation[0]) is NULL meanwhile
    void *tv_half, *ip_half;
    float *tv_half_scale, *ip_half_scale;
#endif
} interpolation_PRECISION_struct;

#endif // ALGORITHM_STRUCTS_PRECISION_H
