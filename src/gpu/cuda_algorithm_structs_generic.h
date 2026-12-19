/**
 * @file
 * Data structures of the GPU Schwarz smoother (method 2): the block operator and the Schwarz data as seen
 * from the host (pointers to GPU data) and from the GPU kernels.
 */
#ifndef CUDA_ALGORITHM_STRUCTS_PRECISION_H
#define CUDA_ALGORITHM_STRUCTS_PRECISION_H
#include "block_struct.h"
#include "cuda_vectors_PRECISION.h"

/** Operator of the blocks of the GPU Schwarz smoother, as read by the kernels. */
typedef struct
{
    cu_config_PRECISION *oe_clover_vectorized; ///< clover term in the odd-even vectorized layout (odd-odd blocks inverted)
    int *neighbor_table;                       ///< neighbor table of the blocks
    cu_config_PRECISION *D;                    ///< links (9 entries per site and direction)
    cu_cmplx_PRECISION *Dgpu[16];              ///< links rearranged for the optimized hopping kernels (one array per kernel variant)
    int nr_elems_Dgpu[16];                     ///< number of entries of each Dgpu array
    cu_cmplx_PRECISION *clover_gpustorg;       ///< diagonal self coupling, 12 entries per site
    cu_cmplx_PRECISION *oe_clover_gpustorg;    ///< diagonal self coupling in odd-even ordering
} operator_PRECISION_struct_on_gpu;

// CUDA structs:
//	cuda_schwarz_PRECISION_struct:
//		the elements of this struct will be accessed from the CPU, but their content
//		are pointers pointing to GPU-data
//	schwarz_PRECISION_struct_on_gpu:
//		the elements of this struct will be accessed from within the GPU !
/** GPU part of the Schwarz structure, accessed from the host (pointers to GPU data). */
typedef struct
{
    cuda_vector_PRECISION buf1, buf2, buf3, buf4, buf5, buf6;   ///< work vectors of the smoother
    int **DD_blocks_in_comms, **DD_blocks_notin_comms, **DD_blocks; ///< per color: blocks with, without boundary communication, all (GPU)
    block_struct *block;                                     ///< blocks (GPU copy)
    cuda_vector_PRECISION local_minres_buffer[3];            ///< D r, r and the local phi of the minimal-residual block solver
} cuda_schwarz_PRECISION_struct;
/** Schwarz data as read by the GPU kernels (a copy of this structure lives in GPU memory). */
typedef struct
{
    cu_cmplx_PRECISION *oe_buf[4];            ///< odd-even work vectors of the block solver
    cu_config_PRECISION *oe_clover_vectorized; ///< clover term of the blocks (odd-even vectorized layout)
    operator_PRECISION_struct_on_gpu op;      ///< operator of the blocks
    int num_block_even_sites, num_block_odd_sites; ///< even and odd sites per block
    int block_vector_size;                    ///< entries of a vector restricted to one block
    int *oe_index[4];                         ///< per direction: block sites with a neighbor inside the block (odd-even ordering)
    int *index[4];                            ///< per direction: block sites with a neighbor inside the block
    int dir_length_even[4], dir_length_odd[4]; ///< lengths of oe_index for the even and odd sites
    int dir_length[4];                        ///< lengths of index
    int block_boundary_length[9];             ///< cumulative lengths of the boundary tables of a block (both orientations of the four directions)
    cu_cmplx_PRECISION gamma_info_vals[16];   ///< nonzero entries of the gamma matrices
    int gamma_info_coo[16];                   ///< their coordinates
    cu_cmplx_PRECISION *alphas;               ///< one minimal-residual step length per block
} schwarz_PRECISION_struct_on_gpu;

#endif // CUDA_ALGORITHM_STRUCTS_PRECISION_H
