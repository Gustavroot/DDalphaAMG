/**
 * @file
 * Declarations of the ghost-site exchange of GPU vectors (gpu/cuda_ghost_generic.cu).
 */
#ifndef CUDA_GHOST_PRECISION_H
#define CUDA_GHOST_PRECISION_H

#include "cuda_communication_PRECISION.h"
#include "level_struct.h"

void cuda_ghost_alloc_PRECISION( int buffer_size, cuda_comm_PRECISION_struct *c, level_struct *l );
void cuda_ghost_free_PRECISION( cuda_comm_PRECISION_struct *c, level_struct *l );
void cuda_ghost_sendrecv_init_PRECISION( int type, cuda_comm_PRECISION_struct *c, level_struct *l );
void cuda_ghost_sendrecv_PRECISION( cuda_vector_PRECISION phi, int mu, int dir, cuda_comm_PRECISION_struct *c,
                                    int amount, level_struct *l );
void cuda_ghost_wait_PRECISION( cuda_vector_PRECISION phi, int mu, int dir, cuda_comm_PRECISION_struct *c, int amount,
                                level_struct *l );
// same with an explicit number of cu_cmplx_PRECISION per site (instead of c->offset)
void cuda_ghost_pack_PRECISION( cuda_vector_PRECISION phi, int mu, cuda_comm_PRECISION_struct *c, int amount,
                                level_struct *l );
void cuda_ghost_sendrecv_packed_PRECISION( cuda_vector_PRECISION phi, int mu, cuda_comm_PRECISION_struct *c, int amount,
                                           level_struct *l );
// cuda_ghost_pack_PRECISION for the four directions with one kernel
void cuda_ghost_pack_dirs_PRECISION( cuda_vector_PRECISION phi, cuda_comm_PRECISION_struct *c, int amount,
                                     level_struct *l );
void cuda_ghost_sendrecv_offset_PRECISION( cuda_vector_PRECISION phi, int mu, int dir, cuda_comm_PRECISION_struct *c,
                                           int amount, level_struct *l, int offset );
void cuda_ghost_wait_offset_PRECISION( cuda_vector_PRECISION phi, int mu, int dir, cuda_comm_PRECISION_struct *c,
                                       int amount, level_struct *l, int offset );

// cuda_schwarz_generic.c is a C file an needs C-compatible linking.
#ifdef __cplusplus
extern "C" {
#endif
void cuda_ghost_update_PRECISION( cuda_vector_PRECISION phi, int mu, int dir, comm_PRECISION_struct *c,
                                  level_struct *l );
void cuda_ghost_update_wait_PRECISION( cuda_vector_PRECISION phi, int mu, int dir, comm_PRECISION_struct *c,
                                       level_struct *l );
#ifdef __cplusplus
}
#endif

#endif // CUDA_GHOST_PRECISION_H
