/**
 * @file
 * GPU data of the operator structure (finest level).
 */
#include "alloc_control.h"
#include "miscellaneous.h"
#include "cuda_ghost_PRECISION.h"
#include "cuda_half_ops_PRECISION.h"

extern "C" {

#include "operator.h"

/**
 * Sets all the GPU pointers of an operator structure to NULL (fine-level data, half-precision copies,
 * coarse-level copies, communication buffers).
 *
 * @param op operator
 */
void cuda_operator_PRECISION_init( operator_PRECISION_struct *op ) {
  op->clover_gpu = NULL;
  op->clover_componentwise_gpu = NULL;
  op->D_gpu = NULL;
  for ( int mu = 0; mu < 4; mu++ ) { op->Ds_componentwise_gpu[mu] = NULL; }
  cuda_half_ops_PRECISION_init( op );
  op->x_componentwise_gpu = NULL;
  op->w_componentwise_gpu = NULL;
  op->pbuf_gpu = NULL;
  op->prpT_gpu = NULL;
  op->prpZ_gpu = NULL;
  op->prpY_gpu = NULL;
  op->prpX_gpu = NULL;
  op->prnT_gpu = NULL;
  op->prnZ_gpu = NULL;
  op->prnY_gpu = NULL;
  op->prnX_gpu = NULL;
  op->neighbor_table_gpu = NULL;
  op->buffer_gpu[0] = NULL;
  op->buffer_gpu[1] = NULL;
  op->D_vectorized_gpu = NULL;
  op->D_transformed_vectorized_gpu = NULL;
  op->clover_vectorized_gpu = NULL;
  op->coarse_half_D_gpu = NULL;
  op->coarse_half_Dt_gpu = NULL;
  op->coarse_half_clover_gpu = NULL;
  op->coarse_half_D_scale_gpu = NULL;
  op->coarse_half_Dt_scale_gpu = NULL;
  op->coarse_half_clover_scale_gpu = NULL;
  op->coarse_half_valid = 0;
  op->neighbor_fw_gpu = NULL;
  op->neighbor_bw_gpu = NULL;
  op->coarse_in_gpu = NULL;
  op->coarse_out_gpu = NULL;
  op->gmres_V_gpu = NULL;
  op->gmres_b_gpu = NULL;
  op->gmres_x_gpu = NULL;
  op->gmres_r_gpu = NULL;
  op->gmres_h_gpu = NULL;
  op->gmres_V_cols = 0;
  op->gmres_Vh_gpu = NULL;
  op->gmres_part_gpu = NULL;

  // Communication stuff
  for ( int i = 0; i < 8; i++ ) {
    op->cuda_c.boundary_table_gpu[i] = NULL;
    op->cuda_c.buffer_gpu[i] = NULL;
#ifdef GPU2GPU_COMMS_VIA_CPUS
    op->cuda_c.buffer[i] = NULL;
    op->cuda_c.buffer2[i] = NULL;
#endif
    op->cuda_c.in_use[i] = 0;
  }
  op->cuda_c.comm = 1;
}

/**
 * Only the fine-level operator g.op_double has a GPU copy: cuda_dirac_setup fills that one only, and it is
 * the one applied on the GPU (outer FGMRES, d_plus_clover_double). The other fine-level operators (e.g. the
 * single-precision operator of the Schwarz struct) were allocated on the GPU but never filled nor used: 2.1
 * GB per GPU on 64x32^3 with 2 GPUs.
 *
 * @param op operator
 * @param l level
 * @return 1 for g.op_double on the finest level, 0 otherwise
 */
static int cuda_operator_PRECISION_on_gpu( operator_PRECISION_struct *op, level_struct *l ) {
  return l->depth == 0 && (void *)op == (void *)&( g.op_double );
}

/**
 * Allocates the GPU copy of the finest-level operator g.op_double (other operators: nothing): clover term
 * and links in the componentwise layout, work vectors, neighbor table, projection buffers and communication
 * buffers.
 *
 * @param op operator
 * @param type type
 * @param l level
 */
void cuda_operator_PRECISION_alloc( operator_PRECISION_struct *op, const int type, level_struct *l ) {
  if ( !cuda_operator_PRECISION_on_gpu( op, l ) ) { return; }
  unsigned int css = clover_site_size( l->num_lattice_site_var, l->depth );
  size_t pbs = projection_buffer_size( l->num_lattice_site_var, l->num_lattice_sites );
  // clover term and links only in the componentwise layout used by the kernels; the lexicographic
  // layout of the host is staged in a temporary buffer in cuda_dirac_setup
  CUDA_MALLOC( op->clover_componentwise_gpu, cu_cmplx_PRECISION, css * l->num_inner_lattice_sites );
  CUDA_MALLOC( op->x_componentwise_gpu, cu_cmplx_PRECISION, l->inner_vector_size );
  CUDA_MALLOC( op->w_componentwise_gpu, cu_cmplx_PRECISION, l->inner_vector_size );

  for ( int mu = 0; mu < 4; mu++ ) {
    CUDA_MALLOC( op->Ds_componentwise_gpu[mu], cu_cmplx_PRECISION, 9 * l->num_inner_lattice_sites );
  };
  CUDA_MALLOC( op->neighbor_table_gpu, int, 4 * l->num_inner_lattice_sites );

  CUDA_MALLOC( op->prpT_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_MALLOC( op->prpZ_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_MALLOC( op->prpY_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_MALLOC( op->prpX_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_MALLOC( op->prnT_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_MALLOC( op->prnZ_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_MALLOC( op->prnY_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_MALLOC( op->prnX_gpu, cu_cmplx_PRECISION, pbs );


  // Communication stuff
  cuda_ghost_alloc_PRECISION( 0, &( op->cuda_c ), l );

  for ( int mu = 0; mu < 4; mu++ ) {
    int its = 1;
    for ( int nu = 0; nu < 4; nu++ ) {
      if ( mu != nu ) { its *= l->local_lattice[nu]; }
    }
    op->cuda_c.num_boundary_sites[2 * mu] = its;
    op->cuda_c.num_boundary_sites[2 * mu + 1] = its;
    CUDA_MALLOC( op->cuda_c.boundary_table_gpu[2 * mu], int, its );
    if ( type == _SCHWARZ ) {
      CUDA_MALLOC( op->cuda_c.boundary_table_gpu[2 * mu + 1], int, its );
    } else {
      op->cuda_c.boundary_table_gpu[2 * mu + 1] = op->cuda_c.boundary_table_gpu[2 * mu];
    }
  }
}

/**
 * Frees what cuda_operator_PRECISION_alloc allocated (and the half-precision copies).
 *
 * @param op operator
 * @param type type
 * @param l level
 */
void cuda_operator_PRECISION_free( operator_PRECISION_struct *op, const int type, level_struct *l ) {
  if ( !cuda_operator_PRECISION_on_gpu( op, l ) ) { return; }
  unsigned int css = clover_site_size( l->num_lattice_site_var, l->depth );
  size_t pbs = projection_buffer_size( l->num_lattice_site_var, l->num_lattice_sites );
  CUDA_FREE( op->clover_componentwise_gpu, cu_cmplx_PRECISION, css * l->num_inner_lattice_sites );
  for ( int mu = 0; mu < 4; mu++ ) {
    CUDA_FREE( op->Ds_componentwise_gpu[mu], cu_cmplx_PRECISION, 9 * l->num_inner_lattice_sites );
  };
  cuda_half_ops_PRECISION_free( op, l );
  CUDA_FREE( op->x_componentwise_gpu, cu_cmplx_PRECISION, l->inner_vector_size );
  CUDA_FREE( op->w_componentwise_gpu, cu_cmplx_PRECISION, l->inner_vector_size );

  CUDA_FREE( op->neighbor_table_gpu, int, 4 * l->num_inner_lattice_sites );
  CUDA_FREE( op->prpT_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_FREE( op->prpZ_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_FREE( op->prpY_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_FREE( op->prpX_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_FREE( op->prnT_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_FREE( op->prnZ_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_FREE( op->prnY_gpu, cu_cmplx_PRECISION, pbs );
  CUDA_FREE( op->prnX_gpu, cu_cmplx_PRECISION, pbs );

  // Communication stuff
  cuda_ghost_free_PRECISION( &( op->cuda_c ), l );

  for ( int mu = 0; mu < 4; mu++ ) {
    int its = 1;
    for ( int nu = 0; nu < 4; nu++ ) {
      if ( mu != nu ) { its *= l->local_lattice[nu]; }
    }

    CUDA_FREE( op->cuda_c.boundary_table_gpu[2 * mu], int, its );
    if ( type == _SCHWARZ ) {
      CUDA_FREE( op->cuda_c.boundary_table_gpu[2 * mu + 1], int, its );
    } else {
      op->cuda_c.boundary_table_gpu[2 * mu + 1] = NULL;
    }
  }
}
}
