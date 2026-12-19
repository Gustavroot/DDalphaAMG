/**
 * @file
 * GPU copies of the neighbor and boundary tables of the finest level.
 */
#include "cuda_data_layout_PRECISION.h"
#include "miscellaneous.h"
#include "util_macros.h"

/**
 * Copies the neighbor table (of the odd-even operator if g.oddeven_copy_nt_2_gpu, otherwise of op if it has
 * a GPU copy) and the boundary tables to the GPU, after define_nt_bt_tt_PRECISION_cpu has built them. Only
 * on the finest level.
 *
 * @param op operator
 * @param bt boundary tables (may be NULL)
 * @param dt dimension table (not used)
 * @param l level
 */
extern "C" void cuda_define_nt_bt_tt_PRECISION(operator_PRECISION_struct *op, int **bt, int *dt,
                                    level_struct *l) {
  if(l->depth != 0){
    // nothing to do
    return;
  }

  if ( g.oddeven_copy_nt_2_gpu==1 ) {

    int mu, le[4], N[4];

    operator_PRECISION_struct *opx = &(l->oe_op_PRECISION);

    for ( mu=0; mu<4; mu++ ) {
      le[mu] = l->local_lattice[mu];
      N[mu] = le[mu]+1;
    }

    cuda_safe_call(cudaMemcpy(opx->neighbor_table_gpu, opx->neighbor_table,
                              4*N[T]*N[Z]*N[Y]*N[X] * sizeof(int), cudaMemcpyHostToDevice));
  } else if ( op->neighbor_table_gpu != NULL ) {  // only operators with a GPU copy (g.op_double)
    cuda_safe_call(cudaMemcpy(op->neighbor_table_gpu, op->neighbor_table,
                              4 * l->num_inner_lattice_sites * sizeof(int), cudaMemcpyHostToDevice));
  }

  // this case does not happen when odd-even
  if ( bt!=NULL && op->cuda_c.boundary_table_gpu[0] != NULL ) {
    for (size_t i = 0; i < 8; i++) {
      ASSERT(op->c.num_boundary_sites[i] == op->cuda_c.num_boundary_sites[i]);
      cuda_safe_call(cudaMemcpy(op->cuda_c.boundary_table_gpu[i], bt[i],
                                op->c.num_boundary_sites[i] * sizeof(int), cudaMemcpyHostToDevice));
    }
  }
}
