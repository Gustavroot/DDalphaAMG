/**
 * @file
 * Neighbor, boundary and translation tables on the CPU (declaration).
 */
#ifndef DATA_LAYOUT_PRECISION_H
#define DATA_LAYOUT_PRECISION_H

#include "level_struct.h"

void define_nt_bt_tt_PRECISION_cpu( operator_PRECISION_struct *op, int **bt, int *dt, level_struct *l );

#endif // DATA_LAYOUT_PRECISION_H