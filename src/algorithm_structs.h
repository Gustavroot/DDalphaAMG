/**
 * @file
 * Mixed-precision FGMRES structure (double and float sections).
 */
#ifndef ALGORITHM_STRUCTS_H
#define ALGORITHM_STRUCTS_H

#include "algorithm_structs_double.h"
#include "algorithm_structs_float.h"

/** Mixed-precision FGMRES: the double section is the outer solver, the float section the inner one. */
typedef struct {
  /** Single-precision part. */
  gmres_float_struct float_section;
  /** Double-precision part. */
  gmres_double_struct double_section;
} gmres_MP_struct;

#endif  // ALGORITHM_STRUCTS_H
