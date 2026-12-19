/*
 * Copyright (C) 2016, Matthias Rottmann, Artur Strebel, Gustavo Ramirez, Simon Heybrock, Simone Bacchio, Bjoern Leder, Issaku Kanamori, Tilmann Matthaei, Ke-Long Zhang, Mario Papace.
 * 
 * This file is part of the DDalphaAMG solver library.
 * 
 * The DDalphaAMG solver library is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 * 
 * The DDalphaAMG solver library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 * 
 * 
 * You should have received a copy of the GNU General Public License
 * along with the DDalphaAMG solver library. If not, see http://www.gnu.org/licenses/.
 * 
 */

/**
 * @file
 * Krylov solvers on CPU vectors (declarations).
 */

#ifndef LINSOLVE_PRECISION_HEADER
#define LINSOLVE_PRECISION_HEADER

#include "algorithm_structs_PRECISION.h"
#include "level_struct.h"

struct Thread;

void cpu_fgmres_PRECISION_struct_init( gmres_PRECISION_struct *p );
void cpu_fgmres_PRECISION_struct_alloc( int m, int n, int vl, PRECISION tol, const int type, const int prec_kind,
                                        void ( *precond )(), void ( *eval_op )(), gmres_PRECISION_struct *p,
                                        level_struct *l );
void cpu_fgmres_PRECISION_struct_free( gmres_PRECISION_struct *p, level_struct *l );

int fgmres_PRECISION( gmres_PRECISION_struct *p, level_struct *l, struct Thread *threading );
int fgcr_PRECISION( gmres_PRECISION_struct *p, level_struct *l, struct Thread *threading );
#ifdef RICHARDSON_SMOOTHER
int richardson_PRECISION_cpu( gmres_PRECISION_struct *p, level_struct *l, struct Thread *threading );
#endif
void cgn_PRECISION( gmres_PRECISION_struct *p, level_struct *l, struct Thread *threading );
void bicgstab_PRECISION( gmres_PRECISION_struct *ps, level_struct *l, struct Thread *threading );
void local_minres_PRECISION( vector_PRECISION phi, vector_PRECISION eta, vector_PRECISION latest_iter, int start,
                             schwarz_PRECISION_struct *s, level_struct *l, struct Thread *threading );
// -DHALF_COARSE_OPERATORS: half-precision Arnoldi basis of the CPU GMRES of the coarse levels
int cpu_half_basis_wanted_PRECISION( gmres_PRECISION_struct *p, level_struct *l );
void cpu_half_basis_alloc_PRECISION( gmres_PRECISION_struct *p, struct Thread *threading );
void cpu_half_basis_store_PRECISION( gmres_PRECISION_struct *p, int i, vector_PRECISION v, int start, int end );
int arnoldi_step_PRECISION( vector_PRECISION *V, vector_PRECISION *Z, vector_PRECISION w, complex_PRECISION **H,
                            complex_PRECISION *buffer, int j, void ( *prec )(), complex_PRECISION shift,
                            gmres_PRECISION_struct *p, level_struct *l, struct Thread *threading );
void qr_update_PRECISION( complex_PRECISION **H, complex_PRECISION *s, complex_PRECISION *c, complex_PRECISION *gamma,
                          int j, level_struct *l, struct Thread *threading );
void compute_solution_PRECISION( vector_PRECISION x, vector_PRECISION *V, complex_PRECISION *y,
                                 complex_PRECISION *gamma, complex_PRECISION **H, int j, int ol,
                                 gmres_PRECISION_struct *p, level_struct *l, struct Thread *threading );

#ifdef RICHARDSON_SMOOTHER
void richardson_update_omega_PRECISION( gmres_PRECISION_struct *p, level_struct *l, struct Thread *threading );
#endif

#endif
