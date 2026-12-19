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
 * Parameters of the library interface (levels, lattices, iterations, tolerances, setup update policy).
 */

#ifndef DDaplhaAMG_PARAMETERS_H
#define DDaplhaAMG_PARAMETERS_H

#define MAX_MG_LEVELS 4
/** Multigrid parameters of the library interface. */
typedef struct dd_alpha_amg_parameters {

    /** Number of levels. */
    int number_of_levels;

    /** Global lattice per level (t, z, y, x). */
    int global_lattice[MAX_MG_LEVELS][4];
    /** Local lattice per level. */
    int local_lattice[MAX_MG_LEVELS][4];
    /** Schwarz block per level. */
    int block_lattice[MAX_MG_LEVELS][4];

    /** Number of test vectors per level. */
    int mg_basis_vectors[MAX_MG_LEVELS];
    /** Setup iterations per level. */
    int setup_iterations[MAX_MG_LEVELS];
    /** New setup after this number of gauge updates. */
    int discard_setup_after;
    /** Setup iterations of a setup update, per level. */
    int update_setup_iterations[MAX_MG_LEVELS];
    /** Setup update after this number of gauge updates. */
    int update_setup_after;

    /** Post-smoothing iterations per level. */
    int post_smooth_iterations[MAX_MG_LEVELS];
    /** Block solver iterations of the smoother, per level. */
    int post_smooth_block_iterations[MAX_MG_LEVELS];

    /** Restart length of the coarsest-level solver. */
    int coarse_grid_iterations;
    /** Maximum number of restarts of the coarsest-level solver. */
    int coarse_grid_maximum_number_of_restarts;
    /** Tolerance of the coarsest-level solver. */
    double coarse_grid_tolerance;

    /** Mass of the solve. */
    double solver_mass;
    /** Mass of the setup. */
    double setup_mass;
    /** Clover coefficient. */
    double c_sw;

} dd_alpha_amg_parameters;

#endif
