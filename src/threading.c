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
 * OpenMP threading of the solver: thread structures, barriers and the split of index ranges over the
 * threads.
 */

#include "main.h" // for level_struct
#include <omp.h>


/**
 * Barrier that does nothing (no threading).
 *
 * @param id thread id (not used)
 */
void no_barrier(int id)
{
}
/**
 * Hyperthread barrier that does nothing (no threading).
 *
 * @param barrier barrier (not used)
 * @param id thread id (not used)
 */
void no_hyperthread_barrier(void *barrier, int id)
{
}
/**
 * Barrier of the OpenMP threads (omp barrier).
 *
 * @param core core id
 */
void core_barrier(int core)
{
#pragma omp barrier
}
/**
 * Barrier of the hyperthreads of a core: nothing, no hyperthreading for now.
 *
 * @param barrier barrier (not used)
 * @param hyperthead hyperthread id (not used)
 */
void hyperthread_barrier(void *barrier, int hyperthead)
{
    // no hyperthreads for now => do nothing
}


/**
 * Initializes the data shared by the threads: barriers and the workspace for reductions.
 *
 * @param common shared thread data
 */
void init_common_thread_data(struct common_thread_data *common)
{
    common->barrier = &core_barrier;
    common->thread_barrier = &hyperthread_barrier;
    common->workspace = (char *)malloc(4*128*sizeof(double));
}


/**
 * Sets up the thread structure of the calling OpenMP thread (one hyperthread per core).
 *
 * @param threading thread information
 * @param common shared thread data
 * @param l level
 */
void setup_threading(struct Thread *threading, struct common_thread_data *common, struct level_struct *l)
{
    // no hyperthreading for now
    setup_threading_external(threading, common, l, omp_get_num_threads(), 1, omp_get_thread_num(), 0);
}


/**
 * Sets up the thread structure for a given number of cores and hyperthreads, and the start and end indices
 * of each level for this thread.
 *
 * @param threading thread information
 * @param common shared thread data
 * @param l level
 * @param n_core number of cores
 * @param n_thread number of hyperthreads per core
 * @param core core id
 * @param thread hyperthread id
 */
void setup_threading_external(struct Thread *threading, struct common_thread_data *common, struct level_struct *l,
        int n_core, int n_thread, int core, int thread)
{
    threading->n_core = n_core;
    threading->n_thread = n_thread;
    threading->core = core;
    threading->thread = thread;
    threading->thread_barrier_data = 0;

    update_threading(threading, l);

    threading->barrier = common->barrier;
    threading->thread_barrier = common->thread_barrier;

    threading->workspace = common->workspace;
}


/**
 * Recomputes the start and end indices of all the levels for this thread (after a change of the levels).
 *
 * @param threading thread information
 * @param l level
 */
void update_threading(struct Thread *threading, struct level_struct *l)
{
    struct level_struct *current = l;

    while(1)
    {
        compute_core_start_end(0, current->num_inner_lattice_sites,
                threading->start_site+current->depth, threading->end_site+current->depth, current, threading);
        threading->n_site[current->depth] = threading->end_site[current->depth] - threading->start_site[current->depth];
        threading->start_index[current->depth] = threading->start_site[current->depth]*current->num_lattice_site_var;
        threading->end_index[current->depth]   =   threading->end_site[current->depth]*current->num_lattice_site_var;
        threading->n_index[current->depth]     =     threading->n_site[current->depth]*current->num_lattice_site_var;

        if(current->next_level == NULL)
            break;
        current = current->next_level;
    }
}


/**
 * Sets up a thread structure for code that runs on one thread only.
 *
 * @param no_threading single-thread structure
 * @param l level
 */
void setup_no_threading(struct Thread *no_threading, struct level_struct *l)
{
    no_threading->core = 0;
    no_threading->n_core = 1;
    // no hyperthreading for now
    no_threading->thread = 0;
    no_threading->n_thread = 1;

    update_threading(no_threading, l);

    no_threading->barrier = &no_barrier;
    no_threading->thread_barrier = &no_hyperthread_barrier;
    
    no_threading->workspace = (char *)malloc(4*1024*sizeof(double));
}


/**
 * Splits the range start..end-1 over the cores in pieces of whole sites (multiples of the SIMD-friendly size
 * with SSE); hyperthreads other than 0 get an empty range.
 *
 * @param start first index
 * @param end index after the last
 * @param core_start output: first index of this core
 * @param core_end output: index after the last of this core
 * @param l level
 * @param threading thread information
 */
void compute_core_start_end(int start, int end, int *core_start, int *core_end,
        struct level_struct *l, struct Thread *threading)
{
#ifdef SSE
    int min_per_core = 2*l->num_lattice_site_var;
#else
    // due to loop unrolling in low level functions
    int min_per_core = 3*40;
#endif
//     printf0("min_per_core = %d\n", min_per_core );
    compute_core_start_end_custom(start, end, core_start, core_end, l, threading, min_per_core);
}


/**
 * As compute_core_start_end with a given granularity of the pieces.
 *
 * @param start first index
 * @param end index after the last
 * @param core_start output: first index of this core
 * @param core_end output: index after the last of this core
 * @param l level
 * @param threading thread information
 * @param granularity granularity of the split
 */
void compute_core_start_end_custom(int start, int end, int *core_start, int *core_end,
        struct level_struct *l, struct Thread *threading, int granularity)
{
    if(threading->thread != 0)
    {
        *core_start = 0;
        *core_end = 0;
        return;
    }
    // compute start and end indices for vector functions depending on thread
    *core_start = start;
    *core_end = end;

    // custom defined minimum size per core
    int min_per_core = granularity;

    int length = end-start;
    int per_core = ceil(((double)length/min_per_core)/threading->n_core)*min_per_core;
    int cores;
    if(per_core != 0)
       cores = length/per_core;
    else
        cores = 0;
    // there might be a remainder for one extra core
    int remainder = length - cores*per_core;

    *core_start += per_core*threading->core;
    *core_end = *core_start;
    if(threading->core < cores)
        *core_end += per_core;
    else if(threading->core == cores)
        *core_end += remainder;
}


/**
 * Frees the shared workspace.
 *
 * @param common shared thread data
 */
void finalize_common_thread_data( struct common_thread_data *common ) {
  free(common->workspace);
}


/**
 * Frees the workspace of a single-thread structure.
 *
 * @param no_threading single-thread structure
 */
void finalize_no_threading( struct Thread *no_threading ) {
  free(no_threading->workspace);
}
