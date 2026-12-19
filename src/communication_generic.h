/** \file communication_generic.h
 *  \brief Defines structs for MPI communication.
 */

#ifndef COMMUNICATION_PRECISION_H
#define COMMUNICATION_PRECISION_H
#ifndef IMPORT_FROM_EXTERN_C
#include <mpi.h>
#endif
#include "complex_types_PRECISION.h"
#ifdef CUDA_OPT
#include "gpu/cuda_vectors_PRECISION.h"
#endif

/**
 * Ghost-cell communication of a level: boundary tables, buffers and MPI requests per direction and
 * orientation (index 2*mu + 0/1).
 */
typedef struct
{
    /**
     * boundary_table: indices of the boundary sites; max_length: length of the allocated buffers; comm_start:
     * first ghost entry; in_use: pending communication; offset: entries per site; comm: communication needed
     * (more than one process); num_(even_/odd_)boundary_sites: number of boundary sites.
     */
    int *boundary_table[8], max_length[4],
        comm_start[8], in_use[8], offset, comm,
        num_even_boundary_sites[8], num_odd_boundary_sites[8],
        num_boundary_sites[8];
#ifdef CUDA_OPT
    /** Boundary tables on the GPU. */
    int *boundary_table_gpu[8];
    /** Communication buffers on the GPU. */
    cuda_vector_PRECISION buffer_gpu[8];
#endif
    /** Communication buffers. */
    vector_PRECISION buffer[8];
#ifdef GPU2GPU_COMMS_VIA_CPUS
    /** Second host buffers (GPU-to-GPU communication through the CPUs). */
    vector_PRECISION buffer2[8];
#endif
    /** Send and receive requests. */
    MPI_Request sreqs[8], rreqs[8];
} comm_PRECISION_struct;

/**
 * Gathering of a level on fewer processes: lattice of the distributed level, gather lists, buffers and the
 * communicator of the level.
 */
typedef struct
{
    /**
     * dist_local_lattice, dist_inner_lattice_sites: local lattice of the distributed level; permutation:
     * ordering of the gathered sites; gather_list, gather_list_length: processes gathered on this one.
     */
    int ilde, dist_local_lattice[4], dist_inner_lattice_sites,
        *permutation, *gather_list, gather_list_length;
    /** Buffers of the gathering. */
    vector_PRECISION buffer, transfer_buffer;
    /** Requests of the gathering. */
    MPI_Request *reqs;
    /** Group of the non-idling processes of the level. */
    MPI_Group level_comm_group;
    /** Communicator of the non-idling processes of the level. */
    MPI_Comm level_comm;
} gathering_PRECISION_struct;
#endif // COMMUNICATION_PRECISION_H
