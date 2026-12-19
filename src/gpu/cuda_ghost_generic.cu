/**
 * @file
 * Ghost-site exchange between neighboring ranks for vectors on the GPU.
 *
 * The boundary sites of a vector are packed into GPU buffers by a kernel, sent with MPI directly from the
 * GPU memory (or through host buffers with -DGPU2GPU_COMMS_VIA_CPUS) and unpacked into the ghost sites (or
 * added to the boundary sites, on the coarse levels) by a second kernel. The same send/wait split of the CPU
 * code (ghost_sendrecv_PRECISION / ghost_wait_PRECISION) is kept, so that communication can overlap with
 * computation.
 */
#include "alloc_control.h"
#include "cuda_complex.h"
#include "cuda_ghost_PRECISION.h"
#include "global_struct.h"
#include "util_macros.h"

extern "C" {
#include "cuda_miscellaneous.h"
}


/**
 * Gathers the entries of the boundary sites of a vector into a contiguous communication buffer.
 *
 * One thread per entry: thread idx copies entry idx % offset of the boundary site table[idx / offset].
 * @param phi vector on the GPU, offset entries per site
 * @param buffer output buffer, num_boundary_sites * offset entries
 * @param table indices of the boundary sites in phi
 * @param offset number of complex entries per site
 * @param num_boundary_sites number of sites to gather
 */
__global__ void _boundary2buffer( cu_cmplx_PRECISION const *phi, cu_cmplx_PRECISION *buffer, int const *table,
                                  size_t offset, size_t num_boundary_sites ) {
  const size_t idx = threadIdx.x + blockDim.x * blockIdx.x;
  if ( idx >= num_boundary_sites * offset ) {
    // there is no more data for this index
    return;
  }
  size_t idx_boundary_site = idx / offset;
  size_t idx_data = idx % offset;
  phi += table[idx_boundary_site] * offset;
  buffer[idx] = phi[idx_data];
}

/**
 * Scatters a received communication buffer onto the sites of a vector.
 *
 * Inverse of _boundary2buffer: entry idx of the buffer goes to entry idx % offset of site table[idx /
 * offset].
 * @param phi vector on the GPU, offset entries per site
 * @param buffer received buffer, num_boundary_sites * offset entries
 * @param table indices of the target sites in phi
 * @param offset number of complex entries per site
 * @param num_boundary_sites number of sites to scatter
 * @param add 0: the buffer overwrites the sites (ghost sites of the fine level); 1: it is added to them
 *            (boundary sites of the coarse levels, as ghost_wait_PRECISION does on the CPU)
 */
__global__ void _buffer2boundary( cu_cmplx_PRECISION *phi, cu_cmplx_PRECISION const *buffer, int const *table,
                                  size_t offset, size_t num_boundary_sites, int add ) {
  const size_t idx = threadIdx.x + blockDim.x * blockIdx.x;
  if ( idx >= num_boundary_sites * offset ) {
    // there is no more data for this index
    return;
  }
  size_t idx_boundary_site = idx / offset;
  size_t idx_data = idx % offset;
  phi += table[idx_boundary_site] * offset;
  phi[idx_data] = add ? cu_cadd_PRECISION( phi[idx_data], buffer[idx] ) : buffer[idx];
}

/**
 * Arguments of _boundary2buffer_dirs_PRECISION: the four directions packed in one launch
 * (cuda_ghost_pack_dirs_PRECISION). The entries of direction d are the indices end[d-1]..end[d]-1
 * (end[-1] = 0); a direction without communication has end[d] = end[d-1].
 */
struct ghost_pack_dirs_PRECISION {
  int const *table[4]; ///< boundary sites of each direction (NULL: no communication)
  cu_cmplx_PRECISION *buffer[4]; ///< output buffer of each direction
  size_t end[4]; ///< cumulative number of entries up to and including each direction
};

/**
 * _boundary2buffer for up to four directions in one launch (cuda_ghost_pack_dirs_PRECISION).
 *
 * The entries of direction d are the global indices a.end[d-1] .. a.end[d]-1 (a.end[-1] = 0); a direction
 * without communication has a.end[d] = a.end[d-1].
 * @param phi vector on the GPU
 * @param a boundary tables, output buffers and cumulative entry counts of the four directions
 * @param offset number of complex entries per site
 */
__global__ void _boundary2buffer_dirs_PRECISION( cu_cmplx_PRECISION const *phi, ghost_pack_dirs_PRECISION a,
                                                 size_t offset ) {
  const size_t idx = threadIdx.x + blockDim.x * blockIdx.x;
  if ( idx >= a.end[3] ) { return; }
  int d = 0;
  while ( idx >= a.end[d] ) d++;
  const size_t k = idx - ( d > 0 ? a.end[d - 1] : 0 );
  a.buffer[d][k] = phi[a.table[d][k / offset] * offset + k % offset];
}

/**
 * Allocates the GPU communication buffers of a level.
 *
 * @param buffer_size if <= 0, buffers sized for the boundary of each direction (twice as large on the finest
 *                    level for method < 5) and the start of each ghost region in c->comm_start is set;
 *                    otherwise every buffer gets buffer_size entries (reallocation of a buffer that was too
 *                    small)
 * @param c communication structure of the GPU vectors
 * @param l level
 */
void cuda_ghost_alloc_PRECISION( int buffer_size, cuda_comm_PRECISION_struct *c, level_struct *l ) {
  int mu, nu, factor = 1;

  if ( l->depth > 0 ) {
    c->offset = l->num_lattice_site_var;
  } else {
    c->offset = l->num_lattice_site_var / 2;
    if ( g.method < 5 ) factor = 2;
  }

  if ( buffer_size <= 0 ) {
    c->comm_start[0] = c->offset * l->num_inner_lattice_sites;
    c->comm_start[1] = c->offset * l->num_inner_lattice_sites;
    for ( mu = 0; mu < 4; mu++ ) {
      if ( mu > 0 ) {
        c->comm_start[2 * mu] = c->comm_start[2 * ( mu - 1 )] + buffer_size;
        c->comm_start[2 * mu + 1] = c->comm_start[2 * ( mu - 1 ) + 1] + buffer_size;
      }
      buffer_size = c->offset;
      for ( nu = 0; nu < 4; nu++ ) {
        if ( nu != mu ) { buffer_size *= l->local_lattice[nu]; }
      }
      c->max_length[mu] = factor * buffer_size;
      CUDA_MALLOC( c->buffer_gpu[2 * mu], cu_cmplx_PRECISION, factor * buffer_size );
      CUDA_MALLOC( c->buffer_gpu[2 * mu + 1], cu_cmplx_PRECISION, factor * buffer_size );
#ifdef GPU2GPU_COMMS_VIA_CPUS
      MALLOC( c->buffer[2 * mu], complex_PRECISION, factor * buffer_size );
      MALLOC( c->buffer[2 * mu + 1], complex_PRECISION, factor * buffer_size );
      MALLOC( c->buffer2[2 * mu], complex_PRECISION, factor * buffer_size );
      MALLOC( c->buffer2[2 * mu + 1], complex_PRECISION, factor * buffer_size );
#endif
      c->in_use[2 * mu] = 0;
      c->in_use[2 * mu + 1] = 0;
    }
  } else {
    for ( mu = 0; mu < 4; mu++ ) {
      c->max_length[mu] = buffer_size;
      CUDA_MALLOC( c->buffer_gpu[2 * mu], cu_cmplx_PRECISION, buffer_size );
      CUDA_MALLOC( c->buffer_gpu[2 * mu + 1], cu_cmplx_PRECISION, buffer_size );
#ifdef GPU2GPU_COMMS_VIA_CPUS
      CUDA_MALLOC( c->buffer[2 * mu], complex_PRECISION, buffer_size );
      CUDA_MALLOC( c->buffer[2 * mu + 1], complex_PRECISION, buffer_size );
      CUDA_MALLOC( c->buffer2[2 * mu], complex_PRECISION, buffer_size );
      CUDA_MALLOC( c->buffer2[2 * mu + 1], complex_PRECISION, buffer_size );
#endif
    }
  }

  // no vbuf here
}

/**
 * Frees the communication buffers allocated by cuda_ghost_alloc_PRECISION.
 *
 * @param c communication structure of the GPU vectors
 * @param l level
 */
void cuda_ghost_free_PRECISION( cuda_comm_PRECISION_struct *c, level_struct *l ) {
  int mu;

  for ( mu = 0; mu < 4; mu++ ) {
    CUDA_FREE( c->buffer_gpu[2 * mu], complex_PRECISION, c->max_length[mu] );
    CUDA_FREE( c->buffer_gpu[2 * mu + 1], complex_PRECISION, c->max_length[mu] );
#ifdef GPU2GPU_COMMS_VIA_CPUS
    CUDA_FREE( c->buffer[2 * mu], complex_PRECISION, c->max_length[mu] );
    CUDA_FREE( c->buffer[2 * mu + 1], complex_PRECISION, c->max_length[mu] );
    CUDA_FREE( c->buffer2[2 * mu], complex_PRECISION, c->max_length[mu] );
    CUDA_FREE( c->buffer2[2 * mu + 1], complex_PRECISION, c->max_length[mu] );
#endif
  }

  // no vbuf here
}

/**
 * Prepares a global exchange: for type _COARSE_GLOBAL marks the structure as communicating and checks that
 * no direction is still in use.
 *
 * @param type communication type (_COARSE_GLOBAL, ...)
 * @param c communication structure of the GPU vectors
 * @param l level
 */
void cuda_ghost_sendrecv_init_PRECISION( const int type, cuda_comm_PRECISION_struct *c, level_struct *l ) {
  int mu;

  if ( type == _COARSE_GLOBAL ) {
    c->comm = 1;
    for ( mu = 0; mu < 4; mu++ ) {
      ASSERT( c->in_use[2 * mu] == 0 );
      ASSERT( c->in_use[2 * mu + 1] == 0 );
    }
  }
}

/**
 * Starts the ghost exchange of a vector in direction mu (common code of the sendrecv/pack functions).
 *
 * dir = -1: the sites touching the boundary in -mu direction are packed into a buffer and sent to the -mu
 * neighbor, while the ghost sites in +mu direction are received. dir = 1: the ghost sites (stored
 * contiguously) are sent and a buffer is received, which cuda_ghost_wait_offset_PRECISION writes onto (finest
 * level) or adds to (coarse levels) the boundary sites. The buffers are reallocated if too small. Does not allow sending in both
 * directions at the same time.
 * @param phi vector on the GPU
 * @param mu direction (0..3)
 * @param dir 1 or -1, see above
 * @param c communication structure of the GPU vectors
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param l level
 * @param offset number of cu_cmplx_PRECISION per site in phi (c->offset for the usual buffers; e.g. 4 for
 *               the half-precision prn/prp chunks of the fused hopping term). All positions in phi
 *               (c->comm_start) are multiples of c->offset sites and are rescaled to the given offset.
 * @param mode 0: whole exchange; for dir = -1 the exchange can be split in two (several directions packed
 *             with one synchronization): 1 only launches the packing kernel, 2 only posts the MPI calls (the
 *             caller has synchronized the device after the packing kernels)
 */
static void ghost_sendrecv_mode_PRECISION( cuda_vector_PRECISION phi, const int mu, const int dir,
                                           cuda_comm_PRECISION_struct *c, const int amount, level_struct *l,
                                           const int offset, const int mode ) {
  // does not allow sending in both directions at the same time
  if ( l->global_splitting[mu] > 1 ) {
    int *table = NULL, mu_dir = 2 * mu - MIN( dir, 0 ), length[2] = { 0, 0 }, comm_start = 0, table_start = 0;
    const int comm_start_mu_dir = ( c->comm_start[mu_dir] / c->offset ) * offset;
#ifdef GPU2GPU_COMMS_VIA_CPUS
    cuda_vector_PRECISION phi_pt;
#else
    cuda_vector_PRECISION buffer, phi_pt;
#endif

    if ( amount == _FULL_SYSTEM ) {
      length[0] = ( c->num_boundary_sites[2 * mu] ) * offset;
      length[1] = ( c->num_boundary_sites[2 * mu + 1] ) * offset;
      comm_start = comm_start_mu_dir;
      table_start = 0;
    } else if ( amount == _EVEN_SITES ) {
      length[0] = c->num_even_boundary_sites[2 * mu] * offset;
      length[1] = c->num_even_boundary_sites[2 * mu + 1] * offset;
      comm_start = comm_start_mu_dir;
      table_start = 0;
    } else if ( amount == _ODD_SITES ) {
      length[0] = c->num_odd_boundary_sites[2 * mu] * offset;
      length[1] = c->num_odd_boundary_sites[2 * mu + 1] * offset;
      comm_start = comm_start_mu_dir + c->num_even_boundary_sites[mu_dir] * offset;
      table_start = c->num_even_boundary_sites[mu_dir];
    }

    if ( mode != 1 ) {
      ASSERT( c->in_use[mu_dir] == 0 );
      c->in_use[mu_dir] = 1;
    }

    if ( MAX( length[0], length[1] ) > c->max_length[mu] ) {
      printf( "CAUTION: my_rank: %d, not enough comm buffer\n", g.my_rank );
      fflush( 0 );
      cuda_ghost_free_PRECISION( c, l );
      cuda_ghost_alloc_PRECISION( MAX( length[0], length[1] ), c, l );
    }

#ifdef GPU2GPU_COMMS_VIA_CPUS
    //buffer = c->buffer_gpu[mu_dir];
#else
    buffer = c->buffer_gpu[mu_dir];
#endif

    // dir = senddir
    if ( dir == 1 ) {
      // data to be communicated is stored serially in the vector phi
      // recv target is a buffer
      // afterwards (in ghost_wait) the data has to be distributed onto the correct sites
      // touching the respective boundary in -mu direction

      phi_pt = phi + comm_start;
      if ( length[1] > 0 ) {
        PROF_PRECISION_START( _OP_COMM );
#ifdef GPU2GPU_COMMS_VIA_CPUS
        MPI_Irecv( c->buffer[mu_dir], length[1], MPI_COMPLEX_PRECISION, l->neighbor_rank[2 * mu + 1], 2 * mu,
                   g.comm_cart, &( c->rreqs[2 * mu] ) );
#else
        MPI_Irecv( buffer, length[1], MPI_COMPLEX_PRECISION, l->neighbor_rank[2 * mu + 1], 2 * mu, g.comm_cart,
                   &( c->rreqs[2 * mu] ) );
#endif
        PROF_PRECISION_STOP( _OP_COMM, 1 );
      }
      if ( length[0] > 0 ) {
        PROF_PRECISION_START( _OP_COMM );
#ifdef GPU2GPU_COMMS_VIA_CPUS
        cuda_safe_call( cudaMemcpy( (vector_PRECISION)( c->buffer2[mu_dir] ), (cuda_vector_PRECISION)( phi_pt ),
                                    length[0] * sizeof( cu_cmplx_PRECISION ), cudaMemcpyDeviceToHost ) );
        MPI_Isend( c->buffer2[mu_dir], length[0], MPI_COMPLEX_PRECISION, l->neighbor_rank[2 * mu], 2 * mu, g.comm_cart,
                   &( c->sreqs[2 * mu] ) );
#else
        MPI_Isend( phi_pt, length[0], MPI_COMPLEX_PRECISION, l->neighbor_rank[2 * mu], 2 * mu, g.comm_cart,
                   &( c->sreqs[2 * mu] ) );
#endif
        PROF_PRECISION_STOP( _OP_COMM, 0 );
      }

    } else if ( dir == -1 ) {
      // data to be communicated is stored on the sites touching the boundary in -mu direction
      // this data is gathered in a buffer in the correct ordering
      // which is required on the boundary of the vector phi
      int num_boundary_sites = length[1] / offset;

      table = c->boundary_table_gpu[2 * mu + 1] + table_start;
      constexpr size_t blockSize = 128;
      const size_t gridSize = minGridSizeForN( num_boundary_sites * offset, blockSize );
      if ( mode != 2 ) {
#ifdef GPU2GPU_COMMS_VIA_CPUS
        _boundary2buffer<<<gridSize, blockSize>>>( phi, c->buffer_gpu[mu_dir], table, offset, num_boundary_sites );
#else
        _boundary2buffer<<<gridSize, blockSize>>>( phi, buffer, table, offset, num_boundary_sites );
#endif
      }
      if ( mode == 0 ) cuda_safe_call( cudaDeviceSynchronize() );
      if ( mode == 1 ) {
        cuda_safe_call( cudaGetLastError() );
        return;
      }

      phi_pt = phi + comm_start;

      if ( length[0] > 0 ) {
        PROF_PRECISION_START( _OP_COMM );
#ifdef GPU2GPU_COMMS_VIA_CPUS
        MPI_Irecv( c->buffer2[mu_dir], length[0], MPI_COMPLEX_PRECISION, l->neighbor_rank[2 * mu], 2 * mu + 1,
                   g.comm_cart, &( c->rreqs[2 * mu + 1] ) );
#else
        MPI_Irecv( phi_pt, length[0], MPI_COMPLEX_PRECISION, l->neighbor_rank[2 * mu], 2 * mu + 1, g.comm_cart,
                   &( c->rreqs[2 * mu + 1] ) );
#endif
        PROF_PRECISION_STOP( _OP_COMM, 1 );
      }
      if ( length[1] > 0 ) {
        PROF_PRECISION_START( _OP_COMM );
#ifdef GPU2GPU_COMMS_VIA_CPUS
        cuda_safe_call( cudaMemcpy( (vector_PRECISION)( c->buffer[mu_dir] ),
                                    (cuda_vector_PRECISION)( c->buffer_gpu[mu_dir] ),
                                    length[1] * sizeof( cu_cmplx_PRECISION ), cudaMemcpyDeviceToHost ) );
        MPI_Isend( c->buffer[mu_dir], length[1], MPI_COMPLEX_PRECISION, l->neighbor_rank[2 * mu + 1], 2 * mu + 1,
                   g.comm_cart, &( c->sreqs[2 * mu + 1] ) );
#else
        MPI_Isend( buffer, length[1], MPI_COMPLEX_PRECISION, l->neighbor_rank[2 * mu + 1], 2 * mu + 1, g.comm_cart,
                   &( c->sreqs[2 * mu + 1] ) );
#endif
        PROF_PRECISION_STOP( _OP_COMM, 0 );
      }

    } else
      ASSERT( dir == 1 || dir == -1 );
  }
}

/**
 * Starts the ghost exchange of direction mu for a vector with offset entries per site (see
 * ghost_sendrecv_mode_PRECISION).
 *
 * @param phi vector on the GPU
 * @param mu direction
 * @param dir 1 or -1
 * @param c communication structure
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param l level
 * @param offset number of complex entries per site in phi
 */
void cuda_ghost_sendrecv_offset_PRECISION( cuda_vector_PRECISION phi, const int mu, const int dir,
                                           cuda_comm_PRECISION_struct *c, const int amount, level_struct *l,
                                           const int offset ) {
  ghost_sendrecv_mode_PRECISION( phi, mu, dir, c, amount, l, offset, 0 );
}

/**
 * First half of the exchange with dir = -1: launches only the packing kernel of direction mu.
 *
 * Use: cuda_ghost_pack_PRECISION (or cuda_ghost_pack_dirs_PRECISION) for every direction, one
 * synchronization of the device, then cuda_ghost_sendrecv_packed_PRECISION for every direction.
 * @param phi vector on the GPU
 * @param mu direction
 * @param c communication structure
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param l level
 */
void cuda_ghost_pack_PRECISION( cuda_vector_PRECISION phi, const int mu, cuda_comm_PRECISION_struct *c,
                                const int amount, level_struct *l ) {
  ghost_sendrecv_mode_PRECISION( phi, mu, -1, c, amount, l, c->offset, 1 );
}

/**
 * As cuda_ghost_pack_PRECISION for mu = 0..3, with one kernel: same buffers and same entries (pure copies).
 *
 * If a buffer is too small it falls back to cuda_ghost_pack_PRECISION direction by direction (which
 * reallocates it).
 * @param phi vector on the GPU
 * @param c communication structure
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param l level
 */
void cuda_ghost_pack_dirs_PRECISION( cuda_vector_PRECISION phi, cuda_comm_PRECISION_struct *c, const int amount,
                                     level_struct *l ) {
  ghost_pack_dirs_PRECISION a;
  const int offset = c->offset;
  size_t total = 0;

  for ( int mu = 0; mu < 4; mu++ ) {
    a.table[mu] = NULL;
    a.buffer[mu] = NULL;
    if ( l->global_splitting[mu] > 1 ) {
      int mu_dir = 2 * mu + 1, length[2] = { 0, 0 }, table_start = 0;
      if ( amount == _FULL_SYSTEM ) {
        length[0] = c->num_boundary_sites[2 * mu] * offset;
        length[1] = c->num_boundary_sites[2 * mu + 1] * offset;
      } else if ( amount == _EVEN_SITES ) {
        length[0] = c->num_even_boundary_sites[2 * mu] * offset;
        length[1] = c->num_even_boundary_sites[2 * mu + 1] * offset;
      } else if ( amount == _ODD_SITES ) {
        length[0] = c->num_odd_boundary_sites[2 * mu] * offset;
        length[1] = c->num_odd_boundary_sites[2 * mu + 1] * offset;
        table_start = c->num_even_boundary_sites[mu_dir];
      }
      if ( MAX( length[0], length[1] ) > c->max_length[mu] ) {
        // the buffers have to be reallocated: one direction at a time (nothing launched yet)
        for ( int nu = 0; nu < 4; nu++ ) cuda_ghost_pack_PRECISION( phi, nu, c, amount, l );
        return;
      }
      a.table[mu] = c->boundary_table_gpu[2 * mu + 1] + table_start;
      a.buffer[mu] = c->buffer_gpu[mu_dir];
      total += (size_t)length[1];
    }
    a.end[mu] = total;
  }

  if ( total > 0 ) {
    constexpr size_t blockSize = 128;
    const size_t gridSize = minGridSizeForN( total, blockSize );
    _boundary2buffer_dirs_PRECISION<<<gridSize, blockSize>>>( phi, a, offset );
  }
  cuda_safe_call( cudaGetLastError() );
}

/**
 * Second half of the exchange with dir = -1: posts the MPI calls of direction mu for a buffer packed by
 * cuda_ghost_pack_PRECISION or cuda_ghost_pack_dirs_PRECISION (after a device synchronization).
 *
 * @param phi vector on the GPU
 * @param mu direction
 * @param c communication structure
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param l level
 */
void cuda_ghost_sendrecv_packed_PRECISION( cuda_vector_PRECISION phi, const int mu, cuda_comm_PRECISION_struct *c,
                                           const int amount, level_struct *l ) {
  ghost_sendrecv_mode_PRECISION( phi, mu, -1, c, amount, l, c->offset, 2 );
}

/**
 * Completes the ghost exchange of direction mu started by cuda_ghost_sendrecv_offset_PRECISION.
 *
 * Waits for the MPI requests; for dir = 1 the received buffer is then scattered onto the boundary sites
 * (added on the coarse levels). No device synchronization: phi is only read by later work on the same
 * stream, and the exchange synchronizes before handing GPU buffers to MPI.
 * @param phi vector on the GPU
 * @param mu direction
 * @param dir 1 or -1, as in the send
 * @param c communication structure
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param l level
 * @param offset number of complex entries per site in phi
 */
void cuda_ghost_wait_offset_PRECISION( cuda_vector_PRECISION phi, const int mu, const int dir,
                                       cuda_comm_PRECISION_struct *c, const int amount, level_struct *l,
                                       const int offset ) {
  if ( l->global_splitting[mu] > 1 ) {
    int mu_dir = 2 * mu - MIN( dir, 0 );
    int *table, length[2] = { 0, 0 }, table_start = 0;
    const int comm_start_mu_dir = ( c->comm_start[mu_dir] / c->offset ) * offset;
    (void)comm_start_mu_dir; // only used with GPU2GPU_COMMS_VIA_CPUS
#ifdef GPU2GPU_COMMS_VIA_CPUS
    //cuda_vector_PRECISION buffer;
#else
    cuda_vector_PRECISION buffer;
#endif

    if ( amount == _FULL_SYSTEM ) {
      length[0] = ( c->num_boundary_sites[2 * mu] ) * offset;
      length[1] = ( c->num_boundary_sites[2 * mu + 1] ) * offset;
      table_start = 0;
    } else if ( amount == _EVEN_SITES ) {
      length[0] = c->num_even_boundary_sites[2 * mu] * offset;
      length[1] = c->num_even_boundary_sites[2 * mu + 1] * offset;
      table_start = 0;
    } else if ( amount == _ODD_SITES ) {
      length[0] = c->num_odd_boundary_sites[2 * mu] * offset;
      length[1] = c->num_odd_boundary_sites[2 * mu + 1] * offset;
      table_start = c->num_even_boundary_sites[mu_dir];
    }

#ifdef GPU2GPU_COMMS_VIA_CPUS
    int comm_start = 0;
    cuda_vector_PRECISION phi_pt;

    if ( amount == _FULL_SYSTEM ) {
      comm_start = comm_start_mu_dir;
    } else if ( amount == _EVEN_SITES ) {
      comm_start = comm_start_mu_dir;
    } else if ( amount == _ODD_SITES ) {
      comm_start = comm_start_mu_dir + c->num_even_boundary_sites[mu_dir] * offset;
    }

    phi_pt = phi + comm_start;
#endif

    ASSERT( c->in_use[mu_dir] == 1 );

    if ( dir == 1 ) {
      int num_boundary_sites = length[0] / offset;

#ifdef GPU2GPU_COMMS_VIA_CPUS
      //buffer = c->buffer_gpu[mu_dir];
#else
      buffer = c->buffer_gpu[mu_dir];
#endif
      table = c->boundary_table_gpu[2 * mu + 1] + table_start;

      if ( length[0] > 0 ) {
        PROF_PRECISION_START( _OP_IDLE );
        MPI_Wait( &( c->sreqs[2 * mu] ), MPI_STATUS_IGNORE );
        PROF_PRECISION_STOP( _OP_IDLE, 0 );
      }
      if ( length[1] > 0 ) {
        PROF_PRECISION_START( _OP_IDLE );
        MPI_Wait( &( c->rreqs[2 * mu] ), MPI_STATUS_IGNORE );
#ifdef GPU2GPU_COMMS_VIA_CPUS
        cuda_safe_call( cudaMemcpy( (cuda_vector_PRECISION)( c->buffer_gpu[mu_dir] ),
                                    (vector_PRECISION)( c->buffer[mu_dir] ), length[1] * sizeof( cu_cmplx_PRECISION ),
                                    cudaMemcpyHostToDevice ) );
#endif
        PROF_PRECISION_STOP( _OP_IDLE, 1 );
      }
      constexpr size_t blockSize = 128;
      const size_t gridSize = minGridSizeForN( num_boundary_sites * offset, blockSize );
#ifdef GPU2GPU_COMMS_VIA_CPUS
      _buffer2boundary<<<gridSize, blockSize>>>( phi, c->buffer_gpu[mu_dir], table, offset, num_boundary_sites,
                                                 l->depth > 0 );
#else
      _buffer2boundary<<<gridSize, blockSize>>>( phi, buffer, table, offset, num_boundary_sites, l->depth > 0 );
#endif
      // no synchronization: phi is only read by later work on the same stream (kernels, copies), and
      // the ghost exchange synchronizes before handing GPU buffers to MPI
      cuda_safe_call( cudaGetLastError() );
    } else if ( dir == -1 ) {
      if ( length[1] > 0 ) {
        PROF_PRECISION_START( _OP_IDLE );
        MPI_Wait( &( c->sreqs[2 * mu + 1] ), MPI_STATUS_IGNORE );
        PROF_PRECISION_STOP( _OP_IDLE, 0 );
      }
      if ( length[0] > 0 ) {
        PROF_PRECISION_START( _OP_IDLE );
        MPI_Wait( &( c->rreqs[2 * mu + 1] ), MPI_STATUS_IGNORE );
#ifdef GPU2GPU_COMMS_VIA_CPUS
        cuda_safe_call( cudaMemcpy( (cuda_vector_PRECISION)( phi_pt ), (vector_PRECISION)( c->buffer2[mu_dir] ),
                                    length[0] * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );
#endif
        PROF_PRECISION_STOP( _OP_IDLE, 1 );
      }

    } else
      ASSERT( dir == 1 || dir == -1 );

    c->in_use[mu_dir] = 0;
  }
}

/**
 * Starts the ghost exchange of direction mu with c->offset entries per site
 * (cuda_ghost_sendrecv_offset_PRECISION).
 *
 * @param phi vector on the GPU
 * @param mu direction
 * @param dir 1 or -1
 * @param c communication structure
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param l level
 */
void cuda_ghost_sendrecv_PRECISION( cuda_vector_PRECISION phi, const int mu, const int dir,
                                    cuda_comm_PRECISION_struct *c, const int amount, level_struct *l ) {
  cuda_ghost_sendrecv_offset_PRECISION( phi, mu, dir, c, amount, l, c->offset );
}

/**
 * Completes the exchange started by cuda_ghost_sendrecv_PRECISION (cuda_ghost_wait_offset_PRECISION with
 * c->offset).
 *
 * @param phi vector on the GPU
 * @param mu direction
 * @param dir 1 or -1
 * @param c communication structure
 * @param amount _FULL_SYSTEM, _EVEN_SITES or _ODD_SITES
 * @param l level
 */
void cuda_ghost_wait_PRECISION( cuda_vector_PRECISION phi, const int mu, const int dir, cuda_comm_PRECISION_struct *c,
                                const int amount, level_struct *l ) {
  cuda_ghost_wait_offset_PRECISION( phi, mu, dir, c, amount, l, c->offset );
}

/**
 * Starts the update of the ghost sites of a full GPU vector in direction mu (all sites,
 * l->num_lattice_site_var entries per site), GPU counterpart of ghost_update_PRECISION.
 *
 * The boundary sites opposite to the receiving side are packed (12 entries per site) and sent, the ghost
 * sites are received in place after l->vector_size (dir = -1) or l->inner_vector_size (dir = 1).
 * @param phi vector on the GPU, with ghost sites
 * @param mu direction
 * @param dir 1 or -1
 * @param c communication structure of the level
 * @param l level
 */
extern "C" void cuda_ghost_update_PRECISION( cuda_vector_PRECISION phi, const int mu, const int dir,
                                             comm_PRECISION_struct *c, level_struct *l ) {
  if ( l->global_splitting[mu] > 1 ) {
    int mu_dir = 2 * mu - MIN( dir, 0 ), nu, inv_mu_dir = 2 * mu + 1 + MIN( dir, 0 ), length, comm_start,
        num_boundary_sites;
    cuda_vector_PRECISION buffer, recv_pt;

    length = c->num_boundary_sites[mu_dir] * l->num_lattice_site_var;
    num_boundary_sites = c->num_boundary_sites[mu_dir];
#ifdef GPU2GPU_COMMS_VIA_CPUS
    //buffer = (cuda_vector_PRECISION)c->buffer_gpu[mu_dir];
#else
    buffer = (cuda_vector_PRECISION)c->buffer_gpu[mu_dir];
#endif

    if ( dir == -1 )
      comm_start = l->vector_size;
    else
      comm_start = l->inner_vector_size;
    for ( nu = 0; nu < mu; nu++ ) { comm_start += c->num_boundary_sites[2 * nu] * l->num_lattice_site_var; }

    ASSERT( c->in_use[mu_dir] == 0 );
    c->in_use[mu_dir] = 1;

    recv_pt = phi + comm_start;
    if ( length > 0 ) {
      PROF_PRECISION_START( _OP_COMM );
#ifdef GPU2GPU_COMMS_VIA_CPUS
      MPI_Irecv( c->buffer2[mu_dir], length, MPI_COMPLEX_PRECISION, l->neighbor_rank[mu_dir], mu_dir, g.comm_cart,
                 &( c->rreqs[mu_dir] ) );
#else
      MPI_Irecv( recv_pt, length, MPI_COMPLEX_PRECISION, l->neighbor_rank[mu_dir], mu_dir, g.comm_cart,
                 &( c->rreqs[mu_dir] ) );
#endif
      PROF_PRECISION_STOP( _OP_COMM, 1 );
    }
    constexpr size_t blockSize = 128;
    constexpr size_t offset = 12;
    const size_t gridSize = minGridSizeForN( num_boundary_sites * offset, blockSize );
#ifdef GPU2GPU_COMMS_VIA_CPUS
    _boundary2buffer<<<gridSize, blockSize>>>( phi, c->buffer_gpu[mu_dir], c->boundary_table_gpu[inv_mu_dir], offset,
                                               num_boundary_sites );
#else
    _boundary2buffer<<<gridSize, blockSize>>>( phi, buffer, c->boundary_table_gpu[inv_mu_dir], offset,
                                               num_boundary_sites );
#endif
    cuda_safe_call( cudaDeviceSynchronize() );

    if ( length > 0 ) {
      PROF_PRECISION_START( _OP_COMM );
#ifdef GPU2GPU_COMMS_VIA_CPUS
      cuda_safe_call( cudaMemcpy( (vector_PRECISION)( c->buffer[mu_dir] ),
                                  (cuda_vector_PRECISION)( c->buffer_gpu[mu_dir] ),
                                  length * sizeof( cu_cmplx_PRECISION ), cudaMemcpyDeviceToHost ) );
      MPI_Isend( c->buffer[mu_dir], length, MPI_COMPLEX_PRECISION, l->neighbor_rank[inv_mu_dir], mu_dir, g.comm_cart,
                 &( c->sreqs[mu_dir] ) );
#else
      MPI_Isend( buffer, length, MPI_COMPLEX_PRECISION, l->neighbor_rank[inv_mu_dir], mu_dir, g.comm_cart,
                 &( c->sreqs[mu_dir] ) );
#endif
      PROF_PRECISION_STOP( _OP_COMM, 0 );
    }
  }
}

/**
 * Completes the update started by cuda_ghost_update_PRECISION (waits for the MPI requests).
 *
 * @param phi vector on the GPU
 * @param mu direction
 * @param dir 1 or -1
 * @param c communication structure of the level
 * @param l level
 */
extern "C" void cuda_ghost_update_wait_PRECISION( cuda_vector_PRECISION phi, const int mu, const int dir,
                                                  comm_PRECISION_struct *c, level_struct *l ) {
  if ( l->global_splitting[mu] > 1 ) {
    int mu_dir = 2 * mu - MIN( dir, 0 ),
#ifdef GPU2GPU_COMMS_VIA_CPUS
        length = c->num_boundary_sites[mu_dir] * l->num_lattice_site_var, nu;
#else
        length = c->num_boundary_sites[mu_dir] * l->num_lattice_site_var;
#endif

    ASSERT( c->in_use[mu_dir] == 1 );

#ifdef GPU2GPU_COMMS_VIA_CPUS
    int comm_start;
    cuda_vector_PRECISION recv_pt;

    if ( dir == -1 )
      comm_start = l->vector_size;
    else
      comm_start = l->inner_vector_size;
    for ( nu = 0; nu < mu; nu++ ) { comm_start += c->num_boundary_sites[2 * nu] * l->num_lattice_site_var; }

    recv_pt = phi + comm_start;
#endif

    if ( length > 0 ) {
      PROF_PRECISION_START( _OP_IDLE );
      MPI_Wait( &( c->sreqs[mu_dir] ), MPI_STATUS_IGNORE );
      MPI_Wait( &( c->rreqs[mu_dir] ), MPI_STATUS_IGNORE );
#ifdef GPU2GPU_COMMS_VIA_CPUS
      cuda_safe_call( cudaMemcpy( (cuda_vector_PRECISION)( recv_pt ), (vector_PRECISION)( c->buffer2[mu_dir] ),
                                  length * sizeof( cu_cmplx_PRECISION ), cudaMemcpyHostToDevice ) );
#endif
      PROF_PRECISION_STOP( _OP_IDLE, 1 );
    }
    c->in_use[mu_dir] = 0;
  }
}
