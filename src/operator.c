/**
 * @file
 * Sizes of the operator data on the GPU.
 */
#include "operator.h"

/**
 * Number of complex entries of the clover term per site: 42 on the finest level (two 6x6 Hermitian blocks),
 * n(n+1)/2 on the coarse levels.
 *
 * @param num_lattice_site_var number of variables per lattice site
 * @param depth depth of the level
 * @return the number of entries
 */
unsigned int clover_site_size(unsigned int num_lattice_site_var, unsigned int depth) {
  if (depth == 0) {
    return 42;
  }
  return (num_lattice_site_var * (num_lattice_site_var + 1)) / 2;
}

/**
 * Number of complex entries of a projection buffer: half of the variables of every site.
 *
 * @param num_lattice_site_var number of variables per lattice site
 * @param num_lattice_sites number of lattice sites (with ghost sites)
 * @return the number of entries
 */
unsigned int projection_buffer_size(unsigned int num_lattice_site_var,
                                    unsigned int num_lattice_sites) {
  return (num_lattice_site_var/2)*num_lattice_sites;
}
