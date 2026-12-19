/**
 * @file
 * Schwarz block: first site, color, communication flag and boundary table (moved here from main during
 * refactoring).
 */

#ifndef BLOCK_STRUCT_H
#define BLOCK_STRUCT_H

typedef struct block_struct
{
    /**
     * start: first entry of the block; color: color of the block; no_comm: 1 if the block does not depend on
     * communication; bt: boundary table (site and neighbor pairs).
     */
    int start, color, no_comm, *bt;
#ifdef CUDA_OPT
    /** Boundary table on the GPU. */
    int *bt_on_gpu;
#endif
} block_struct;

#endif // BLOCK_STRUCT_H
