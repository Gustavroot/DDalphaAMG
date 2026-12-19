/**
 * @file
 * NVTX ranges for Nsight Systems, or stubs when NVTX is disabled.
 */
#include "profiling.h"
#include <stddef.h>

#ifndef NVTX_DISABLE
#include <nvtx3/nvToolsExt.h>

/**
 * Starts an NVTX range with the given label.
 *
 * @param label label of the range
 * @return handle of the range
 */
RangeHandleType startProfilingRange(char const * label) {
    return nvtxRangeStartA(label);
}

/**
 * Ends an NVTX range.
 *
 * @param handle handle of the range
 */
void endProfilingRange(RangeHandleType handle) {
    nvtxRangeEnd(handle);
}

#else
// stub, so we can be agnostic to whether nvtx is available or not

/**
 * Stub without NVTX.
 *
 * @param label label of the range
 * @return NULL
 */
RangeHandleType startProfilingRange(char const * label) {
    return NULL;
}

/**
 * Stub without NVTX.
 *
 * @param handle handle of the range
 */
void endProfilingRange(RangeHandleType handle){
    return;
}
#endif  // NVTX_DISABLE
