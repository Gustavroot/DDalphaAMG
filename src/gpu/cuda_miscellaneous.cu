/**
 * @file
 * Properties of the CUDA device.
 */
#include <mpi.h>
#include "global_struct.h"

/**
 * Reads the properties of the device g.device_id; stores its warp size in g.warp_size.
 */
extern "C" void get_device_properties() {
  cudaDeviceProp devProp;
  cudaGetDeviceProperties( &devProp, g.device_id );
  g.warp_size = devProp.warpSize;
}
