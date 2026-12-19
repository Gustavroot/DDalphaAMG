/**
 * @file
 * Declaration of the proxy of the setup of the Wilson-Dirac operator (dirac_proxy.c).
 */
#ifndef DIRAC_PROXY_H
#define DIRAC_PROXY_H

#include "complex_types_double.h"
#include "level_struct.h"

void dirac_setup( config_double hopp, config_double clover, level_struct *l );

#endif // DIRAC_PROXY_H
