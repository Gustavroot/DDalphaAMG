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
 * Setup status of the library interface (gauge updates since the last setup and setup update).
 */

#ifndef DDaplhaAMG_SETUP_STATUS_H
#define DDaplhaAMG_SETUP_STATUS_H

/** Setup status of the library interface. */
typedef struct dd_alpha_amg_setup_status {
    /** Gauge updates since the last setup. */
    int gauge_updates_since_last_setup;
    /** Gauge updates since the last setup update. */
    int gauge_updates_since_last_setup_update;
} dd_alpha_amg_setup_status;

#endif // DDaplhaAMG_SETUP_STATUS_H
