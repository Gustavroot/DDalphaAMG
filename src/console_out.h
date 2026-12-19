/**
 * @file
 * Output helpers: printf0 (rank 0, master thread), warning0, error0 (prints and aborts) and printf00.
 */
#ifndef CONSOLE_OUT_H
#define CONSOLE_OUT_H

#include <stdarg.h>

#include "threading.h"
#include "global_struct.h"

/**
 * printf on rank 0, master thread only (if g.print >= 0).
 *
 * @param format printf format
 */
static inline void printf0(char const *format, ...)
{
    START_MASTER(no_threading)
    if (g.my_rank == 0 && g.print >= 0)
    {
        va_list argpt;
        va_start(argpt, format);
        vprintf(format, argpt);
#ifdef WRITE_LOGFILE
        vfprintf(g.logfile, format, argpt);
        fflush(g.logfile);
#endif
        va_end(argpt);
        fflush(0);
    }
    END_MASTER(no_threading)
}

/**
 * Prints a warning (in red) on rank 0.
 *
 * @param format printf format
 */
static inline void warning0(char const *format, ...)
{
    if (g.my_rank == 0 && g.print >= 0)
    {
        printf("\x1b[31mwarning: ");
        va_list argpt;
        va_start(argpt, format);
        vprintf(format, argpt);
#ifdef WRITE_LOGFILE
        vfprintf(g.logfile, format, argpt);
        fflush(g.logfile);
#endif
        va_end(argpt);
        printf("\x1b[0m");
        fflush(0);
    }
}

/**
 * Prints an error message (in red) on rank 0 and aborts all processes.
 *
 * @param format printf format
 */
static inline void error0(char const *format, ...)
{
    if (g.my_rank == 0)
    {
        printf("\x1b[31merror: ");
        va_list argpt;
        va_start(argpt, format);
        vprintf(format, argpt);
#ifdef WRITE_LOGFILE
        vfprintf(g.logfile, format, argpt);
        fflush(g.logfile);
#endif
        va_end(argpt);
        printf("\x1b[0m");
        fflush(0);
        // exit non-gracefully
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

/**
 * printf on rank 0 from any thread (if g.print >= 0).
 *
 * @param format printf format
 */
static inline void printf00(char const *format, ...)
{
    if (g.my_rank == 0 && g.print >= 0)
    {
        va_list argpt;
        va_start(argpt, format);
        vprintf(format, argpt);
#ifdef WRITE_LOGFILE
        vfprintf(g.logfile, format, argpt);
        fflush(g.logfile);
#endif
        va_end(argpt);
        fflush(0);
    }
}

#endif // CONSOLE_OUT_H
