/*
 * 00-hello.c - lesson 0: run code on the cDSP and get results back.
 *
 *     make 00-hello-run
 *
 * run_main_on_hexagon loads this .so into a process (PD) on the cDSP and
 * calls main(). Three things every later lesson relies on:
 *
 *   1. Output. stdio on the DSP goes through FastRPC to the Linux file
 *      system, so fopen("output.txt") works, but the file only appears
 *      on Linux after fclose. LOG() in hexkit.h writes to output.txt AND
 *      to the system journal through FARF, which shows up at once:
 *          journalctl -f | grep CDSP0
 *      If a program hangs the DSP, the journal shows the last step reached.
 *   2. Time. qurt_sysclock_get_hw_ticks() counts at 19.2 MHz; ticks() and
 *      MS() in hexkit.h wrap it. The check below sleeps for 1 s.
 *   3. The machine. The architecture version tells you which manual and
 *      which HMX features apply (this board: v75).
 */
#include "hexkit.h"

int main(void)
{
    hk_log_open("output.txt");

    qurt_arch_version_t vers;
    if (qurt_sysenv_get_arch_version(&vers) == 0)
        LOG("Architecture version = 0x%x\n", vers.arch_version);

    unsigned long long a = qurt_sysclock_get_hw_ticks();
    qurt_timer_sleep(1000000);                          /* 1 s, in microseconds */
    unsigned long long b = qurt_sysclock_get_hw_ticks();
    LOG("hw ticks in a 1 s sleep = %llu (expect ~19200000), MS() says %.1f ms  %s\n",
        b - a, MS(b - a), hk_pass(fabs(MS(b - a) - 1000.0) < 10.0));

    /* the cost of one LOG line, for reference: it is a FastRPC round trip */
    unsigned long long t0 = ticks();
    LOG("(timing this line)\n");
    LOG("one LOG line took %.3f ms; keep LOG out of timed loops\n", MS(ticks() - t0));

    LOG("Done (%d failures)\n", hk_failures);
    hk_log_close();
    return hk_failures != 0;
}
