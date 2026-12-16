"""Lightweight, always-on resource monitoring for AWS Batch jobs.

Motivation (2026-07-16): the a-Si LPA sweep's memory-edge investigation
found real value in watching a job's own peak RSS over time (it directly
distinguished a genuine OOM-adjacent stall from a healthy, progressing run,
something CloudWatch/ECS-level introspection couldn't answer given this
project's IAM role has no ecs:Describe*/ecs:List* permissions -- see
runs/2026-07-16_asi_lpa_production_timing_check_rbubp/ and the memwatch
job traces this session). Since sampling `resource.getrusage` (stdlib, no
new dependency) costs essentially nothing, there's no reason not to run
this on every job going forward -- but printing every sample to the
CloudWatch log (the first, ad-hoc version of this used earlier today)
spams the log for any job running more than a few minutes.

CURRENT-vs-PEAK gotcha (2026-07-18, found the hard way): `resource.getrusage(
).ru_maxrss` is the OS's own running MAXIMUM RSS the process has EVER
reached -- a monotonically non-decreasing counter for the process's whole
lifetime, not a snapshot of memory in use right now. A real multi-stage
job (a-Si vanilla-vs-zoom-vs-segmented campaign) demonstrated exactly why
this is a problem: `peak_rss_mib` climbed during an expensive early stage,
then sat PERFECTLY FLAT for the rest of the job even though later stages
freed most of that memory (`del`+`gc.collect()`) and used far less --
`ru_maxrss` cannot reflect that, by definition. This made it impossible to
tell, from the CSV alone, how much memory any individual LATER stage
actually needed once an earlier stage had already pushed the high-water
mark up -- exactly the "calibrate which stage costs what" use case this
monitor exists for. Fixed by also sampling genuine current usage, read
directly from `/proc/self/status`'s `VmRSS` field (Linux-native, no new
dependency -- every job this monitor ever runs in is a Linux Batch
container, so no cross-platform fallback is needed). `current_rss_mib` is
the column to actually look at for stage-by-stage calibration; `peak_rss_mib`
is kept alongside it as a cheap OS-level cross-check/backstop (its own
max across the whole run should still roughly match the true peak of the
`current_rss_mib` column), not the primary signal anymore.

This module separates the two audiences for the same data:
- A full-fidelity, in-memory record of every sample -- meant to be
  uploaded as part of the job's normal output payload (a CSV, alongside
  result.png/result.npz), so the complete trace is always archived and
  analyzable later, not just visible transiently in a CloudWatch log.
- A coarse, throttled stdout print (every `print_every_n` samples) purely
  as a human-readable heartbeat while watching `jonny-batch logs` live --
  not the source of truth.

CPU tracking (2026-07-19, added after a real question came up: is a job
actually using the multiple vCPUs it was allocated?). `angular_spectrum.py`
FFTs are single-threaded by default -- nothing in this project's history
had ever wrapped a call in `scipy.fft.set_workers(n)` to actually use more
than one core, and there was no way to SEE that from a job's own log
without this. `resource.getrusage(RUSAGE_SELF).ru_utime + ru_stime` is the
same no-new-dependency primitive already used for peak RSS, and on Linux
it sums CPU time across every THREAD in the process (not just the main
one) -- exactly what's needed to see multi-threaded work, since
`scipy.fft.set_workers` parallelizes via threads in this same process, not
subprocesses. Dividing a CPU-time delta by the matching wall-clock delta
gives a percentage that can exceed 100% (e.g. ~380% on 4 fully-busy cores)
-- the standard `top`-style calculation. Reported two ways: `cpu_percent`
in the CSV is the CUMULATIVE average since the monitor started (simple,
stable, always available from one cheap subtraction); the stdout heartbeat
ALSO shows a windowed figure (since the previous print), which reacts to
the current phase of a multi-stage job instead of being smoothed out by
everything that ran before it.

Usage:
    from resource_monitor import ResourceMonitor

    monitor = ResourceMonitor(sample_interval_s=5.0, print_every_n=6)  # print every 30s
    monitor.start()
    ... # do the actual work
    monitor.stop()
    s3.put_object(Bucket=bucket, Key=f"{prefix}/resource_monitor.csv",
                  Body=monitor.to_csv_bytes())

`stop()` should be called before the process exits (e.g. in a `finally`
block) so the background thread doesn't outlive the work it's monitoring --
harmless either way since it's a daemon thread, but cleaner.
"""
import io
import resource
import threading
import time


def _read_current_rss_kb():
    """Genuine CURRENT resident set size, in KiB, from `/proc/self/status`'s
    `VmRSS` field -- unlike `ru_maxrss`, this can go up AND down as memory
    is actually freed and reclaimed by the OS. Returns None (never raises)
    if `/proc/self/status` is unreadable or lacks a VmRSS line, so a
    monitoring thread never crashes a job over an introspection quirk --
    callers should treat None as "unavailable this sample", not zero.
    """
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    # format: "VmRSS:\t   12345 kB\n"
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


class ResourceMonitor:
    def __init__(self, sample_interval_s=5.0, print_every_n=6):
        self.sample_interval_s = sample_interval_s
        self.print_every_n = print_every_n
        # (elapsed_s, peak_rss_mib, current_rss_mib_or_None, cpu_time_s, cpu_percent_avg)
        self.samples = []
        self._stop_event = threading.Event()
        self._thread = None
        self._t_start = None

    def _run(self):
        n = 0
        prev_print_cpu_time = None
        prev_print_elapsed = 0.0
        while not self._stop_event.is_set():
            usage = resource.getrusage(resource.RUSAGE_SELF)
            peak_rss_kb = usage.ru_maxrss
            cpu_time_s = usage.ru_utime + usage.ru_stime  # sum across all threads (RUSAGE_SELF, Linux)
            current_rss_kb = _read_current_rss_kb()
            elapsed = time.time() - self._t_start
            peak_rss_mib = peak_rss_kb / 1024
            current_rss_mib = current_rss_kb / 1024 if current_rss_kb is not None else None
            cpu_percent_avg = 100.0 * cpu_time_s / elapsed if elapsed > 0 else None

            self.samples.append((elapsed, peak_rss_mib, current_rss_mib, cpu_time_s, cpu_percent_avg))
            n += 1
            if n % self.print_every_n == 0:
                # Windowed since the LAST PRINT (not the last raw sample) --
                # a stable ~print-cadence-sized average, reactive to the
                # current phase of a multi-stage job rather than smoothed
                # by everything that ran before it.
                if prev_print_cpu_time is not None and elapsed > prev_print_elapsed:
                    cpu_percent_window = 100.0 * (cpu_time_s - prev_print_cpu_time) / (elapsed - prev_print_elapsed)
                else:
                    cpu_percent_window = cpu_percent_avg
                current_str = f"{current_rss_mib:.1f}" if current_rss_mib is not None else "n/a"
                cpu_window_str = f"{cpu_percent_window:.0f}%" if cpu_percent_window is not None else "n/a"
                cpu_avg_str = f"{cpu_percent_avg:.0f}%" if cpu_percent_avg is not None else "n/a"
                print(f"[MEMWATCH] t={elapsed:7.1f}s current_rss={current_str} MiB "
                      f"(peak_ever={peak_rss_mib:.1f} MiB) cpu={cpu_window_str} (avg since start={cpu_avg_str}) "
                      f"({n} samples so far, printed every {self.print_every_n})", flush=True)
                prev_print_cpu_time = cpu_time_s
                prev_print_elapsed = elapsed
            self._stop_event.wait(self.sample_interval_s)

    def start(self):
        self._t_start = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=self.sample_interval_s + 1.0)
        if self.samples:
            final_elapsed, final_peak_mib, final_current_mib, _, final_cpu_avg = self.samples[-1]
            current_str = f"{final_current_mib:.1f}" if final_current_mib is not None else "n/a"
            cpu_avg_str = f"{final_cpu_avg:.0f}%" if final_cpu_avg is not None else "n/a"
            print(f"[MEMWATCH] final: t={final_elapsed:.1f}s current_rss={current_str} MiB "
                  f"(peak_ever={final_peak_mib:.1f} MiB) cpu_avg={cpu_avg_str} "
                  f"({len(self.samples)} samples total)", flush=True)

    def to_csv_bytes(self):
        buf = io.StringIO()
        buf.write("elapsed_s,peak_rss_mib,current_rss_mib,cpu_time_s,cpu_percent_avg\n")
        for elapsed, peak_mib, current_mib, cpu_time_s, cpu_percent_avg in self.samples:
            current_str = f"{current_mib:.2f}" if current_mib is not None else ""
            cpu_avg_str = f"{cpu_percent_avg:.2f}" if cpu_percent_avg is not None else ""
            buf.write(f"{elapsed:.2f},{peak_mib:.2f},{current_str},{cpu_time_s:.3f},{cpu_avg_str}\n")
        return buf.getvalue().encode("utf-8")
