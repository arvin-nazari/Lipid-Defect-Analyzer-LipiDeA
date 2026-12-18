"""
Performance summary at the end of every pipeline step.

main.py wraps each step in measure(step, title). When the step finishes,
three things show what it cost:

  - one short line on the terminal (both output modes),
  - a fuller block in run.log (on the terminal too when verbose is on),
  - results/performance_summary.txt, rewritten after every step, so it is
    there even when a later step fails.

What is measured, all in the pipeline process (not the supervisor):

  Wall time      time.perf_counter around the step.
  CPU time       user + system time of the pipeline process and of every
                 child process that finished during the step (pool workers,
                 the Step 3 mesh worker), from resource.getrusage. Divided
                 by the wall time it gives the cores kept busy on average.
  Peak memory    a background thread adds up the anonymous memory (the
                 data, not the loaded libraries) of the pipeline and all
                 its child processes every SAMPLE_INTERVAL seconds and
                 keeps the largest value. Each process counts its
                 proportional share (Pss_Anon in /proc/<pid>/smaps_rollup),
                 so a page a forked worker still shares with the pipeline
                 is counted once, not once per worker. This is the same
                 quantity the start-up estimates were measured with. A peak
                 shorter than the interval can be missed.
  Lowest free    the least memory the whole machine had available.
  Disk           size of the step's output folders after the step, and how
                 much they grew during it.

The start-up estimate for the step's memory (lib/estimate.py) is shown next
to the measured peak, which tells whether the estimate can be trusted for a
bigger run.

Linux gives every number. Without /proc (macOS) the memory numbers are
left out; without the resource module the CPU numbers are.
"""

from contextlib import contextmanager
from pathlib import Path
import os
import threading
import time

try:
    import resource
except ImportError:             # Windows
    resource = None

from . import diagnostics
from . import progress

SAMPLE_INTERVAL = 0.5           # seconds between memory samples
SUMMARY_NAME = "performance_summary.txt"
POOL_STEPS = (2, 5, 6, 7.2, 7.3)

GB = 1024.0 ** 3

# ==================================================
# Run-wide settings, set once by configure()
# ==================================================

_results_dir = None
_cpu_workers = 1
_frames = None
_outputs = {}                   # {step: [path, ...]}
_estimates = {}                 # {step: bytes}
_records = []                   # one dict per finished step, this session
_started = time.strftime("%Y-%m-%d %H:%M:%S")


def configure(results_dir, cpu_workers, frames=None, outputs=None, estimates=None):
    """Set what every step summary needs. Called once from main.py.

    results_dir: where performance_summary.txt goes.
    cpu_workers: the run's cpu_workers.
    frames:      frames in the trajectory, for the time per frame (or None).
    outputs:     {step: [file or folder the step writes, ...]}.
    estimates:   {step: estimated peak memory in bytes} from the start-up check.
    """
    global _results_dir, _cpu_workers, _frames, _outputs, _estimates
    _results_dir = None if results_dir is None else str(results_dir)
    _cpu_workers = max(1, int(cpu_workers))
    _frames = frames if frames else None
    _outputs = dict(outputs or {})
    _estimates = dict(estimates or {})


# ==================================================
# Small helpers
# ==================================================

def _cpu_seconds():
    """CPU seconds used so far by this process and its finished children, or None."""
    if resource is None:
        return None
    me = resource.getrusage(resource.RUSAGE_SELF)
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    return me.ru_utime + me.ru_stime + kids.ru_utime + kids.ru_stime


def _path_size(path):
    """(bytes, files) of a file or of everything under a folder; (0, 0) if missing."""
    path = str(path)
    if os.path.isfile(path):
        try:
            return os.path.getsize(path), 1
        except OSError:
            return 0, 0
    total = files = 0
    for root, _dirs, names in os.walk(path):
        for name in names:
            try:
                total += os.path.getsize(os.path.join(root, name))
                files += 1
            except OSError:
                pass
    return total, files


def _sizes(step):
    return {str(p): _path_size(p) for p in _outputs.get(step, ())}


def _bytes_text(n_bytes):
    if n_bytes is None:
        return "n/a"
    if abs(n_bytes) >= GB:
        return f"{n_bytes / GB:.2f} GB"
    if abs(n_bytes) >= 1024 ** 2:
        return f"{n_bytes / 1024 ** 2:.1f} MB"
    if abs(n_bytes) >= 1024:
        return f"{n_bytes / 1024:.0f} kB"
    return f"{int(n_bytes)} B"


def _time_text(seconds):
    if seconds is None:
        return "n/a"
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, sec = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f"{minutes} min {sec:02d} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"


def _step_text(step):
    return str(int(step)) if float(step).is_integer() else str(step)


def _short_path(path):
    """A path relative to the folder that holds results/, for display."""
    if _results_dir is None:
        return path
    root = os.path.dirname(_results_dir.rstrip(os.sep))
    try:
        rel = os.path.relpath(path, root)
    except ValueError:
        return path
    return path if rel.startswith("..") else rel


# ==================================================
# Memory sampler
# ==================================================

def _pss_anon_bytes(pid):
    """Proportional anonymous memory of one process (Linux 5.x+), or None where not available."""
    try:
        with open(f"/proc/{pid}/smaps_rollup", "r", encoding="ascii", errors="replace") as f:
            for line in f:
                if line.startswith("Pss_Anon:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _tree_memory(pids):
    """Memory of the process tree in bytes: Pss_Anon where the kernel has it, else private resident memory."""
    total = 0
    fallback = []
    for pid in pids:
        value = _pss_anon_bytes(pid)
        if value is None:
            fallback.append(pid)
        else:
            total += value
    if fallback:
        page = os.sysconf("SC_PAGE_SIZE")
        for pid in fallback:
            try:
                with open(f"/proc/{pid}/statm", "r") as f:
                    fields = f.read().split()
                total += max(0, int(fields[1]) - int(fields[2])) * page
            except (OSError, ValueError, IndexError):
                pass
    return total

class _Sampler(threading.Thread):
    """Keep the peak memory of this process tree and the lowest free memory while a step runs."""

    def __init__(self):
        super().__init__(name="lipidea-step-meter", daemon=True)
        self._stop_event = threading.Event()
        self.peak = None
        self.min_available = None
        self.max_processes = 0

    def sample(self):
        try:
            pids = diagnostics._process_tree(os.getpid())
            used = _tree_memory(pids) if pids else None
            available = diagnostics.available_memory_bytes()
        except Exception:
            return
        if pids:
            self.max_processes = max(self.max_processes, len(pids))
        if used is not None and (self.peak is None or used > self.peak):
            self.peak = used
        if available is not None and (self.min_available is None or available < self.min_available):
            self.min_available = available

    def run(self):
        while not self._stop_event.is_set():
            self.sample()
            self._stop_event.wait(SAMPLE_INTERVAL)

    def stop(self):
        self._stop_event.set()
        self.join(timeout=5)
        self.sample()


# ==================================================
# Measuring one step
# ==================================================

@contextmanager
def measure(step, title):
    """Measure one pipeline step and report it when the step finishes.

    Nothing is reported when the step raises: the failure report is what
    matters then. The step's exception is never changed.
    """
    before = _sizes(step)
    cpu0 = _cpu_seconds()
    sampler = _Sampler()
    sampler.sample()
    sampler.start()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        wall = time.perf_counter() - t0
        sampler.stop()
    # Only reached when the step finished without raising.
    try:
        cpu1 = _cpu_seconds()
        after = _sizes(step)
        record = {
            "step": step,
            "title": title,
            "wall": wall,
            "cpu": None if cpu0 is None or cpu1 is None else max(0.0, cpu1 - cpu0),
            "peak": sampler.peak,
            "min_available": sampler.min_available,
            "max_processes": sampler.max_processes,
            "estimate": _estimates.get(step),
            "outputs": [
                (path, size, files, size - before.get(path, (0, 0))[0])
                for path, (size, files) in after.items()
            ],
        }
        _records.append(record)
        _report(record)
        write_summary()
    except Exception as exc:
        # A failed measurement must never fail the run.
        print(f"[performance] could not summarize Step {_step_text(step)}: {exc!r}")


# ==================================================
# Reporting
# ==================================================

def _cores(record):
    if record["cpu"] is None or record["wall"] <= 0:
        return None
    return record["cpu"] / record["wall"]


def _per_frame(record):
    """Seconds per frame, for steps that work frame by frame."""
    if not _frames or record["step"] in (1, 7.1):
        return None
    return record["wall"] / _frames


def _detail_lines(record):
    step = record["step"]
    cores = _cores(record)
    usable = diagnostics.usable_cpu_count()
    lines = [f"Step {_step_text(step)} ({record['title']}) performance:"]

    wall = f"  Wall time    : {_time_text(record['wall'])}"
    per_frame = _per_frame(record)
    if per_frame is not None:
        wall += f" ({_time_text(per_frame)} per frame, {_frames} frames)"
    lines.append(wall)

    if cores is not None:
        cpu = (
            f"  CPU          : {_time_text(record['cpu'])} of CPU time, "
            f"{cores:.1f} core(s) busy on average ({usable} usable"
        )
        if step in POOL_STEPS:
            workers = min(_cpu_workers, usable)
            cpu += f", cpu_workers {_cpu_workers}; {100.0 * cores / workers:.0f}% of the workers' time"
        cpu += ")"
        lines.append(cpu)

    if record["peak"] is not None:
        mem = f"  Peak memory  : {_bytes_text(record['peak'])}"
        if record["estimate"]:
            mem += f" (start-up estimate {_bytes_text(record['estimate'])})"
        if record["max_processes"] > 1:
            mem += f", up to {record['max_processes']} processes"
        lines.append(mem)
    if record["min_available"] is not None:
        total = diagnostics.total_memory_bytes()
        free = f"  Lowest free  : {_bytes_text(record['min_available'])}"
        if total:
            free += f" of {_bytes_text(total)} on this machine"
        lines.append(free)

    for path, size, files, grew in record["outputs"]:
        if not files:
            continue
        lines.append(
            f"  Disk         : {_short_path(path)} is {_bytes_text(size)} in {files} file(s)"
            f" ({'+' if grew >= 0 else '-'}{_bytes_text(abs(grew))} during this step)"
        )
    return lines


def _short_line(record):
    parts = [_time_text(record["wall"])]
    cores = _cores(record)
    if cores is not None:
        parts.append(f"CPU {cores:.1f} cores avg")
    if record["peak"] is not None:
        mem = f"peak RAM {_bytes_text(record['peak'])}"
        if record["estimate"]:
            mem += f" (est. {_bytes_text(record['estimate'])})"
        parts.append(mem)
    grew = sum(g for _p, _s, files, g in record["outputs"] if files)
    if any(files for _p, _s, files, _g in record["outputs"]):
        parts.append(f"disk +{_bytes_text(max(0, grew))}")
    return "    " + " | ".join(parts)


def _report(record):
    """Short line on the terminal, full block in run.log (or on the terminal when verbose)."""
    print("")
    for line in _detail_lines(record):
        print(line)
    if not progress.is_verbose():
        progress.notice(_short_line(record))


def summary_lines():
    """The whole performance_summary.txt, as a list of lines."""
    header = (
        f"{'step':<5}{'name':<22}{'wall':>13}{'cpu time':>13}{'cores':>7}"
        f"{'peak RAM':>11}{'estimate':>11}{'disk +':>11}"
    )
    lines = [
        "==============================",
        "LipiDeA performance summary",
        "==============================",
        f"Run started:  {_started}",
        f"cpu_workers:  {_cpu_workers}; usable cores: {diagnostics.usable_cpu_count()}; "
        f"memory: {_bytes_text(diagnostics.total_memory_bytes())}",
        "Only the steps run in this session are listed.",
        "",
        header,
        "-" * len(header),
    ]
    total_wall = total_cpu = 0.0
    for r in _records:
        cores = _cores(r)
        grew = sum(g for _p, _s, files, g in r["outputs"] if files)
        lines.append(
            f"{_step_text(r['step']):<5}{r['title'][:21]:<22}{_time_text(r['wall']):>13}"
            f"{_time_text(r['cpu']):>13}{('n/a' if cores is None else f'{cores:.1f}'):>7}"
            f"{_bytes_text(r['peak']):>11}"
            f"{(_bytes_text(r['estimate']) if r['estimate'] else '-'):>11}"
            f"{_bytes_text(max(0, grew)):>11}"
        )
        total_wall += r["wall"]
        total_cpu += r["cpu"] or 0.0
    lines.append("-" * len(header))
    lines.append(f"{'total':<27}{_time_text(total_wall):>13}{_time_text(total_cpu):>13}")
    lines.append("")
    for r in _records:
        lines.extend(_detail_lines(r))
        lines.append("")
    return lines


def write_summary():
    """Write results/performance_summary.txt for the steps finished so far."""
    if _results_dir is None:
        return None
    path = Path(_results_dir) / SUMMARY_NAME
    path.write_text("\n".join(summary_lines()) + "\n", encoding="utf-8")
    return path
