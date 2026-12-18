"""
Failure diagnostics: say what went wrong, where, and what to try.

A run can end in three ways, and each needs a different kind of handling:

  Python exception   The pipeline process is still alive and knows what
                     happened. main.py's main() hands the exception to
                     handle_failure() here, which classifies it.
  Killed by signal   (-9 out of memory, -11 segfault, -15 scheduler, ...)
                     The process is gone and cannot explain itself. A small
                     supervisor process (supervise(), below) stays alive,
                     watches memory while the pipeline runs, and translates
                     the death afterwards.
  Helper died        A pool worker or the Step-3 mesh worker was killed.
                     The pipeline sees BrokenProcessPool / WorkerDied and
                     handle_failure() treats it like a kill.

Process layout of a normal run:

    supervisor (this module, standard library only, a few MB)
      └── pipeline (main.py, all heavy imports)
            ├── Step-3 mesh worker (subprocess, one at a time)
            └── pool workers (Steps 2, 5, 6, 7.2, 7.3)

Files written to results/:

    run_status.json    breadcrumb: current step, frame, and any recorded error
    memory_usage.csv   memory over time (supervisor, Linux only)
    debug_report.txt   on failure only: everything needed for a bug report
    crash_traces.log   on a segfault/abort only: the Python line that was running

Set LIPIDEA_NO_SUPERVISOR=1 (or pass --no-supervisor) to run the pipeline
directly, e.g. under a debugger. Failure reports still work for Python
exceptions; only the memory evidence and the kill translation are lost.

Standard library only: the supervisor imports this file and nothing heavy.
"""

from pathlib import Path
import atexit
import difflib
import errno
import faulthandler
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback

from . import estimate
from . import progress
from .utilities import cfg_path, get_value, load_input_file

# ==================================================
# Constants
# ==================================================

SUPERVISED_ENV = "LIPIDEA_SUPERVISED"
NO_SUPERVISOR_ENV = "LIPIDEA_NO_SUPERVISOR"
PARENT_PID_ENV = "LIPIDEA_PARENT_PID"       # set by whoever starts a LipiDeA child process

EXIT_FAILED = 1                 # failure recorded in run_status.json, not printed yet
EXIT_REPORTED = 3               # failure already printed by the pipeline itself
EXIT_INTERRUPTED = 130          # Ctrl-C, shell convention (128 + SIGINT)

STATUS_NAME = "run_status.json"
MEMORY_CSV_NAME = "memory_usage.csv"
DEBUG_REPORT_NAME = "debug_report.txt"
CRASH_TRACE_NAME = "crash_traces.log"
RUN_LOG_NAME = "run.log"
FAILED_MARKER = "===== run failed ====="    # precedes the traceback in run.log
RESULTS_DIR_NAME = "results"

TEMP_FRAMES_PREFIX = "lipidea_tmp_frames_"
_TILED_TEMP_NAME = re.compile(r"^tiled_[a-z0-9_]{8}\.pdb$")   # Step 2 mkstemp files

MEMORY_SAMPLE_INTERVAL = 2.0    # seconds between memory samples
MEMORY_WRITE_INTERVAL = 10.0    # seconds between memory_usage.csv rows
LOW_MEMORY_FRACTION = 0.10      # warn when less than this share of RAM is free
STATUS_WRITE_INTERVAL = 1.0     # seconds; throttle for non-forced status writes

PACKAGES = ("numpy", "scipy", "matplotlib", "MDAnalysis", "open3d", "pymeshlab", "numba")

# Steps that skip finished frames by themselves when rerun.
FRAME_RESUME_STEPS = (3, 4, 7.3)
# Steps whose memory use scales with cpu_workers.
POOL_STEPS = (2, 5, 6, 7.2, 7.3)

GB = 1024.0 ** 3


# ==================================================
# Exceptions
# ==================================================

class WorkerDied(RuntimeError):
    """A helper process ended without a Python error: it was killed or it crashed.

    what:       short name of the helper, e.g. "the mesh worker".
    returncode: subprocess return code (negative = killed by that signal).
    restarts:   how many automatic restarts were already used up.
    """

    def __init__(self, what, returncode, restarts=0):
        self.what = str(what)
        self.returncode = int(returncode)
        self.restarts = int(restarts)
        super().__init__(f"{self.what} ended with return code {self.returncode}")


class AtomCsvNeedsFix(Exception):
    """results/atom_info.csv has rows Step 4 cannot use (UNKNOWN atom_type, no radius, bad flag).

    Raised by main.py right after Step 1, or before Step 2 when a run
    resumes past Step 1. Not a crash: the report tells the user which rows
    to fix and to resume from Step 2.

    csv_path: the atom_info.csv that was checked.
    lines:    one text line per problem row (prep.format_atom_csv_problems).
    n_rows:   how many rows have a problem.
    """

    def __init__(self, csv_path, lines, n_rows):
        self.csv_path = str(csv_path)
        self.lines = [str(line) for line in lines]
        self.n_rows = int(n_rows)
        super().__init__(f"{self.n_rows} row(s) of {self.csv_path} cannot be used yet")


class AlreadyReported(Exception):
    """A helper process already recorded the failure in run_status.json. Do not record it again."""


class StartupProblems(ValueError):
    """The start-up check found problems that would stop the run later. Nothing has run yet.

    Raised by run_preflight (bad settings, a run that cannot fit in memory)
    and by main.py when the input file itself is missing. The report lists
    every problem at once, so they can all be fixed before the next try.

    problems: list of texts, each naming the setting it is about.
    """

    def __init__(self, problems, config_name="input.in"):
        self.problems = [str(p) for p in problems]
        self.config_name = str(config_name)
        if len(self.problems) == 1:
            text = self.problems[0]
        else:
            text = f"{len(self.problems)} problems found before the run started:\n" + "\n".join(
                f"- {p}" for p in self.problems
            )
        super().__init__(text)


# ==================================================
# Small readers
# ==================================================

def _read_text(path):
    """Return a small file's text, or None if it cannot be read."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _gb(n_bytes):
    """Format a byte count as GB (MB below 1 GB), or 'unknown' for None."""
    if n_bytes is None:
        return "unknown"
    if n_bytes < GB:
        return f"{n_bytes / 1024.0 ** 2:.0f} MB"
    return f"{n_bytes / GB:.1f} GB"


def _signal_name(signum):
    try:
        return signal.Signals(signum).name
    except ValueError:
        return f"signal {signum}"


def signal_from_returncode(returncode):
    """Return the signal number behind a return code, or None for a plain exit.

    Covers both forms: the negative number subprocess reports, and the
    shell convention of 128 + signal.
    """
    if returncode is None:
        return None
    if returncode < 0:
        return -returncode
    if 128 < returncode < 128 + 65:
        return returncode - 128
    return None


# ==================================================
# Run status (breadcrumbs)
# ==================================================
# The pipeline writes where it is to results/run_status.json as it goes. A
# killed process cannot say what it was doing, so this file is what the
# supervisor reads afterwards.

_results_dir = None
_log_path = None
_verbose = True
_worker = False
_status = {}
_status_last_write = 0.0
_crash_trace_file = None


def status_path(results_dir):
    return os.path.join(str(results_dir), STATUS_NAME)


def read_status(results_dir):
    """Return the run status dict, or {} if there is none or it is unreadable."""
    if results_dir is None:
        return {}
    text = _read_text(status_path(results_dir))
    if not text:
        return {}
    try:
        data = json.loads(text)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _write_status(force=True):
    """Write the status file atomically. Never raises: a breadcrumb must not take the run down."""
    global _status_last_write

    if _results_dir is None:
        return False

    now = time.time()
    if not force and (now - _status_last_write) < STATUS_WRITE_INTERVAL:
        return False

    _status["updated"] = now
    _status["pid"] = os.getpid()
    path = status_path(_results_dir)
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_status, f)
        os.replace(tmp, path)
    except OSError:
        return False

    _status_last_write = now
    return True


def configure(results_dir, config_path=None, log_path=None, verbose=True, worker=False, settings=None):
    """Turn diagnostics on for this process. Called once, from main.py.

    results_dir: the run's results folder (must exist).
    log_path:    results/run.log, where tracebacks go when verbose is off.
    worker:      True in the Step-3 mesh worker, which continues the
                 pipeline's status file instead of starting a new one.
    settings:    small dict of values the failure report quotes back
                 (cpu_workers, ...).
    """
    global _results_dir, _log_path, _verbose, _worker, _status

    _results_dir = str(results_dir)
    _log_path = None if log_path is None else str(log_path)
    _verbose = bool(verbose)
    _worker = bool(worker)

    if _worker:
        _status = read_status(_results_dir)
        _status.pop("error", None)
    else:
        _status = {
            "state": "running",
            "started": time.time(),
            "config": None if config_path is None else str(config_path),
            "verbose": _verbose,
            "settings": dict(settings or {}),
            "step": None,
            "title": None,
        }
    _write_status()

    progress.on_step = set_step
    progress.on_count = _on_count

    enable_crash_traces(_results_dir)

    # Only when a LipiDeA process started this one (the supervisor, or the
    # pipeline for the mesh worker). A run started straight from a shell
    # must outlive that shell (nohup, a closed SSH session).
    parent = os.environ.get(PARENT_PID_ENV, "")
    if parent.isdigit():
        exit_when_parent_dies(int(parent))


def set_step(step, title):
    """Record that a pipeline step has started."""
    _status.update(step=step, title=title, frame=None, done=None, total=None)
    _write_status()


def checkpoint(frame):
    """Record the frame a serial step (3, 4) is about to work on."""
    _status["frame"] = None if frame is None else int(frame)
    _write_status()


def _on_count(done, total):
    """progress.py hook: jobs finished so far in the current step."""
    _status.update(done=done, total=total)
    _write_status(force=False)


def note_temp_dir(path):
    """Record the split-frame temp folder, so the supervisor can delete it after a kill."""
    _status["temp_dir"] = None if path is None else str(path)
    _write_status()


def mark_finished(state="finished"):
    """Record a clean end ("finished", or "checked" after --check)."""
    _status["state"] = state
    _write_status()


def worker_reported_failure():
    """True if a helper process has just written an error into the status file."""
    return bool(read_status(_results_dir).get("error"))


# ==================================================
# Process hygiene
# ==================================================

def enable_crash_traces(results_dir):
    """Make a segfault/abort leave the running Python line in results/crash_traces.log.

    A file, not stderr: Step 3 restarts silently after a segfault, and a
    traceback on the terminal would break the progress bar every time.
    """
    global _crash_trace_file

    try:
        _crash_trace_file = open(os.path.join(str(results_dir), CRASH_TRACE_NAME), "a", encoding="utf-8")
        faulthandler.enable(file=_crash_trace_file, all_threads=True)
    except (OSError, ValueError, RuntimeError):
        _crash_trace_file = None
        return

    # The supervisor removes the file when it stayed empty. Without one
    # (--check, --no-supervisor) this process has to do it itself.
    if os.environ.get(SUPERVISED_ENV, "") != "1":
        atexit.register(_remove_empty_crash_trace, str(results_dir))


def default_sigterm():
    """Let SIGTERM end this process at once again (the operating system's default).

    Importing MDAnalysis imports gsd, and gsd replaces the SIGTERM handler
    with sys.exit(1). Python runs that handler only when the main thread
    gets back to Python code. The main thread is usually waiting, on a pool
    of workers or on the Step-3 mesh worker, so a `kill` was acted on hours
    later and the report then blamed a Python error. With the default back,
    the process ends right away and the supervisor reports "asked to stop
    (SIGTERM)", the same way it reports a kill -9.

    Call it after the heavy imports. Only the main thread may change a
    signal handler; anywhere else this does nothing.
    """
    if not hasattr(signal, "SIGTERM"):
        return
    try:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    except (OSError, ValueError):
        pass


def exit_when_parent_dies(parent_pid, poll_seconds=2.0):
    """Exit this process once parent_pid is no longer its parent. Also the pool-worker initializer.

    Without this, killing the pipeline (kill -9, out of memory) leaves its
    pool workers and the mesh worker running forever, each holding memory.
    A watcher thread is used instead of Linux's PR_SET_PDEATHSIG so that the
    same code works on macOS.

    parent_pid is passed in by the parent rather than read here with
    os.getppid(): a worker that is still starting up when its parent dies
    would otherwise record its new parent and wait forever.

    As the pool initializer it also gives a worker the default SIGTERM back
    (default_sigterm), in case the worker imported MDAnalysis itself.
    """
    default_sigterm()
    parent = int(parent_pid)

    def watch():
        while True:
            if os.getppid() != parent:
                os._exit(1)
            time.sleep(poll_seconds)

    threading.Thread(target=watch, name="lipidea-parent-watch", daemon=True).start()


def remove_stale_temp_frames(output_root, prepared_dir=None):
    """Delete temporary files left behind by an earlier run that was killed.

    Two kinds, both only ever written by LipiDeA:
      - split-frame folders (TEMP_FRAMES_PREFIX) next to the input PDB;
      - Step 2's intermediate tiled frames in pdb_files/ (tempfile.mkstemp
        names: "tiled_" + 8 random characters + ".pdb"; see
        process_one_pdb in lib/prep.py). Each one holds a whole frame
        tiled 3x3, so a few of them add up.

    Returns: list of the paths removed.
    """
    removed = []
    try:
        names = sorted(os.listdir(str(output_root)))
    except OSError:
        names = []

    for name in names:
        path = os.path.join(str(output_root), name)
        if name.startswith(TEMP_FRAMES_PREFIX) and os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
            removed.append(path)

    if prepared_dir is not None:
        try:
            names = sorted(os.listdir(str(prepared_dir)))
        except OSError:
            names = []
        for name in names:
            path = os.path.join(str(prepared_dir), name)
            if _TILED_TEMP_NAME.match(name) and os.path.isfile(path):
                try:
                    os.remove(path)
                    removed.append(path)
                except OSError:
                    pass
    return removed


# ==================================================
# Machine facts
# ==================================================

def total_memory_bytes():
    try:
        return int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return None


def _meminfo():
    """Return /proc/meminfo as {name: bytes}, or {} where there is no /proc (macOS)."""
    text = _read_text("/proc/meminfo")
    info = {}
    if not text:
        return info
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            try:
                info[parts[0][:-1]] = int(parts[1]) * 1024
            except ValueError:
                pass
    return info


def available_memory_bytes():
    return _meminfo().get("MemAvailable")


def usable_cpu_count():
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _system_oom_kills():
    """Kernel out-of-memory kills since boot (Linux, /proc/vmstat), or None."""
    text = _read_text("/proc/vmstat")
    if not text:
        return None
    for line in text.splitlines():
        if line.startswith("oom_kill "):
            try:
                return int(line.split()[1])
            except (IndexError, ValueError):
                return None
    return None


def _cgroup_memory():
    """Find the memory limit this process runs under, if any.

    A job scheduler (SLURM) or a container limits memory through a cgroup.
    The machine can then have plenty of free RAM while the job is still
    killed for memory, so the limit has to be read separately.

    Returns: dict with
        limit        bytes, or None when unlimited / unknown
        usage_file   file holding the limited group's current usage, or None
        events_file  file holding this process's cgroup OOM-kill count, or None
    """
    info = {"limit": None, "usage_file": None, "events_file": None}
    text = _read_text("/proc/self/cgroup")
    if not text:
        return info

    v2_path = None
    v1_path = None
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        if parts[0] == "0" and parts[1] == "":
            v2_path = parts[2]
        elif "memory" in parts[1].split(","):
            v1_path = parts[2]

    if v2_path is not None and os.path.isdir("/sys/fs/cgroup"):
        root = "/sys/fs/cgroup"
        leaf = os.path.normpath(root + "/" + v2_path)
        if os.path.isfile(os.path.join(leaf, "memory.events")):
            info["events_file"] = os.path.join(leaf, "memory.events")
        # The limit may sit on any ancestor; the smallest one is what binds.
        node = leaf
        while node.startswith(root):
            raw = (_read_text(os.path.join(node, "memory.max")) or "").strip()
            if raw.isdigit() and (info["limit"] is None or int(raw) < info["limit"]):
                info["limit"] = int(raw)
                info["usage_file"] = os.path.join(node, "memory.current")
            if node == root:
                break
            node = os.path.dirname(node)
        return info

    if v1_path is not None:
        base = os.path.normpath("/sys/fs/cgroup/memory/" + v1_path)
        raw = (_read_text(os.path.join(base, "memory.limit_in_bytes")) or "").strip()
        total = total_memory_bytes()
        if raw.isdigit() and (total is None or int(raw) < total):
            info["limit"] = int(raw)
            info["usage_file"] = os.path.join(base, "memory.usage_in_bytes")
        if os.path.isfile(os.path.join(base, "memory.oom_control")):
            info["events_file"] = os.path.join(base, "memory.oom_control")
    return info


def _cgroup_oom_kills(events_file):
    if not events_file:
        return None
    for line in (_read_text(events_file) or "").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "oom_kill" and parts[1].isdigit():
            return int(parts[1])
    return None


def _read_int_file(path):
    raw = (_read_text(path) or "").strip() if path else ""
    return int(raw) if raw.isdigit() else None


def _process_tree(root_pid):
    """PIDs of root_pid and every descendant (Linux /proc scan). Empty without /proc."""
    children = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return []

    for name in names:
        if not name.isdigit():
            continue
        text = _read_text(f"/proc/{name}/stat")
        if not text:
            continue
        try:
            # The command name sits in parentheses and may contain spaces.
            ppid = int(text.rsplit(")", 1)[1].split()[1])
        except (IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(name))

    tree = []
    stack = [int(root_pid)]
    while stack:
        pid = stack.pop()
        tree.append(pid)
        stack.extend(children.get(pid, ()))
    return tree


def _tree_memory_bytes(root_pid):
    """Memory held by root_pid and its descendants, or None without /proc.

    Sums each process's private (non-file-backed) resident memory. Library
    code shared between workers is left out, so eight idle workers are not
    counted as eight copies of numpy.
    """
    pids = _process_tree(root_pid)
    if not pids:
        return None

    page = os.sysconf("SC_PAGE_SIZE")
    total = 0
    for pid in pids:
        fields = (_read_text(f"/proc/{pid}/statm") or "").split()
        if len(fields) >= 3:
            try:
                total += max(0, int(fields[1]) - int(fields[2])) * page
            except ValueError:
                pass
    return total


def scheduler_job():
    """Return (scheduler name, job id) when running inside a batch job, else None."""
    for name, var in (("SLURM", "SLURM_JOB_ID"), ("PBS", "PBS_JOBID"),
                      ("LSF", "LSB_JOBID"), ("SGE", "JOB_ID")):
        if os.environ.get(var):
            return name, os.environ[var]
    return None


def _is_ram_backed(path):
    """True if path sits on a RAM-backed file system (tmpfs/ramfs). Linux only."""
    best = ("", "")
    try:
        real = os.path.realpath(str(path))
    except OSError:
        return False
    for line in (_read_text("/proc/mounts") or "").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mount = parts[1]
        if (real == mount or real.startswith(mount.rstrip("/") + "/")) and len(mount) > len(best[0]):
            best = (mount, parts[2])
    return best[1] in {"tmpfs", "ramfs"}


# ==================================================
# Memory monitor (supervisor side)
# ==================================================

class MemoryMonitor(threading.Thread):
    """Sample memory while the pipeline runs, from the supervisor process.

    Records, overall and per pipeline step: the peak memory held by LipiDeA's
    processes and the lowest free memory seen on the machine. Also reads the
    out-of-memory-kill counters before and after, which is what turns
    "probably memory" into "memory, confirmed".

    Everything here is best effort. On a system without /proc the samples
    are empty and summary() says so.
    """

    def __init__(self, root_pid, results_dir):
        super().__init__(name="lipidea-memory-monitor", daemon=True)
        self.root_pid = int(root_pid)
        self.results_dir = results_dir
        self._stop_event = threading.Event()
        self._t0 = time.time()
        self._last_write = 0.0
        self._last_written_used = 0
        self._warned_steps = set()
        self._csv_started = False

        self.total = total_memory_bytes()
        self.cgroup = _cgroup_memory()
        self.oom_system_start = _system_oom_kills()
        self.oom_cgroup_start = _cgroup_oom_kills(self.cgroup["events_file"])

        self.peak = None            # bytes, LipiDeA processes
        self.peak_step = None
        self.min_available = None   # bytes, whole machine
        self.cgroup_peak = None     # bytes, the limited group
        self.last_available = None
        self.last_sample_time = None
        self.per_step = {}          # {step: {"title", "peak", "min_available"}}

    def stop(self):
        self._stop_event.set()

    def run(self):
        while not self._stop_event.is_set():
            try:
                self._sample()
            except Exception:
                # A monitoring hiccup must never affect the run.
                pass
            self._stop_event.wait(MEMORY_SAMPLE_INTERVAL)

    def _sample(self):
        used = _tree_memory_bytes(self.root_pid)
        available = available_memory_bytes()
        cgroup_used = _read_int_file(self.cgroup["usage_file"])
        if used is None and available is None:
            return

        status = read_status(self.results_dir)
        step = status.get("step")
        frame = status.get("frame")

        self.last_available = available
        self.last_sample_time = time.time()

        if used is not None and (self.peak is None or used > self.peak):
            self.peak = used
            self.peak_step = step
        if available is not None and (self.min_available is None or available < self.min_available):
            self.min_available = available
        if cgroup_used is not None and (self.cgroup_peak is None or cgroup_used > self.cgroup_peak):
            self.cgroup_peak = cgroup_used

        if step is not None:
            rec = self.per_step.setdefault(
                str(step), {"title": status.get("title"), "peak": None, "min_available": None}
            )
            if used is not None and (rec["peak"] is None or used > rec["peak"]):
                rec["peak"] = used
            if available is not None and (rec["min_available"] is None or available < rec["min_available"]):
                rec["min_available"] = available

        low = self._warn_if_low(step, status.get("title"), available, cgroup_used)
        self._write_row(step, frame, used, available, cgroup_used, urgent=low)

    def _warn_if_low(self, step, title, available, cgroup_used):
        """Say so on the terminal, once per step, while the run is still alive.

        Returns: True while memory is low, warned about or not.
        """
        message = None
        if available is not None and self.total and available < LOW_MEMORY_FRACTION * self.total:
            message = f"only {_gb(available)} of {_gb(self.total)} is free"
        limit = self.cgroup["limit"]
        if cgroup_used is not None and limit and cgroup_used > (1.0 - LOW_MEMORY_FRACTION) * limit:
            message = f"{_gb(cgroup_used)} of this job's {_gb(limit)} memory limit is in use"
        if message is None:
            return False
        if step in self._warned_steps:
            return True

        self._warned_steps.add(step)
        where = f" during Step {step} ({title})" if step is not None else ""
        sys.stderr.write(
            f"\nWARNING: Memory is running low{where}: {message}. "
            "If the run is killed next, this is why.\n"
        )
        sys.stderr.flush()
        return True

    def _write_row(self, step, frame, used, available, cgroup_used, urgent=False):
        """Append one row to memory_usage.csv.

        Normally every MEMORY_WRITE_INTERVAL seconds. A row is written at
        once when memory is low or use has jumped, because those are the
        rows that matter if the whole job is killed a moment later.
        """
        now = time.time()
        jumped = used is not None and used > 1.10 * self._last_written_used + 0.1 * GB
        if not (urgent or jumped) and (now - self._last_write) < MEMORY_WRITE_INTERVAL:
            return
        if self.results_dir is None or not os.path.isdir(self.results_dir):
            return

        self._last_write = now
        self._last_written_used = used or 0
        path = os.path.join(self.results_dir, MEMORY_CSV_NAME)
        limit = self.cgroup["limit"]

        def cell(n_bytes):
            return "" if n_bytes is None else f"{n_bytes / GB:.3f}"

        try:
            with open(path, "a" if self._csv_started else "w", encoding="utf-8") as f:
                if not self._csv_started:
                    f.write(
                        "time,elapsed_s,step,frame,lipidea_gb,system_available_gb,"
                        "job_memory_gb,job_limit_gb\n"
                    )
                    self._csv_started = True
                f.write(
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')},{now - self._t0:.0f},"
                    f"{'' if step is None else step},{'' if frame is None else frame},"
                    f"{cell(used)},{cell(available)},"
                    f"{cell(cgroup_used if limit else None)},{cell(limit)}\n"
                )
        except OSError:
            pass

    def summary(self):
        """Everything the failure report needs, as one plain dict."""
        oom_system_end = _system_oom_kills()
        oom_cgroup_end = _cgroup_oom_kills(self.cgroup["events_file"])

        def delta(start, end):
            return None if start is None or end is None else max(0, end - start)

        # The kernel's own high-water mark for the limited group, where it
        # keeps one: exact, unlike a peak caught between two samples.
        limit_peak = self.cgroup_peak
        usage_file = self.cgroup["usage_file"]
        if usage_file and usage_file.endswith("memory.current"):
            exact = _read_int_file(usage_file[: -len("current")] + "peak")
            if exact is not None:
                limit_peak = exact if limit_peak is None else max(exact, limit_peak)

        return {
            "total": self.total,
            "peak": self.peak,
            "peak_step": self.peak_step,
            "min_available": self.min_available,
            "last_available": self.last_available,
            "seconds_since_sample": (
                None if self.last_sample_time is None else time.time() - self.last_sample_time
            ),
            "limit": self.cgroup["limit"],
            "limit_peak": limit_peak,
            "oom_system": delta(self.oom_system_start, oom_system_end),
            "oom_cgroup": delta(self.oom_cgroup_start, oom_cgroup_end),
            "per_step": self.per_step,
        }


def memory_verdict(mem):
    """Decide whether memory was the cause, from the monitor's summary.

    Returns: one of
        "confirmed"  an out-of-memory killer fired during the run
        "likely"     memory was nearly exhausted when the run stopped
        "unlikely"   plenty of memory was free at the last sample
        "unknown"    nothing was measured (no monitor, or no /proc)
    """
    if not mem:
        return "unknown"
    if (mem.get("oom_system") or 0) > 0 or (mem.get("oom_cgroup") or 0) > 0:
        return "confirmed"

    total = mem.get("total")
    low = mem.get("min_available")
    limit = mem.get("limit")
    limit_peak = mem.get("limit_peak")

    if limit and limit_peak is not None and limit_peak >= 0.90 * limit:
        return "likely"
    if low is None or not total:
        return "unknown"
    # Userspace killers (systemd-oomd, earlyoom) act well before the kernel
    # does and leave its counter untouched, so "nearly full" already counts.
    if low < LOW_MEMORY_FRACTION * total:
        return "likely"
    if low >= 0.20 * total:
        return "unlikely"
    return "unknown"


def memory_evidence_lines(mem):
    """Human-readable memory facts for the failure report."""
    if not mem:
        return ["Memory was not monitored in this run."]

    lines = []
    if (mem.get("oom_cgroup") or 0) > 0:
        lines.append("The out-of-memory killer fired inside this job's memory limit during the run.")
    elif (mem.get("oom_system") or 0) > 0:
        lines.append("The kernel's out-of-memory killer fired during the run.")

    if mem.get("limit"):
        # Under a limit only the limit matters, and its own counter is exact.
        lines.append(
            f"This run is limited to {_gb(mem['limit'])} of memory (job or container limit) "
            f"and reached {_gb(mem.get('limit_peak'))}."
        )
        return lines

    if mem.get("peak") is not None:
        at = f" (Step {mem['peak_step']})" if mem.get("peak_step") is not None else ""
        lines.append(f"LipiDeA's processes held about {_gb(mem['peak'])} at their peak{at}.")
    if mem.get("min_available") is not None:
        lines.append(
            f"Free memory on this machine fell to {_gb(mem['min_available'])} "
            f"of {_gb(mem.get('total'))}."
        )
    if not lines:
        lines.append("Memory could not be measured on this system.")
    return lines


def memory_table_lines(mem):
    """Per-step peak memory table, for run.log and the debug report."""
    per_step = (mem or {}).get("per_step") or {}
    if not per_step:
        return []

    def step_key(item):
        try:
            return float(item[0])
        except ValueError:
            return 0.0

    lines = [
        "==============================",
        "Memory use per step",
        "==============================",
        f"{'step':<5}{'name':<24}{'LipiDeA peak':>14}{'lowest free':>14}",
    ]
    for step, rec in sorted(per_step.items(), key=step_key):
        lines.append(
            f"{step:<5}{str(rec.get('title') or ''):<24}"
            f"{_gb(rec.get('peak')):>14}{_gb(rec.get('min_available')):>14}"
        )
    lines.append(f"Machine memory: {_gb((mem or {}).get('total'))}")
    return lines


# ==================================================
# Classifying a Python exception (pipeline side)
# ==================================================

_LIPIDEA_ROOT = str(Path(__file__).resolve().parent.parent)

_INPUT_ERRORS = (FileNotFoundError, NotADirectoryError, IsADirectoryError, ValueError, KeyError)


def _exception_chain(exc):
    """exc followed by everything it was raised from, outermost first."""
    chain = []
    seen = set()
    while exc is not None and id(exc) not in seen:
        chain.append(exc)
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return chain


def _is_remote_traceback(exc):
    """True for the text-only traceback a pool worker's exception carries as its cause."""
    return type(exc).__name__ == "_RemoteTraceback"


def _raise_location(exc):
    """Return (file, line, function, is_lipidea_code) of the frame that raised exc.

    An exception raised inside a pool worker is re-raised in the parent
    from concurrent.futures, so its own traceback ends in library code. The
    worker's real traceback travels along as text; that is read instead.
    """
    filename = lineno = func = None

    cause = exc.__cause__
    if cause is not None and _is_remote_traceback(cause):
        for line in str(getattr(cause, "tb", "")).splitlines():
            text = line.strip()
            if text.startswith('File "') and '", line ' in text:
                try:
                    filename = text.split('"')[1]
                    rest = text.split('", line ', 1)[1]
                    lineno = int(rest.split(",")[0])
                    func = rest.split(" in ", 1)[1] if " in " in rest else "?"
                except (IndexError, ValueError):
                    continue
    else:
        frames = traceback.extract_tb(exc.__traceback__)
        if frames:
            filename, lineno, func = frames[-1].filename, frames[-1].lineno, frames[-1].name

    if filename is None:
        return None, None, None, False
    inside = os.path.abspath(filename).startswith(_LIPIDEA_ROOT + os.sep)
    return filename, lineno, func, inside


def classify_exception(exc):
    """Turn an exception into the small dict the failure report is built from.

    The whole "raised from" chain is searched, because the pipeline often
    wraps the real cause (e.g. Step 2 wraps a pool failure in RuntimeError).

    Returns: dict with kind, type, message, where, and for a dead helper
             also signal / returncode / who / restarts.
    """
    chain = _exception_chain(exc)

    # The explicit cause ("raise ... from exc"), if the pipeline wrapped one.
    root = exc
    while root.__cause__ is not None and not _is_remote_traceback(root.__cause__):
        root = root.__cause__

    filename, lineno, func, inside = _raise_location(root)
    where = None
    if filename:
        try:
            shown = os.path.relpath(filename, _LIPIDEA_ROOT) if inside else filename
        except ValueError:
            shown = filename
        where = f"{shown}:{lineno} in {func}"

    message = str(exc)
    if root is not exc:
        message += f" (caused by {type(root).__name__}: {root})"

    info = {
        "kind": "bug",
        "type": type(exc).__name__,
        "message": message,
        "where": where,
    }

    for e in chain:
        name = type(e).__name__

        if isinstance(e, KeyboardInterrupt):
            info.update(kind="interrupted", type=name, message="")
            return info

        if isinstance(e, StartupProblems):
            # Not raised at any one place worth showing: the text says it all.
            info.update(kind="input", type=name, message=str(e), where=None,
                        n_problems=len(e.problems))
            return info

        if isinstance(e, AtomCsvNeedsFix):
            info.update(kind="atom_csv", type=name, message=str(e), path=e.csv_path,
                        rows=e.lines, n_rows=e.n_rows)
            return info

        if isinstance(e, WorkerDied):
            info.update(
                kind="worker_died", type=name, message=str(e), who=e.what,
                returncode=e.returncode, signal=signal_from_returncode(e.returncode),
                restarts=e.restarts,
            )
            return info

        if name == "BrokenProcessPool":
            info.update(kind="worker_died", type=name, message=str(e), who="a worker process",
                        returncode=None, signal=None, restarts=0)
            return info

        if isinstance(e, MemoryError):
            info.update(kind="memory", type=name, message=str(e))
            return info

        if isinstance(e, ImportError):
            info.update(kind="missing_package", type=name, message=str(e),
                        package=getattr(e, "name", None))
            return info

        if isinstance(e, OSError) and e.errno is not None:
            kinds = {
                errno.ENOSPC: "disk", errno.EDQUOT: "disk",
                errno.ENOMEM: "memory",
                errno.EMFILE: "open_files", errno.ENFILE: "open_files",
                errno.EACCES: "permission", errno.EPERM: "permission", errno.EROFS: "permission",
            }
            if e.errno in kinds:
                info.update(kind=kinds[e.errno], type=name, message=str(e), reason=e.strerror,
                            path=(None if e.filename is None else str(e.filename)))
                return info

    # A ValueError/KeyError/FileNotFoundError/RuntimeError raised by LipiDeA's
    # own code is a message written for the user (bad setting, missing file,
    # a frame it cannot handle). The same type coming out of a library is an
    # unexpected failure instead.
    if (isinstance(root, _INPUT_ERRORS) or type(root) is RuntimeError) and inside:
        text = str(root.args[0]) if isinstance(root, KeyError) and root.args else str(root)
        info.update(kind="input", message=(text if root is exc else f"{exc}: {text}"))
    return info


# ==================================================
# Failure report
# ==================================================

# Numeric fallbacks keep this importable where a signal name does not exist.
_SIGKILL = int(getattr(signal, "SIGKILL", 9))
_SIGABRT = int(getattr(signal, "SIGABRT", 6))
_SIGSEGV = int(getattr(signal, "SIGSEGV", 11))
_SIGTERM = int(getattr(signal, "SIGTERM", 15))
_SIGINT = int(getattr(signal, "SIGINT", 2))
_SIGBUS = int(getattr(signal, "SIGBUS", 7))
_SIGILL = int(getattr(signal, "SIGILL", 4))
_SIGHUP = int(getattr(signal, "SIGHUP", 1))
_SIGXCPU = int(getattr(signal, "SIGXCPU", 24))
_SIGFPE = int(getattr(signal, "SIGFPE", 8))

# {signal: (report title, what happened to the process)}
_SIGNAL_NOTES = {
    _SIGSEGV: ("crash in a compiled library (segmentation fault)", "crashed inside a compiled library"),
    _SIGTERM: ("asked to stop (SIGTERM)", "was told to stop by another program"),
    _SIGINT: ("interrupted", "was interrupted"),
    _SIGBUS: ("bus error", "hit a bus error"),
    _SIGILL: ("illegal CPU instruction", "ran a CPU instruction this processor does not have"),
    _SIGHUP: ("terminal closed", "lost its terminal (the window or the SSH session closed)"),
    _SIGXCPU: ("CPU time limit reached", "used up its CPU time limit"),
    _SIGFPE: ("arithmetic crash in a compiled library", "crashed on an arithmetic error in a compiled library"),
}

_SIGNAL_KILL_LIKE = {_SIGKILL, _SIGABRT}


def _where_line(status):
    step = status.get("step")
    if step is None and (status.get("error") or {}).get("kind") == "atom_csv":
        return "start-up: atom_info.csv is checked before the run resumes past Step 1"
    if step is None:
        return "start-up, before Step 1"

    text = f"Step {step} ({status.get('title')})"
    if status.get("frame") is not None:
        text += f", frame {status['frame']}"
    done, total = status.get("done"), status.get("total")
    if total:
        text += f"; {done or 0} of {total} finished"
    return text


def _resume_line(status):
    step = status.get("step")
    config = os.path.basename(status.get("config") or "input.in")
    if (status.get("error") or {}).get("kind") == "atom_csv":
        return (
            f"Once it is fixed, set resume_from: 2 in {config} and rerun. Running from "
            "Step 1 again also works: a complete atom_info.csv is kept as it is, not rebuilt."
        )
    if step is None:
        return "Fix the problem and run the same command again."
    if (status.get("error") or {}).get("kind") == "input":
        return f"Once it is fixed, resume_from: {step} in {config} continues from this step."
    if step in FRAME_RESUME_STEPS:
        return (
            f"Set resume_from: {step} in {config} and rerun. Earlier steps are kept, "
            f"and frames already finished in Step {step} are skipped."
        )
    return f"Set resume_from: {step} in {config} and rerun. The steps before it are kept."


def _memory_suggestions(status, mem):
    step = status.get("step")
    workers = (status.get("settings") or {}).get("cpu_workers")
    tips = []

    if step in POOL_STEPS and workers and int(workers) > 1:
        tips.append(
            f"Lower cpu_workers (now {workers}). Each worker holds one frame in memory "
            "in this step, so memory use grows with it."
        )
    if step == 3:
        tips.append(
            "Step 3 works on one frame at a time, so cpu_workers does not help here. "
            "Use a larger triangle_size: fewer triangles per mesh, less memory."
        )
    if step is not None and step >= 4 and step not in (7.1,):
        tips.append(
            "Use a larger triangle_size and rerun from Step 3: every later step "
            "scales with the number of triangles."
        )
    if step is not None and step <= 2:
        tips.append("Remove water and ions from the trajectory before running (fewer atoms per frame).")

    limit = (mem or {}).get("limit")
    if limit:
        tips.append(f"Ask for more memory for the job (its limit was {_gb(limit)}).")
    else:
        need = (mem or {}).get("peak")
        more = "Close other programs, or run on a machine with more memory"
        tips.append(f"{more} (this run reached about {_gb(need)})." if need else f"{more}.")
    return tips


def _scheduler_tip():
    job = scheduler_job()
    if job is None:
        return None
    name, job_id = job
    if name == "SLURM":
        return (
            f"This is SLURM job {job_id}. Check why it ended: "
            f"sacct -j {job_id} --format=JobID,State,Elapsed,Timelimit,ReqMem,MaxRSS "
            "(State OUT_OF_MEMORY or TIMEOUT answers it)."
        )
    return f"This is {name} job {job_id}. Check the scheduler's record for its memory and time limits."


def build_report(status, returncode=None, mem=None):
    """Build the failure report as a list of text lines.

    status:     run_status.json content (may hold an "error" recorded by the pipeline).
    returncode: the pipeline's return code as the supervisor saw it, or None
                when the pipeline is reporting on itself.
    mem:        MemoryMonitor.summary(), or None when nothing was monitored.
    """
    error = status.get("error") or {}
    kind = error.get("kind")
    signum = error.get("signal")
    who = error.get("who") or "LipiDeA"
    title = "unexpected error"
    what = []
    evidence = []
    tips = []
    show_resume = True
    show_details = True

    # The pipeline itself was killed: the supervisor only has the return code.
    if not error and returncode is not None:
        signum = signal_from_returncode(returncode)
        if signum is not None:
            kind = "worker_died"
        else:
            kind = "silent_exit"

    verdict = memory_verdict(mem)

    if kind == "worker_died":
        who_text = who[0].upper() + who[1:]
        plain_exit = signum is None and error.get("returncode") is not None
        kill_like = not plain_exit and (signum is None or signum in _SIGNAL_KILL_LIKE)

        if plain_exit:
            what.append(
                f"{who_text} exited with return code {error['returncode']} "
                "and left no error message."
            )
        elif signum is None:
            what.append(f"{who_text} died suddenly, without a Python error. It was killed or it crashed.")
        elif signum == _SIGKILL:
            what.append(f"{who_text} was killed by the operating system (signal 9, SIGKILL; return code -9).")
        elif signum == _SIGABRT:
            what.append(
                f"{who_text} was aborted by a compiled library (signal 6, SIGABRT). "
                "The usual reason is a failed memory allocation."
            )
        else:
            note = _SIGNAL_NOTES.get(signum, (f"stopped by {_signal_name(signum)}", "was stopped by a signal"))
            what.append(f"{who_text} {note[1]} (signal {signum}, {_signal_name(signum)}).")

        if kill_like:
            evidence = memory_evidence_lines(mem)
            if verdict == "confirmed":
                title = "out of memory"
            elif verdict == "likely":
                title = "almost certainly out of memory"
            elif verdict == "unlikely":
                title = "killed, but memory does not look like the cause"
                evidence.append(
                    "Memory was checked every "
                    f"{MEMORY_SAMPLE_INTERVAL:.0f} s, so a jump within seconds would not show."
                )
            else:
                title = "killed, most likely out of memory"

            if verdict != "unlikely":
                tips.extend(_memory_suggestions(status, mem))
            else:
                tips.append("Someone, or another program, may have ended it (kill -9, a system shutdown).")
            tip = _scheduler_tip()
            if tip:
                tips.append(tip)
            elif verdict in ("unlikely", "unknown"):
                tips.append(
                    "On a cluster, a job scheduler ends jobs that pass their memory or time limit. "
                    "Check the scheduler's record for this job."
                )
            if verdict != "confirmed":
                tips.append(
                    "To check for certain, ask an administrator to run: "
                    "dmesg -T | grep -i -E 'out of memory|killed process'"
                )

        elif plain_exit:
            title = "a helper process failed"
            tips.append("The last lines of the log below usually say why.")

        elif signum == _SIGSEGV:
            title = _SIGNAL_NOTES[_SIGSEGV][0]
            restarts = error.get("restarts") or 0
            if restarts:
                what.append(f"It was restarted {restarts} times and crashed every time.")
            frame = status.get("frame")
            if frame is not None:
                tips.append(
                    f"Look at frame {frame}: open pdb_files/frame_{frame}.pdb in VMD and check that the "
                    "membrane is whole (wrapped trajectory)."
                )
            tips.append("Check that res_name and atom_name select the lipids of both leaflets.")
            tips.append("Try a slightly different triangle_size; a degenerate mesh can crash the mesh library.")
            tips.append(f"{RESULTS_DIR_NAME}/{CRASH_TRACE_NAME} shows the Python line that was running.")

        elif signum == _SIGTERM:
            title = _SIGNAL_NOTES[_SIGTERM][0]
            tips.append(
                "Nothing is wrong with the input or the settings: SIGTERM is the stop signal sent "
                "by the kill command, a system shutdown, or a job scheduler when a job reaches "
                "its time limit."
            )
            tip = _scheduler_tip()
            if tip:
                tips.append(tip)

        elif signum == _SIGINT:
            title = "interrupted"

        else:
            title = _SIGNAL_NOTES.get(signum, (f"stopped by {_signal_name(signum)}",))[0]
            if signum == _SIGBUS:
                tips.append("A bus error usually means the disk (or /dev/shm) filled up, or a network drive dropped out.")
            elif signum == _SIGILL:
                tips.append(
                    "A package was built for a different processor. Create a fresh conda "
                    "environment on this machine and reinstall the requirements."
                )
            elif signum == _SIGHUP:
                tips.append("Run long jobs inside tmux or screen, or start them with nohup.")
            else:
                tips.append(f"{RESULTS_DIR_NAME}/{CRASH_TRACE_NAME} may show the Python line that was running.")

    elif kind == "memory":
        title = "out of memory"
        what.append(f"Python could not get the memory it asked for: {error.get('message') or 'MemoryError'}")
        evidence = memory_evidence_lines(mem) if mem else []
        tips.extend(_memory_suggestions(status, mem))

    elif kind == "disk":
        title = "the disk is full"
        what.append(f"Writing a file failed: {error.get('message')}")
        target = error.get("path") or _results_dir or "."
        try:
            probe = target if os.path.exists(target) else os.path.dirname(target) or "."
            evidence.append(f"{_gb(shutil.disk_usage(probe).free)} is free where the file was being written.")
        except OSError:
            pass
        tips.append("Free up space, or move the input PDB (and with it the output) to a larger disk.")
        tips.append(
            "The biggest outputs are pdb_files/ and results/meshes/. The KEEP_* flags near the top "
            "of main.py delete intermediate files after a successful run."
        )

    elif kind == "open_files":
        title = "too many open files"
        what.append(str(error.get("message")))
        tips.append("Raise the limit in this shell before running: ulimit -n 4096")
        tips.append("Or lower cpu_workers.")

    elif kind == "permission":
        title = "no permission to write"
        if error.get("path"):
            what.append(f"LipiDeA may not write to {error['path']} "
                        f"({error.get('reason') or error.get('message')}).")
        else:
            what.append(str(error.get("message")))
        tips.append(
            "LipiDeA writes its output next to the input PDB. Move the PDB (and input.in) to a "
            "folder you can write to, or ask the folder's owner for write permission."
        )

    elif kind == "missing_package":
        title = "a Python package is missing or broken"
        what.append(str(error.get("message")))
        tips.append("Activate the LipiDeA environment first, e.g.: conda activate lipidea")
        tips.append(
            "Or install the requirements: conda install -c conda-forge "
            "numpy scipy matplotlib mdanalysis open3d pymeshlab numba"
        )
        show_resume = False

    elif kind == "input":
        title = "problem with the input or settings"
        what.extend(str(error.get("message")).splitlines() or [""])
        # Start-up messages explain themselves; inside a step, the place in
        # the code helps whoever looks into it (the traceback is in run.log).
        if error.get("where") and status.get("step") is not None:
            what.append(f"(raised at {error['where']})")
        config = os.path.basename(status.get("config") or "input.in")
        frame = status.get("frame")
        if frame is not None:
            tips.append(
                f"It happened in frame {frame}. Open pdb_files/frame_{frame}.pdb and check that "
                "the frame is complete and looks like the others."
            )
        if error.get("n_problems", 1) > 1:
            tips.append(f"Fix them in {config} and run again; all of them were found in one check.")
        else:
            tips.append(f"Fix it in {config} (or in the file named above) and run again.")
        tips.append(f"python main.py {config} --check checks every setting and the input PDB without running anything.")

    elif kind == "atom_csv":
        title = "atom_info.csv needs fixing"
        path = error.get("path") or "results/atom_info.csv"
        what.append(
            f"{error.get('n_rows')} row(s) of {path} have no usable force-field entry. "
            "Step 4 needs a radius and a flag for every bead it keeps:"
        )
        what.extend(f"  {line}" for line in (error.get("rows") or []))
        tips.append(
            "Open atom_info.csv and, for each row above, write the bead's atom_type and its "
            "vdw_radius in Å, and set its flag: h (head), t (tail) or n (neutral lipid)."
        )
        tips.append("Or set the flag to i to leave that bead out of the analysis, like water and ions.")
        tips.append(
            "Or, if a force-field file is missing, add it to your custom_ff folder and run from "
            "Step 1 again: the CSV is rebuilt, and rows you already filled in by hand are kept."
        )
        show_details = False

    elif kind == "interrupted":
        title = "interrupted"
        what.append("The run was stopped from the keyboard (Ctrl-C).")

    elif kind == "silent_exit":
        title = f"stopped with exit code {returncode}"
        what.append("LipiDeA exited without recording an error.")
        tips.append("The last lines of the log below usually say why.")

    else:
        title = "unexpected error"
        what.append(f"{error.get('type')}: {error.get('message')}")
        if error.get("where"):
            what.append(f"raised at {error['where']}")
        tips.append(
            f"This may be a bug. Please send {RESULTS_DIR_NAME}/{DEBUG_REPORT_NAME} to the authors."
        )

    lines = ["", "=" * 62, f" LipiDeA stopped: {title}", "=" * 62]

    def block(label, items):
        for i, item in enumerate(items):
            prefix = f"  {label:<9}: " if i == 0 else " " * 13
            lines.append(prefix + item)

    block("Where", [_where_line(status)])
    block("What", what)
    block("Evidence", evidence)
    block("Try", [f"- {tip}" for tip in tips])
    if show_resume and kind != "missing_package":
        block("Resume", [_resume_line(status)])

    details = []
    results_dir = status.get("results_dir") or _results_dir
    if results_dir:
        if not status.get("verbose", True):
            details.append(os.path.join(results_dir, RUN_LOG_NAME))
        details.append(os.path.join(results_dir, DEBUG_REPORT_NAME))
    if kind != "interrupted" and show_details:
        block("Details", details)

    tail = _log_tail(results_dir, 3) if not status.get("verbose", True) else []
    if tail and kind in ("worker_died", "silent_exit", "memory"):
        block("Last log", tail)

    lines.append("=" * 62)
    return lines


def _log_tail(results_dir, n_lines):
    """Last non-empty lines of results/run.log, without reading the whole file."""
    if not results_dir:
        return []
    path = os.path.join(results_dir, RUN_LOG_NAME)
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 64 * 1024))
            text = f.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    # What the run was doing, not the traceback that was logged after it.
    text = text.rsplit(FAILED_MARKER, 1)[0]
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    return [line[:160] for line in lines[-n_lines:]]


# ==================================================
# Pipeline side: handling a failure
# ==================================================

def _log_traceback(text):
    """Put the full traceback where a developer will look for it."""
    if _verbose:
        sys.stderr.write(text)
        sys.stderr.flush()
        return

    block = f"\n{FAILED_MARKER}\n" + text
    try:
        if _worker or _log_path is None:
            # The mesh worker's stdout is already the run log.
            print(block)
            sys.stdout.flush()
        else:
            with open(_log_path, "a", encoding="utf-8") as f:
                f.write(block)
    except (OSError, ValueError):
        sys.stderr.write(text)


def handle_failure(exc):
    """Record a pipeline exception and return the exit code to use.

    Called by main.py's main() for anything the pipeline raises. Under the
    supervisor (and in the mesh worker) the failure is only recorded; the
    supervisor prints one report at the end, with its memory evidence
    added. Without a supervisor, or before the results folder is known,
    the report is printed here.
    """
    interrupted = isinstance(exc, KeyboardInterrupt)

    if isinstance(exc, AlreadyReported):
        recorded = True
    else:
        info = classify_exception(exc)
        if not interrupted:
            text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            info["traceback"] = text
            # Before the results folder exists there is no log for the
            # traceback, only the terminal. A known problem (a wrong file
            # name, no permission to write, a full disk) needs none there:
            # the report says it all. An unexpected error still shows it.
            if _results_dir is not None or info["kind"] == "bug":
                _log_traceback(text)

        if not _status.get("config"):
            args = [a for a in sys.argv[1:] if not a.startswith("--")]
            _status["config"] = args[0] if args else "input.in"
        # A helper (the mesh worker) may have got further than this process
        # knows: keep the frame and counts it wrote for the same step.
        on_disk = read_status(_results_dir)
        if on_disk.get("step") == _status.get("step"):
            for key in ("frame", "done", "total"):
                if _status.get(key) is None:
                    _status[key] = on_disk.get(key)

        _status["error"] = info
        _status["state"] = "interrupted" if interrupted else "failed"
        recorded = _write_status()

    supervised = os.environ.get(SUPERVISED_ENV, "") == "1"
    if recorded and (supervised or _worker):
        return EXIT_INTERRUPTED if interrupted else EXIT_FAILED

    status = read_status(_results_dir) if recorded else dict(_status)
    status.setdefault("results_dir", _results_dir)
    lines = build_report(status)
    sys.stderr.write("\n".join(lines) + "\n")
    sys.stderr.flush()
    if _results_dir is not None and not interrupted:
        write_debug_report(_results_dir, lines, status, mem=None)
    # EXIT_REPORTED only means something to the supervisor.
    return EXIT_REPORTED if supervised else EXIT_FAILED


def fail_on_import_error(exc):
    """Report a failed package import and exit. Called from main.py's import block."""
    _status["error"] = classify_exception(exc)
    sys.stderr.write("\n".join(build_report(dict(_status))) + "\n")
    sys.exit(EXIT_REPORTED if os.environ.get(SUPERVISED_ENV, "") == "1" else EXIT_FAILED)


# ==================================================
# Environment report and preflight checks
# ==================================================

def package_versions():
    """Return {package: version or 'NOT INSTALLED'} without importing anything heavy."""
    from importlib import metadata

    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except Exception:
            versions[name] = "NOT INSTALLED"
    return versions


def _first_frame_names(input_pdb):
    """Scan the first frame of the trajectory: (atom count, {resname: set(atom names)})."""
    names = {}
    n_atoms = 0
    try:
        with open(input_pdb, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                rec = line[:6].strip()
                if rec in ("ATOM", "HETATM"):
                    n_atoms += 1
                    names.setdefault(line[17:21].strip(), set()).add(line[12:16].strip())
                elif rec in ("END", "ENDMDL") and n_atoms:
                    # Same frame end as lib/prep.py (FRAME_END_RECORDS).
                    break
    except OSError:
        pass
    return n_atoms, names


def environment_lines(version, config_path, input_pdb, cpu_workers):
    """Describe the machine and the run. Goes to run.log and to the debug report."""
    lines = ["==============================", "Environment", "=============================="]
    lines.append(f"LipiDeA {version} | Python {platform.python_version()} | {platform.platform()}")
    lines.append("Packages: " + ", ".join(f"{k} {v}" for k, v in package_versions().items()))
    lines.append(f"CPUs: {usable_cpu_count()} usable | cpu_workers: {cpu_workers}")

    info = _meminfo()
    memory = f"Memory: {_gb(total_memory_bytes())} total"
    if info:
        memory += f", {_gb(info.get('MemAvailable'))} available, swap {_gb(info.get('SwapTotal'))}"
    limit = _cgroup_memory()["limit"]
    if limit:
        memory += f" | job/container limit {_gb(limit)}"
    lines.append(memory)

    if input_pdb is not None:
        out_dir = str(Path(input_pdb).parent)
        try:
            lines.append(f"Disk: {_gb(shutil.disk_usage(out_dir).free)} free in {out_dir}")
        except OSError:
            pass
        try:
            lines.append(f"Input: {input_pdb} ({_gb(os.path.getsize(input_pdb))})")
        except OSError:
            lines.append(f"Input: {input_pdb}")
    if config_path is not None:
        lines.append(f"Config: {config_path}")

    job = scheduler_job()
    if job is not None:
        lines.append(f"Scheduler: {job[0]} job {job[1]}")
    return lines


def preflight_problems(cfg, input_pdb, resume_from_step, cpu_workers, known_keys, missing_inputs,
                       config_name="input.in"):
    """Look for problems that are cheap to find now and expensive to find later.

    Two of them would certainly stop the run later, so they are errors: an
    output a resumed run needs that is not on disk, and a res_name/atom_name
    selection that matches no atom of the first frame. The rest are
    warnings: the run goes ahead.

    known_keys:     every key input.in may contain.
    config_name:    the input file's name, for the messages (input.in by default).
    missing_inputs: list of (path, producing step, needing step) for outputs
                    of skipped steps that are not on disk (built by main.py).
    Returns: list of ("ERROR" or "WARNING", text).
    """
    warnings = []
    errors = []

    # ---- settings ----
    for key in sorted(k for k in cfg if k not in known_keys):
        close = difflib.get_close_matches(key, sorted(known_keys), n=1)
        hint = f" Did you mean '{close[0]}'?" if close else ""
        warnings.append(f"Unknown setting '{key}' in {config_name}; it is ignored.{hint}")

    cpus = usable_cpu_count()
    if cpu_workers > cpus:
        warnings.append(
            f"cpu_workers is {cpu_workers}, but only {cpus} CPU(s) are usable here. "
            "Extra workers add memory use without adding speed."
        )

    # ---- skipped steps whose outputs are needed ----
    if missing_inputs:
        producers = sorted({producer for _, producer, _ in missing_inputs})
        base = Path(input_pdb).parent if input_pdb is not None else None
        paths = []
        for path, _, _ in missing_inputs:
            try:
                paths.append(os.path.relpath(path, base) if base is not None else str(path))
            except ValueError:
                paths.append(str(path))
        first = producers[0]
        errors.append(
            f"resume_from: {resume_from_step:g} skips Step(s) {', '.join(f'{p:g}' for p in producers)}, "
            f"but what they write is not there: {', '.join(paths)} (next to the input PDB). "
            f"Set resume_from: {first:g}" + (" or lower." if first > 1 else ".")
        )

    # Memory and disk: see resource_checks.

    # ---- LeafletFinder selection against the first frame ----
    if resume_from_step <= 3:
        n_atoms, names = _first_frame_names(input_pdb)
        res_names = _tokens(get_value(cfg, "res_name", default=""))
        atom_names = _tokens(get_value(cfg, "atom_name", default="GL2"))
        if n_atoms and res_names:
            present = ", ".join(sorted(names)[:20]) + (", ..." if len(names) > 20 else "")
            found = [r for r in res_names if r in names]
            if not found:
                errors.append(
                    f"res_name: none of {', '.join(res_names)} is in the first frame of the "
                    f"trajectory, so Step 3 would find no lipids to build the mesh from. "
                    f"Residues found: {present}."
                )
            else:
                for res in res_names:
                    if res not in names:
                        warnings.append(
                            f"res_name '{res}' is not in the first frame of the trajectory; it is "
                            f"skipped. Residues found: {present}."
                        )
                beads = sorted({a for r in found for a in names[r]})
                if not any(a in names[r] for r in found for a in atom_names):
                    errors.append(
                        f"atom_name: {', '.join(atom_names)} is not a bead of {', '.join(found)}, so "
                        f"Step 3 would find no atoms to build the mesh from. Beads of these "
                        f"residues: {', '.join(beads[:30])}" + (", ..." if len(beads) > 30 else ".")
                    )
    return [("ERROR", t) for t in errors] + [("WARNING", t) for t in warnings]


# A rough estimate needs room for error: warn before it reaches the limit.
MEMORY_WARN_FRACTION = 0.80     # estimated peak above this share of available memory
# Stop instead of warn when even cpu_workers: 1 is estimated to need more than
# this many times the machine's total memory (or the job's limit). Measured
# peaks have been at most about 30% above the estimate (Steps 5-6; the peak
# step was closer), so such a run cannot fit; the usual cause is a trajectory
# read as one huge frame.
MEMORY_STOP_FACTOR = 2.0
DISK_WARN_FRACTION = 0.90       # estimated files above this share of free disk space

STEP_TITLES = {
    1: "atom csv", 2: "tiling and cutting", 3: "mesh generation", 4: "defect finding",
    5: "deduplication", 6: "pruning", 7.1: "fitting", 7.2: "layer classification",
    7.3: "curvature",
}


# Per-step memory estimates from the last resource_checks call, in bytes.
# lib/performance.py shows them next to the measured peak of each step.
memory_estimates = {}


def memory_budget():
    """Memory this run can use: what is available, or a job's limit if that is smaller.

    Returns: (bytes, kind) -- kind is "limit", "available" or "total"
             (no /proc, e.g. macOS: the machine's total memory).
    """
    available = available_memory_bytes()
    limit = _cgroup_memory()["limit"]
    if limit and (available is None or limit < available):
        return limit, "limit"
    if available is not None:
        return available, "available"
    return total_memory_bytes(), "total"


def _budget_text(budget, kind, short=False):
    """'51.2 GB is available' / 'this job's memory limit is 6.0 GB' / 'this machine has 16 GB'."""
    if kind == "limit":
        return f"this job's memory limit is {_gb(budget)}"
    if kind == "available":
        return f"only {_gb(budget)} is available" if short else f"{_gb(budget)} is available"
    return f"this machine has {_gb(budget)} in total"


def machine_memory():
    """Memory the run could ever get: the job's limit if there is one, else the machine's total.

    Returns: (bytes, kind) -- kind "limit" or "total"; bytes None if unknown.
    """
    limit = _cgroup_memory()["limit"]
    total = total_memory_bytes()
    if limit and (total is None or limit < total):
        return limit, "limit"
    return total, "total"


def resource_checks(input_pdb, resume_from_step, cpu_workers, run_plan):
    """Estimate the memory and disk space the run needs, and compare with what this machine has.

    run_plan: dict built by main.py with
        steps            the pipeline steps this run will execute
        triangle_size    from input.in
        ignore_resnames  main.py's IGNORE_RESNAMES
        model            "CG" or "AA"
        toggles          output switches from input.in (see estimate.estimate_disk)
        frames           exact frame count from the frame check, or None

    Returns: list of (level, text), level "INFO", "WARNING" or "ERROR"
             (the run cannot fit in memory), or "LOG" for a line that goes
             to run.log only. Empty when the input cannot be read (the run
             reports that itself).
    """
    scan = estimate.scan_input(input_pdb, run_plan["ignore_resnames"], run_plan["model"])
    if scan is None:
        return []
    exact = bool(run_plan.get("frames"))
    if exact:
        scan["frames"] = int(run_plan["frames"])

    steps = run_plan["steps"]
    size = run_plan["triangle_size"]
    checks = [(
        "INFO",
        f"Input: {'' if exact else 'about '}{scan['frames']:,} frame(s), {scan['atoms']:,} atoms per frame "
        f"({scan['kept_atoms']:,} after water and ions are dropped), box "
        f"{scan['lx']:.0f} x {scan['ly']:.0f} Å, about "
        f"{estimate.triangles_per_frame(scan, size):,.0f} triangles per frame.",
    )]

    # ---- memory ----
    per_step, peak_step = estimate.estimate_memory(scan, size, cpu_workers, steps)
    memory_estimates.clear()
    memory_estimates.update(per_step)
    budget, kind = memory_budget()
    one, one_step = estimate.estimate_memory(scan, size, 1, steps)
    machine, machine_kind = machine_memory()
    if one_step is not None and machine and one[one_step] > MEMORY_STOP_FACTOR * machine:
        have = (f"this job's memory limit ({_gb(machine)})" if machine_kind == "limit"
                else f"the {_gb(machine)} this machine has")
        text = (
            f"Memory: even with cpu_workers: 1 this run needs about {_gb(one[one_step])}, "
            f"in {_where(one_step)}, more than twice {have}. It cannot fit, so it stops here. "
            f"Check the frame count and atoms per frame above: a trajectory with no END "
            "between frames is read as one huge frame."
        )
        if estimate.STEP_MEMORY[one_step]["unit"] == "triangles":
            text += " A larger triangle_size needs less memory."
        checks.append(("ERROR", text))
    elif peak_step is not None and budget:
        need = per_step[peak_step]
        if need <= MEMORY_WARN_FRACTION * budget:
            checks.append((
                "INFO",
                f"Memory: about {_gb(need)} needed at the peak, in {_where(peak_step)}; "
                f"{_budget_text(budget, kind)}.",
            ))
        else:
            text = (
                f"Memory: about {_gb(need)} may be needed at the peak, in {_where(peak_step)}, "
                f"but {_budget_text(budget, kind, short=True)}. "
                "The run may be killed for lack of memory."
            )
            fit = estimate.largest_workers_that_fit(
                scan, size, steps, MEMORY_WARN_FRACTION * budget, cpu_workers
            )
            if fit is not None:
                fit_need = max(estimate.estimate_memory(scan, size, fit, steps)[0].values())
                text += f" cpu_workers: {fit} should fit (about {_gb(fit_need)})."
            else:
                if cpu_workers > 1:
                    text += (
                        f" Even cpu_workers: 1 needs about {_gb(one[one_step])}, "
                        f"in {_where(one_step)}."
                    )
                if estimate.STEP_MEMORY[one_step]["unit"] == "triangles":
                    text += " A larger triangle_size needs less, or use a machine with more memory."
                else:
                    text += " Use a machine with more memory."
            checks.append(("WARNING", text))

    if per_step:
        # For comparing with the measured table at the end of run.log.
        checks.append(("LOG", "Estimated memory per step: " + ", ".join(
            f"{_step_text(s)}: {_gb(v)}" for s, v in sorted(per_step.items())
        )))

    # ---- disk ----
    out_dir = str(Path(input_pdb).parent)
    try:
        free = shutil.disk_usage(out_dir).free
    except OSError:
        free = None
    peak, kept, _ = estimate.estimate_disk(scan, size, steps, run_plan["toggles"])
    if free is not None and peak > 0:
        if peak <= DISK_WARN_FRACTION * free:
            checks.append((
                "INFO",
                f"Disk: about {_gb(peak)} needed for the files this run writes "
                f"({_gb(kept)} kept afterwards); {_gb(free)} free in {out_dir}.",
            ))
        else:
            checks.append((
                "WARNING",
                f"Disk: about {_gb(peak)} needed for the files this run writes, but only "
                f"{_gb(free)} is free in {out_dir}. Free up space, or move the input PDB "
                "to a larger disk (output is written next to it).",
            ))

    if resume_from_step > 1:
        checks.append((
            "INFO",
            f"The estimates cover Steps {', '.join(_step_text(s) for s in steps)} only "
            f"(resume_from: {resume_from_step}).",
        ))
    return checks


def _where(step):
    return f"Step {_step_text(step)} ({STEP_TITLES.get(step, '')})"


def _step_text(step):
    return str(int(step)) if float(step).is_integer() else str(step)


def split_frame_warnings(frames_dir, pattern="frame_*.pdb"):
    """Warn about split frames that are much smaller than the rest.

    A trajectory cut short (an interrupted export, a full disk) ends in a
    frame with only a few atoms, which then fails deep inside Step 3 with a
    message about leaflets. File size is a cheap stand-in for atom count.

    Returns: list of warning strings.
    """
    import glob

    sizes = {}
    for path in glob.glob(os.path.join(str(frames_dir), pattern)):
        try:
            sizes[os.path.basename(path)] = os.path.getsize(path)
        except OSError:
            pass
    if len(sizes) < 2:
        return []

    ordered = sorted(sizes.values())
    median = ordered[len(ordered) // 2]
    small = sorted(name for name, size in sizes.items() if size < 0.5 * median)
    if not small:
        return []
    shown = ", ".join(small[:5]) + (", ..." if len(small) > 5 else "")
    return [
        f"{len(small)} frame(s) are much smaller than the others ({shown}). "
        "The trajectory may be cut short or damaged; those frames will likely fail in Step 3."
    ]


def _tokens(value):
    """Split a comma/space/semicolon list from input.in, dropping optional quotes."""
    text = str(value or "").strip().strip("'\"").replace(";", ",").replace(" ", ",")
    return [x for x in text.split(",") if x]


def show(text):
    """Print text on the terminal in both output modes, and into run.log when verbose is off."""
    print(text)
    if not progress.is_verbose():
        progress.notice(text)


def box_source_notes(cryst1_frames, frames):
    """Say where the box sizes come from when the input does not give one for every frame.

    Step 2 tiles each frame by its box, read from the frame's CRYST1 line
    (see read_per_frame_xyz_box in lib/prep.py). Without it the box is
    estimated, which the user should know about.

    Returns: list of (level, text); empty when every frame has a CRYST1.
    """
    if cryst1_frames is None or not frames or cryst1_frames >= frames:
        return []
    exact = "For the exact box, write a CRYST1 line in every frame (see 'Writing the PDB' in 0README.md)."
    if cryst1_frames == 0:
        return [(
            "WARNING",
            "Box: the input has no CRYST1 line, so the box size of the frames is not given. "
            "LipiDeA estimates each frame's box from its atoms: the largest minus the smallest x, "
            "y and z. That matches the box when every atom is wrapped into it, but comes out too "
            "large when molecules stick out of the box (wrapped by molecule). " + exact,
        )]
    return [(
        "INFO",
        f"Box: only {cryst1_frames:,} of the {frames:,} frames "
        f"{'has' if cryst1_frames == 1 else 'have'} a CRYST1 line (box size). "
        "The others take their box from their atoms (largest minus smallest x, y, z) when the "
        "trajectory is wrapped atom by atom, or else reuse the last CRYST1 before them; "
        "results/box_size.csv lists where each box came from. " + exact,
    )]


def run_preflight(version, cfg, config_path, input_pdb, resume_from_step, cpu_workers,
                  known_keys, missing_inputs, run_plan, check_only=False, frame_layout=None,
                  setting_problems=()):
    """Show the environment report, the resource estimates and any warnings. Called once, from main.py.

    Everything here is shown on the terminal in both output modes, before
    Step 1 starts, and is also kept in run.log. Each check is one line:
    "INFO: ..." when the machine meets it, "WARNING: ..." when it does not.

    run_plan:     dict of the run settings the estimates need (see
                  resource_checks).
    frame_layout: result of prep.get_or_check_frame_layout (frames, atoms,
                  possibly_glued), or None.
    setting_problems: texts from helpers.check_settings, shown as ERROR lines.
    Raises: StartupProblems, listing every ERROR (bad settings, outputs a
            resumed run needs but cannot find, a selection that matches no
            atoms, a run that cannot fit in memory). With --check they are
            shown as ERROR lines instead and the process exits with 1.
    Returns: the list of warning texts.
    """
    config_name = Path(config_path).name if config_path else "input.in"
    lines = environment_lines(version, config_path, input_pdb, cpu_workers)
    frame_layout = frame_layout or {}
    checks = resource_checks(input_pdb, resume_from_step, cpu_workers,
                             {**run_plan, "frames": frame_layout.get("frames")})
    notes = []
    if frame_layout.get("frames") == 1:
        notes.append((
            "INFO",
            "Only 1 frame in the input. Every step runs on it, which is fine for looking at the "
            "mesh and the defects; the defect-size fit (Step 7.1) and the averages over frames "
            "need many frames to be reliable.",
        ))
    if frame_layout.get("possibly_glued"):
        notes.append(("WARNING", frame_layout["possibly_glued"]))
    notes.extend(box_source_notes(frame_layout.get("cryst1_frames"), frame_layout.get("frames")))
    checks[1:1] = notes     # right after the "Input: ..." line
    checks[0:0] = [("ERROR", text) for text in setting_problems]
    checks += preflight_problems(
        cfg, input_pdb, resume_from_step, cpu_workers, known_keys, missing_inputs,
        config_name=config_name,
    )
    if check_only:
        missing = [name for name, v in package_versions().items() if v == "NOT INSTALLED"]
        if missing:
            checks.append(("WARNING", f"Package(s) not installed: {', '.join(missing)}"))

    errors = [text for level, text in checks if level == "ERROR"]
    show("\n".join(lines))
    for level, text in checks:
        if level == "LOG":
            print(text)
        elif level != "ERROR" or check_only:
            show(f"{level}: {text}")

    warnings = [text for level, text in checks if level == "WARNING"]
    if check_only:
        found = f"{len(errors)} error(s) (the run would stop), " if errors else ""
        show(f"\nCheck finished: {found}{len(warnings)} warning(s). Nothing was run.")
    show("")
    if errors:
        if check_only:
            # Shown above; exit 1 so a script can tell the run would stop.
            mark_finished("checked")
            sys.exit(1)
        raise StartupProblems(errors, config_name)
    return warnings


# ==================================================
# Debug report
# ==================================================

def write_debug_report(results_dir, report_lines, status, mem):
    """Write results/debug_report.txt: one file to attach to a bug report.

    Holds the failure report, the machine, the settings, memory per step,
    the traceback, any crash trace, and the end of the run log.
    """
    path = os.path.join(str(results_dir), DEBUG_REPORT_NAME)
    settings = status.get("settings") or {}
    config = status.get("config")
    parts = [f"LipiDeA debug report, written {time.strftime('%Y-%m-%d %H:%M:%S')}"]
    parts.extend(report_lines)

    parts.append("")
    try:
        input_pdb = settings.get("input")
        parts.extend(environment_lines(settings.get("version", "?"), config, input_pdb,
                                       settings.get("cpu_workers", "?")))
    except Exception as exc:
        parts.append(f"(environment not available: {exc})")

    if config:
        parts.extend(["", "==============================", f"Settings ({config})",
                      "=============================="])
        for line in (_read_text(config) or "").splitlines():
            text = line.split("#", 1)[0].rstrip()
            if text.strip():
                parts.append(text)

    table = memory_table_lines(mem)
    if table:
        parts.append("")
        parts.extend(table)

    error = status.get("error") or {}
    if error.get("traceback"):
        parts.extend(["", "==============================", "Traceback",
                      "==============================", error["traceback"].rstrip()])

    crash = (_read_text(os.path.join(str(results_dir), CRASH_TRACE_NAME)) or "").strip()
    if crash:
        parts.extend(["", "==============================", f"Crash trace ({CRASH_TRACE_NAME}, last part)",
                      "=============================="])
        parts.extend(crash.splitlines()[-60:])

    tail = _log_tail(str(results_dir), 80)
    if tail:
        parts.extend(["", "==============================", f"End of {RUN_LOG_NAME}",
                      "=============================="])
        parts.extend(tail)

    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(parts) + "\n")
    except OSError:
        return None
    return path


# ==================================================
# Supervisor
# ==================================================

def _resolve_run_paths(argv):
    """Find the config file and results folder the pipeline will use, without running it.

    Mirrors the first lines of main.py's run_pipeline(). Returns
    (config_path, results_dir); either is None if it cannot be worked out,
    in which case the pipeline itself reports the problem.
    """
    args = [a for a in argv if not a.startswith("--")]
    config_path = Path(args[0] if args else "input.in").resolve()
    try:
        cfg = load_input_file(config_path)
        input_pdb = cfg_path(get_value(cfg, "input", required=True), config_path.parent)
        return config_path, str(input_pdb.resolve().parent / RESULTS_DIR_NAME)
    except Exception:
        return config_path, None


def previous_run_note(results_dir):
    """Explain an earlier run in this folder that ended without any report.

    When a job scheduler or a memory limit ends a job, it often kills every
    process in it at once, supervisor included, and nothing is left to
    print a report. The status file still says "running" then. The next
    run finds it and says what is known: where the run was, and the last
    memory record.

    Returns: list of lines to print, empty if there is nothing to say.
    """
    old = read_status(results_dir)
    if old.get("state") != "running":
        return []

    pid = old.get("pid")
    if pid and "main.py" in (_read_text(f"/proc/{pid}/cmdline") or ""):
        return [
            f"WARNING: Another LipiDeA run (process {pid}) seems to be active in this folder. "
            "Two runs writing to the same results folder will damage each other's output."
        ]

    when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(old.get("updated", 0)))
    lines = [
        f"WARNING: The previous run in this folder ended without a report, at {_where_line(old)} "
        f"(last update {when}).",
        "         It was killed together with its supervisor. That is what a job scheduler or a memory",
        "         limit does when a job runs out of memory or time; a power cut or reboot looks the same.",
    ]

    rows = (_read_text(os.path.join(str(results_dir), MEMORY_CSV_NAME)) or "").strip().splitlines()
    if len(rows) >= 2:
        last = dict(zip(rows[0].split(","), rows[-1].split(",")))
        facts = []
        if last.get("lipidea_gb"):
            facts.append(f"LipiDeA {last['lipidea_gb']} GB")
        if last.get("system_available_gb"):
            facts.append(f"{last['system_available_gb']} GB free on the machine")
        if last.get("job_limit_gb"):
            facts.append(f"job using {last.get('job_memory_gb') or '?'} of its {last['job_limit_gb']} GB limit")
        if facts:
            lines.append(f"         Last memory record ({last.get('time')}): " + ", ".join(facts) + ".")
    return lines


def maybe_supervise(script_path, argv):
    """Start the supervisor if this process should be one. Called at the top of main.py.

    Returns normally when this process is meant to run the pipeline itself:
    it is already supervised, it is the Step-3 mesh worker, supervision was
    turned off, or only a settings check was asked for. Otherwise it runs
    the pipeline as a child process and exits with its result.
    """
    if "--no-supervisor" in argv:
        # Through the environment, so the mesh worker inherits the choice.
        os.environ[NO_SUPERVISOR_ENV] = "1"
    if os.environ.get(SUPERVISED_ENV, "") == "1" or os.environ.get(NO_SUPERVISOR_ENV, "") == "1":
        return
    if "--check" in argv:
        return
    sys.exit(supervise(script_path, argv))


def supervise(script_path, argv):
    """Run the pipeline as a child process, watch it, and explain how it ended.

    The supervisor holds almost no memory, so when the machine runs out it
    is the pipeline that gets killed, and this process is still here to
    say so.

    Returns: the exit code for the shell (0 on success).
    """
    config_path, results_dir = _resolve_run_paths(argv)

    note = previous_run_note(results_dir)
    if note:
        sys.stderr.write("\n".join(note) + "\n")
        sys.stderr.flush()

    # A status file from an earlier run must not be mistaken for this one's.
    if results_dir is not None:
        try:
            os.remove(status_path(results_dir))
        except OSError:
            pass

    env = os.environ.copy()
    env[SUPERVISED_ENV] = "1"
    # When the pipeline is killed, Python's resource tracker (a helper of
    # the process pools) prints "There appear to be N leaked semaphore
    # objects" under the report. They are cleaned up anyway; hide it.
    env["PYTHONWARNINGS"] = ",".join(filter(None, [
        env.get("PYTHONWARNINGS", ""), "ignore::UserWarning:multiprocessing.resource_tracker",
    ]))
    env[PARENT_PID_ENV] = str(os.getpid())
    proc = subprocess.Popen([sys.executable, str(script_path), *argv], env=env)

    monitor = MemoryMonitor(proc.pid, results_dir)
    monitor.start()

    def forward(signum, _frame):
        try:
            proc.send_signal(signum)
        except OSError:
            pass

    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            try:
                signal.signal(getattr(signal, name), forward)
            except (OSError, ValueError):
                pass

    interrupted = False
    while True:
        try:
            returncode = proc.wait()
            break
        except KeyboardInterrupt:
            # Ctrl-C reaches the pipeline directly (same terminal). Pass it
            # on only if it is still running a while later, so that it is
            # not interrupted twice while cleaning up.
            interrupted = True
            try:
                returncode = proc.wait(timeout=10)
                break
            except subprocess.TimeoutExpired:
                forward(signal.SIGINT, None)
            except KeyboardInterrupt:
                forward(signal.SIGINT, None)

    monitor.stop()
    monitor.join(timeout=5)
    mem = monitor.summary()
    status = read_status(results_dir)
    status.setdefault("results_dir", results_dir)
    status.setdefault("config", str(config_path))

    _remove_empty_crash_trace(results_dir)

    if returncode == 0:
        _append_memory_table(results_dir, status, mem)
        return 0

    # The pipeline was killed before it could remove its own temp frames.
    temp_dir = status.get("temp_dir")
    if temp_dir and os.path.basename(temp_dir).startswith(TEMP_FRAMES_PREFIX):
        shutil.rmtree(temp_dir, ignore_errors=True)

    if returncode == EXIT_REPORTED:
        return 1

    if interrupted and not status.get("error"):
        status["error"] = {"kind": "interrupted"}

    lines = build_report(status, returncode=returncode, mem=mem)
    sys.stderr.write("\n".join(lines) + "\n")
    sys.stderr.flush()
    _mark_reported(results_dir, returncode)

    was_interrupted = (status.get("error") or {}).get("kind") == "interrupted"
    if results_dir is not None and os.path.isdir(results_dir) and not was_interrupted:
        write_debug_report(results_dir, lines, status, mem)

    if was_interrupted:
        return EXIT_INTERRUPTED
    signum = signal_from_returncode(returncode)
    return 128 + signum if signum is not None else 1


def _mark_reported(results_dir, returncode):
    """Note in the status file that this run's end was reported.

    A pipeline that was killed leaves its state at "running". Without this
    the next run would take it for a run that died unreported
    (previous_run_note) and explain it a second time.
    """
    status = read_status(results_dir)
    if not status or status.get("state") != "running":
        return
    status["state"] = "killed"
    status["returncode"] = returncode
    try:
        with open(status_path(results_dir), "w", encoding="utf-8") as f:
            json.dump(status, f)
    except OSError:
        pass


def _remove_empty_crash_trace(results_dir):
    """Drop crash_traces.log when nothing crashed, so a clean run leaves no empty file."""
    if results_dir is None:
        return
    path = os.path.join(results_dir, CRASH_TRACE_NAME)
    try:
        if os.path.getsize(path) == 0:
            os.remove(path)
    except OSError:
        pass


def _append_memory_table(results_dir, status, mem):
    """After a successful run, add the per-step memory table to run.log (or print it)."""
    lines = memory_table_lines(mem)
    if not lines:
        return
    text = "\n" + "\n".join(lines) + "\n"

    log_path = None if results_dir is None else os.path.join(results_dir, RUN_LOG_NAME)
    if not status.get("verbose", True) and log_path and os.path.isfile(log_path):
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(text)
            return
        except OSError:
            pass
    print(text)
