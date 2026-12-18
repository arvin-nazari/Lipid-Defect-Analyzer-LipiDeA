"""
Rough memory and disk estimates for a run, made before it starts.

Everything comes from a quick look at the input PDB -- its size and its first
frame only -- plus a few settings from input.in. Nothing is run. The
numbers are meant to tell a run that clearly fits from one that clearly does
not, not to predict use to the megabyte.

How it works:

  Triangles per frame. Step 3 meshes both leaflets over the Step 2 cut
  window, which is CUT_SCALE (1.5) times the box in x and y, with triangles
  of mean area triangle_size. For a flat membrane that is

      triangles = 2 * 1.5^2 * Lx * Ly / triangle_size

  which matched Step 3 within 2% on flat test systems. A curved membrane has
  more area than its box, so the estimate is low there.

  Memory. Each step needs a fixed base (the Python process with its
  libraries) plus, for every frame it holds at once, an amount that grows
  with the atoms (Steps 1-2) or the triangles (Steps 3-7.3) of that frame.
  Pool steps hold cpu_workers frames at once; Steps 3 and 4 hold one. The
  coefficients in STEP_MEMORY were measured with the kernel's own counter
  on test systems from 9,000 to 166,000 atoms per frame.

  Disk. Each output folder grows by a fixed number of bytes per atom or per
  triangle for every frame, measured on the same test systems.

Standard library only, like lib/diagnostics.py.
"""

from pathlib import Path
import os

# ==================================================
# Settings the estimate shares with the pipeline
# ==================================================

CUT_SCALE = 1.5                 # Step 2 cut window, main.py CUT_SCALE
TILE_COPIES = 9                 # Step 2 tiles each frame 3 x 3
PDB_LINE_BYTES = 81             # one ATOM line in a written PDB, newline included
GB = 1024.0 ** 3

POOL_STEPS = (2, 5, 6, 7.2, 7.3)    # steps that run cpu_workers frames side by side


# ==================================================
# Measured coefficients
# ==================================================
# Memory per step:  base + workers_at_once * (per_worker + per_unit * units)
#   base        bytes: the main pipeline process
#   per_worker  bytes: a worker process before it loads a frame (Step 7.3
#               starts a fresh Python for each worker, the others fork)
#   per_unit    bytes for each unit of the frame a worker holds
#   unit        "atom_copies": atoms Step 2 holds per frame (see _units)
#               "triangles":   triangles per frame
#
# Measured on 2026-11-22: peak anonymous memory (the kernel's cgroup counter,
# page cache left out), sampled every 0.1 s, LipiDeA 1.2 on Martini 3
# systems of 8,901 / 20,328 / 82,500 / 165,705 atoms per frame (57,000 to
# 936,000 triangles), each with cpu_workers 1 and 4. The fit was within 1%
# for Step 2 and within 9% for Steps 3-4 on every run. Steps 5-7.3 were
# rounded up, so they overestimate: they are never the peak.
STEP_MEMORY = {
    1:   {"base": 0.27 * GB, "per_worker": 0.0,       "per_unit": 0,    "unit": "atom_copies"},
    2:   {"base": 0.26 * GB, "per_worker": 0.01 * GB, "per_unit": 900,  "unit": "atom_copies"},
    3:   {"base": 0.60 * GB, "per_worker": 0.0,       "per_unit": 1500, "unit": "triangles"},
    4:   {"base": 0.31 * GB, "per_worker": 0.0,       "per_unit": 1000, "unit": "triangles"},
    5:   {"base": 0.32 * GB, "per_worker": 0.05 * GB, "per_unit": 400,  "unit": "triangles"},
    6:   {"base": 0.32 * GB, "per_worker": 0.05 * GB, "per_unit": 400,  "unit": "triangles"},
    7.1: {"base": 0.38 * GB, "per_worker": 0.0,       "per_unit": 300,  "unit": "triangles"},
    7.2: {"base": 0.45 * GB, "per_worker": 0.0,       "per_unit": 250,  "unit": "triangles"},
    7.3: {"base": 0.11 * GB, "per_worker": 0.32 * GB, "per_unit": 550,  "unit": "triangles"},
}

# Disk per frame, for each output folder: bytes per unit, measured on the
# same runs (they agreed within 1% for pdb_files and meshes, within a
# factor of 2 for the small defect folders; the largest value is used).
#   step       the step that writes the folder
#   toggle     .in settings that must all be on for it to be written
#   temporary  "early": deleted after Step 2 (the split input frames)
#              "late":  deleted at the end of a run (Step 5 clusters,
#                       main.py KEEP_DEFECT_CLUSTER_NPZ = False)
DISK_PER_FRAME = {
    "split input frames":          {"step": 2, "per_unit": 1.0, "unit": "input_bytes", "temporary": "early"},
    "pdb_files":                   {"step": 2, "per_unit": 82, "unit": "cut_atoms"},
    "results/meshes":              {"step": 3, "per_unit": 104, "unit": "triangles"},
    "results/defect/raw":          {"step": 4, "per_unit": 25, "unit": "triangles"},
    "results/defect/cluster":      {"step": 5, "per_unit": 11, "unit": "triangles", "temporary": "late"},
    "results/defect/pruned":       {"step": 6, "per_unit": 28, "unit": "triangles"},
    "results/fitting":             {"step": 7.1, "per_unit": 2, "unit": "triangles"},
    "results/classification":      {"step": 7.2, "per_unit": 6, "unit": "triangles",
                                    "toggle": ("layer_defect_mesh",)},
    "results/curvature/npz":       {"step": 7.3, "per_unit": 17, "unit": "triangles"},
    "results/curvature/full_mesh": {"step": 7.3, "per_unit": 32, "unit": "triangles",
                                    "toggle": ("curvature_full_mesh",)},
    "results/curvature/defects":   {"step": 7.3, "per_unit": 4, "unit": "triangles",
                                    "toggle": ("curvature_defect_mesh",)},
}


# ==================================================
# Reading the input
# ==================================================

def scan_input(input_pdb, ignore_resnames=(), model="CG"):
    """Look at the size and the first frame of a multi-frame PDB.

    ignore_resnames: residues Step 2 drops (main.py's IGNORE_RESNAMES).

    Returns: dict with
        file_bytes    size of the input file
        frame_bytes   size of the first frame (up to and including its END
                      or ENDMDL, same frame rule as lib/prep.py)
        frames        estimated frame count, file_bytes / frame_bytes
        atoms         atoms in the first frame
        kept_atoms    atoms Step 2 keeps (water and ions dropped)
        lx, ly        box of the first frame, from CRYST1 or else the atom extent
    or None if the file cannot be read or has no atoms.
    """
    ignore = {_normalize(r, model) for r in ignore_resnames}
    atoms = kept = frame_bytes = 0
    cryst1 = None
    xs = [float("inf"), float("-inf")]
    ys = [float("inf"), float("-inf")]

    try:
        file_bytes = os.path.getsize(input_pdb)
        with open(input_pdb, "rb") as f:
            for raw in f:
                frame_bytes += len(raw)
                rec = raw[:6].strip()
                if rec in (b"ATOM", b"HETATM"):
                    atoms += 1
                    resname = raw[17:21].decode("ascii", "replace")
                    if _normalize(resname, model) not in ignore:
                        kept += 1
                    try:
                        x, y = float(raw[30:38]), float(raw[38:46])
                    except ValueError:
                        continue
                    xs[0], xs[1] = min(xs[0], x), max(xs[1], x)
                    ys[0], ys[1] = min(ys[0], y), max(ys[1], y)
                elif rec == b"CRYST1" and cryst1 is None:
                    try:
                        cryst1 = (float(raw[6:15]), float(raw[15:24]))
                    except ValueError:
                        pass
                elif rec in (b"END", b"ENDMDL") and atoms:
                    break
    except OSError:
        return None

    if not atoms:
        return None

    lx, ly = cryst1 if cryst1 else (xs[1] - xs[0], ys[1] - ys[0])
    return {
        "file_bytes": file_bytes,
        "frame_bytes": frame_bytes,
        "frames": max(1, int(round(file_bytes / max(frame_bytes, 1)))),
        "atoms": atoms,
        "kept_atoms": kept,
        "lx": lx,
        "ly": ly,
    }


def _normalize(resname, model):
    """Same rule as lib/prep.py normalize_resname: upper case, 4 characters for CG."""
    r = (resname or "").strip().upper()
    return r[:4] if str(model).upper() == "CG" else r


def triangles_per_frame(scan, triangle_size):
    """Triangles Step 3 makes per frame, both leaflets, for a flat membrane."""
    return 2.0 * CUT_SCALE ** 2 * scan["lx"] * scan["ly"] / max(float(triangle_size), 1e-6)


def _units(scan, triangle_size):
    """The size measures the coefficients are per unit of."""
    return {
        # Step 2 parses the frame, then holds the kept atoms tiled 3 x 3
        # twice over: the tiled copy and the same copy read back in.
        "atom_copies": scan["atoms"] + 2 * TILE_COPIES * scan["kept_atoms"],
        # Atoms in a prepared (cut) frame.
        "cut_atoms": CUT_SCALE ** 2 * scan["kept_atoms"],
        "triangles": triangles_per_frame(scan, triangle_size),
        # The temporary split copy of the input.
        "input_bytes": scan["frame_bytes"],
    }


# ==================================================
# Estimates
# ==================================================

def workers_at_once(step, cpu_workers, frames):
    """How many frames a step holds in memory at the same time."""
    if step in (2, 5, 6):
        return max(1, min(cpu_workers, frames))
    # 7.2 and 7.3 run one job per frame and leaflet.
    if step in (7.2, 7.3):
        return max(1, min(cpu_workers, 2 * frames))
    return 1


def estimate_memory(scan, triangle_size, cpu_workers, steps):
    """Peak memory of each step that will run.

    steps: the pipeline steps this run will execute.
    Returns: (per_step, peak_step) -- {step: bytes} and the step with the
             largest estimate.
    """
    units = _units(scan, triangle_size)
    per_step = {}
    for step in steps:
        coef = STEP_MEMORY.get(step)
        if coef is None:
            continue
        n = workers_at_once(step, cpu_workers, scan["frames"])
        per_frame = coef["per_worker"] + coef["per_unit"] * units[coef["unit"]]
        per_step[step] = coef["base"] + n * per_frame
    peak_step = max(per_step, key=per_step.get) if per_step else None
    return per_step, peak_step


def largest_workers_that_fit(scan, triangle_size, steps, budget, cpu_workers):
    """The largest cpu_workers below the current value whose estimate fits in budget, or None."""
    for workers in range(int(cpu_workers) - 1, 0, -1):
        per_step, peak_step = estimate_memory(scan, triangle_size, workers, steps)
        if peak_step is not None and per_step[peak_step] <= budget:
            return workers
    return None


def estimate_disk(scan, triangle_size, steps, toggles):
    """Disk space the run will need, in bytes.

    toggles: dict of the .in settings that switch outputs off:
             layer_analysis, layer_defect_mesh, curvature_analysis,
             curvature_full_mesh, curvature_defect_mesh (all bool).
    Returns: (peak, kept, per_folder) -- the most in use at once during the
             run, what is left afterwards, and {folder: bytes}.

    The split input frames exist only until Step 2 finishes, so they count
    together with pdb_files; Step 5's cluster files last until the end of
    the run, so they count on top of everything else.
    """
    units = _units(scan, triangle_size)
    frames = scan["frames"]
    per_folder = {}
    for folder, coef in DISK_PER_FRAME.items():
        if coef["step"] not in steps:
            continue
        toggle = coef.get("toggle")
        if toggle and not all(toggles.get(t, True) for t in toggle):
            continue
        per_folder[folder] = frames * coef["per_unit"] * units[coef["unit"]]

    def total(kind):
        return sum(v for f, v in per_folder.items() if DISK_PER_FRAME[f].get("temporary") == kind)

    kept = total(None)
    early = total("early") + per_folder.get("pdb_files", 0.0)
    late = kept + total("late")
    return max(early, late), kept, per_folder
