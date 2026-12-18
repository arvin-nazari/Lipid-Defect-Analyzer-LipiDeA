"""LipiDeA v1.1
By Arvin Nazari and Yu-ming M. Huang

Command for running:
    python main.py input.in

Test the settings and the machine without running anything:
    python main.py input.in --check

"""

__version__ = "1.1"


from pathlib import Path
import glob
import os
import sys
import tempfile
from types import SimpleNamespace

from lib import diagnostics

# A normal run is two processes: a small supervisor, which only watches, and
# the pipeline below it. If the pipeline is killed (out of memory, a job
# scheduler, a crash) the supervisor is still there to say what happened.
# This call starts the pipeline as a child and never returns when this
# process is the supervisor. It has to come before the heavy imports, so
# that the supervisor itself stays small. See lib/diagnostics.py.
if __name__ == "__main__":
    diagnostics.maybe_supervise(Path(__file__).resolve(), sys.argv[1:])

try:
    from lib.prep import (
        split_multiframe_pdb, get_or_build_frame_box_csv, get_or_check_frame_layout,
        atom_csv_problems, format_atom_csv_problems,
    )
    from lib.utilities import as_bool, cfg_path, get_value, load_input_file
    from lib import progress
    from lib import performance
    from lib.helpers import *
except (ImportError, MemoryError) as exc:
    # A missing package, or no memory left even to load them.
    diagnostics.fail_on_import_error(exc)

# MDAnalysis (through gsd) turns SIGTERM into a delayed sys.exit(1); give it
# back its default, so that `kill` stops the run at once. See
# default_sigterm in lib/diagnostics.py.
diagnostics.default_sigterm()

# ==================================================
# CPU workers
# ==================================================
# Process-pool worker count for Steps 2/5/6/7.2/7.3. Step 4's Numba thread count
# is independent (see run_step4_defect_finding in lib/helpers.py -- Numba
# picks its own default).
#
# The user's cpu_workers/workers key in input.in (applied in
# apply_user_config_overrides, lib/helpers.py) is the priority and is used
# verbatim across Steps 2, 5, 6, 7.2, 7.3. If the user does not set it, the
# default is a flat 4.

CPU_WORKERS = 4

# ==================================================
# Output folders (shared across steps)
# ==================================================
RESULTS_DIR_NAME = "results"
OUTPUT_DIR_NAME = "pdb_files"

OUTPUT_ROOT = ""                 # set by rebase_output_dirs
RESULTS_DIR = RESULTS_DIR_NAME
OUTPUT_DIR = OUTPUT_DIR_NAME
ATOM_CSV = os.path.join(RESULTS_DIR, "atom_info.csv")

MESH_DIR = os.path.join(RESULTS_DIR, "meshes")
MESH_UPPER_DIR = os.path.join(MESH_DIR, "upper")
MESH_LOWER_DIR = os.path.join(MESH_DIR, "lower")
MESH_NPZ_DIR = os.path.join(MESH_DIR, "npz")

FRAME_PATTERN = "frame_*.pdb"
# ==================================================
# Terminal output
# ==================================================
# verbose (input.in, on/off) picks between the two output modes. off is the
# default for a published release: every step prints a progress bar to the
# terminal and the full text output goes to RUN_LOG instead. on reproduces
# the original print-everything behavior and writes no log.
#
# Unrelated to DEFECT_VERBOSE, which is an internal Step-4 log-level switch.

VERBOSE_DEFAULT = False
RUN_LOG = os.path.join(RESULTS_DIR, "run.log")

# ==================================================
# Step 1: Atom CSV
# ==================================================
# Residue names that Step 1 flags "i" (ignore) automatically in
# results/atom_info.csv. Every bead of these residues is then dropped from
# Steps 2-4 (see the ignore mask in lib/prep.py). Not read from input.in --
# change here only.
#
# Matching is on the residue name after normalization (upper-cased, and
# truncated to 4 characters for CG), so "TIP3P" here would match "TIP3".
# "i" overrides input.in's `neutral`. An empty list turns automatic ignoring
# off; flagging rows "i" by hand in atom_info.csv still works.
IGNORE_RESNAMES = [
    # water
    "W", "TW", "SW", "WF", "PW", "SOL", "HOH", "WAT", "TIP3",
    # ions
    "ION", "NA", "CL", "K", "SOD", "CLA", "POT",
]

# ==================================================
# Step 2: Tiling and cutting
# ==================================================
TILE_NX = 3
TILE_NY = 3
CUT_SCALE = 1.5          # final cut window = 150% of each frame's PDB box in x/y

# Code-level debug option: keep_tiled writes the intermediate 3x3-tiled PDB
# to disk (before the cut window is taken back out of it). Not read from
# input.in -- change here only.
KEEP_TILED = False
TILED_DIR_NAME = "tiled"


# ==================================================
# Step 3: Mesh generation
# ==================================================

# ---- resume / mesh-crash recovery ----
MESH_RESUME = True
MESH_WORKER_ENV = "PACKING_PIPELINE_MESH_WORKER"
MESH_MAX_SEGFAULT_RESTARTS = 50

# ---- mesh selection (LeafletFinder) ----
USE_LEAFLET_FINDER = True
LEAFLET_CUTOFF = 15.0
LEAFLET_PBC = False

MIN_TRIANGLE_COUNT_DEFAULT = 2

# ---- triangle sizing ----
# The user-facing input only expose:
#   triangle_size   -> target mean triangle area in Å^2
#   triangle_max_cv -> triangle-area uniformity gate
#
TRIANGLE_TOLERANCE = 0.20
TRIANGLE_METHOD = "hybrid"
TRIANGLE_AUTO_SUBDIVIDE_METHOD = "loop"
TRIANGLE_MAX_SUBDIVIDE_ITERS = 6
TRIANGLE_REMESH_IF_NEEDED = True
TRIANGLE_MAX_ITERS = 2
TRIANGLE_REMESH_ITERS = 3

# ---- automatic edge trimming ----
AUTO_EDGE_TRIM = True

# ---- mesh manifold QC ----
MESH_MANIFOLD_QC = True


# ==================================================
# Step 4: Defect finding
# ==================================================
DEFECT_RESUME = True
DEFECT_INPUT_DIR = OUTPUT_DIR
DEFECT_NPZ_DIR = MESH_NPZ_DIR
DEFECT_ATOM_CSV = ATOM_CSV
DEFECT_OUTPUT_DIR = os.path.join(RESULTS_DIR, "defect", "raw")
DEFECT_RAW_UPPER_DIR = os.path.join(DEFECT_OUTPUT_DIR, "upper")
DEFECT_RAW_LOWER_DIR = os.path.join(DEFECT_OUTPUT_DIR, "lower")
DEFECT_RAW_NPZ_DIR = os.path.join(DEFECT_OUTPUT_DIR, "npz")

DEFECT_TRI_K = 48
DEFECT_FRAME_PAD = 4 # Naming 0001, four sig figs
DEFECT_SIGNED_LOWER = -30.0
DEFECT_SIGNED_UPPER = 30.0

DEFECT_TYPE_SIGNED_LOWER = -30.0
DEFECT_TYPE_SIGNED_UPPER = 30.0
DEFECT_HEAD_THRESHOLD = 0.50
DEFECT_RADIUS_SCALE = 1.0
DEFECT_GRID_SAMPLES = 21
DEFECT_MIN_TOTAL_COVERAGE = 0.0

DEFECT_STORE_DEBUG_NPZ = True
DEFECT_VERBOSE = False
DEFECT_SKIP_TRIANGLE_MAP = True
DEFECT_SKIP_RADIUS_LOG = True

# ==================================================
# Step 5: Deduplication
# ==================================================
DEDUP_INPUT_NPZ_DIR = DEFECT_RAW_NPZ_DIR
DEDUP_OUTPUT_NPZ_DIR = os.path.join(RESULTS_DIR, "defect", "cluster", "npz")

DEDUP_MIN_CLUSTER_SIZE = 1
DEDUP_MATCH_TOL = 10.0
DEDUP_FULL_CENTER_X = None #AUTO
DEDUP_FULL_CENTER_Y = None #AUTO

# ---- Open3D visualization DEBUG (Step 5) ----
DEDUP_VISUALIZE = False
DEDUP_VISUALIZE_FRAME = 0        # None = first eligible frame; or set an integer frame number
DEDUP_VISUALIZE_LEAFLET = "both"   # "upper", "lower", or "both"
DEDUP_VISUALIZE_LABELS = True      # True adds centroid spheres + prints cluster labels
DEDUP_VISUALIZE_MAX_FRAMES = 1      # Used only when DEDUP_VISUALIZE_FRAME is None


# ==================================================
# Step 6: Pruning
# ==================================================
# Step 6 uses the cluster NPZ files written by deduplication.
PRUNE_INPUT_NPZ_DIR = DEDUP_OUTPUT_NPZ_DIR
PRUNE_OUTPUT_DIR = os.path.join(RESULTS_DIR, "defect", "pruned")
PRUNE_UPPER_DIR = os.path.join(PRUNE_OUTPUT_DIR, "upper")
PRUNE_LOWER_DIR = os.path.join(PRUNE_OUTPUT_DIR, "lower")
PRUNE_NPZ_DIR = os.path.join(PRUNE_OUTPUT_DIR, "npz")

PRUNE_BRIDGE_PRUNE = True
PRUNE_BRIDGE_PRUNE_ALL = True
PRUNE_CSV_OUT = os.path.join(RESULTS_DIR, "pruned.csv")

# ---- Open3D visualization DEBUG (Step 6) ----
PRUNE_VISUALIZE = False
PRUNE_VISUALIZE_FRAME = 0        # None = first eligible frame; or set an integer frame number
PRUNE_VISUALIZE_LEAFLET = "both"   # "upper", "lower", or "both"
PRUNE_VISUALIZE_LABELS = True      # True adds centroid spheres + prints cluster labels
PRUNE_VISUALIZE_MAX_FRAMES = 1      # Used only when PRUNE_VISUALIZE_FRAME is None

# ==================================================
# Step 7.1: Analysis (fitting)
# ==================================================
# Step 7.1 uses the Step-6 CSV and writes only the requested fit plot + summary.
ANALYSIS_INPUT_CSV = PRUNE_CSV_OUT
ANALYSIS_OUTPUT_DIR = os.path.join(RESULTS_DIR, "fitting")
ANALYSIS_BIN_WIDTH = 1.0
ANALYSIS_DPI = 300

# ==================================================
# Step 7.2: layer classification
# ==================================================
CLASSIFY_MESH_NPZ_DIR = MESH_NPZ_DIR            # Step 3 frame_####_mesh_predefect.npz
CLASSIFY_PRUNED_NPZ_DIR = PRUNE_NPZ_DIR          # Step 6 frame_####_pruned_clusters_<side>.npz
CLASSIFY_OUTPUT_DIR = os.path.join(RESULTS_DIR, "classification")

CLASSIFY_LAYER_THICKNESS_TOL = 8.0    # Å band around apposition distance
CLASSIFY_LAYER_MAX_PAIR_DIST = 40.0   # Å; no opposite triangle within this -> monolayer
CLASSIFY_LAYER_BILAYER_FRAC = 0.5     # cluster is bilayer if >= this paired fraction


# ==================================================
# Step 7.3: curvature analysis
# ==================================================
CURVATURE_MESH_NPZ_DIR = MESH_NPZ_DIR              # Step 3 frame_####_mesh_predefect.npz
CURVATURE_OUTPUT_DIR = os.path.join(RESULTS_DIR, "curvature")
CURVATURE_NPZ_DIR = os.path.join(CURVATURE_OUTPUT_DIR, "npz")

CURVATURE_METHOD = "Scale Dependent Quadric Fitting"

# Number of H segments for the always-on curvature_fitting sub-analysis.
CURVATURE_FIT_SEGMENTS = 5


# ==================================================
# Post-run cleanup flags
# ==================================================
KEEP_PDB_FILES = True
KEEP_MESH_NPZ = True
KEEP_DEFECT_RAW_NPZ = True
KEEP_DEFECT_CLUSTER_NPZ = False
KEEP_DEFECT_PRUNED_NPZ = True
KEEP_CURVATURE_NPZ = True


# ==================================================
# Pipeline steps and resume aliases
# ==================================================
PIPELINE_STEPS = {
    1: "atom csv",
    2: "tiling and cutting",
    3: "mesh generation",
    4: "defect finding",
    5: "deduplication",
    6: "pruning",
    7.1: "fitting",
    7.2: "layer classification",
    7.3: "curvature",
}

STEP_ALIASES = {
    "1": 1, "step 1": 1, "atom": 1, "atom csv": 1, "atom_csv": 1, "csv": 1,
    "2": 2, "step 2": 2, "tiling": 2, "cutting": 2, "tiling and cutting": 2,
    "tile": 2, "cut": 2, "prep": 2,
    "3": 3, "step 3": 3, "mesh": 3, "mesh generation": 3,
    "4": 4, "step 4": 4, "defect": 4, "defects": 4, "defect finding": 4,
    "5": 5, "step 5": 5, "dedup": 5, "deduplication": 5, "periodic deduplication": 5,
    "6": 6, "step 6": 6, "prune": 6, "pruning": 6, "cluster pruning": 6,
    "7.1": 7.1, "step 7.1": 7.1, "fit": 7.1, "fitting": 7.1, "analysis": 7.1, "pi fit": 7.1,
    "7.2": 7.2, "step 7.2": 7.2, "layer classification": 7.2, "layers": 7.2, "classification": 7.2,
    "7.3": 7.3, "step 7.3": 7.3, "curvature": 7.3, "curvature analysis": 7.3,
}


# ==================================================
# Ignored legacy config keys
# ==================================================
IGNORED_CONFIG_KEYS = {
    "nx", "ny", "lx", "ly", "keep_tiled", "tiled_folder", "tiled_dir", "skip_cut",
    "mesh", "mesh_dir", "mesh_input", "resume",
    "smooth", "smooth_method", "smooth_iters", "smooth_lambda", "smooth_mu", "no_smooth_diag",
    "use_leaflet_finder", "leaflet_select", "leaflet_cutoff", "leaflet_pbc",
    "triangle_tolerance", "triangle_method", "triangle_auto_subdivide_method",
    "triangle_max_subdivide_iters", "triangle_remesh_if_needed",
    "triangle_max_iters", "triangle_remesh_iters",
    "edge_cut_x_pct", "edge_cut_y_pct",
    "defect_input", "defect_npz", "defect_list", "defect_output",
    "tri_k", "signed_lower", "signed_upper", "head_threshold",
    "radius_scale", "grid_samples", "store_debug_npz",
    "skip_triangle_map", "skip_radius_log", "threads",
    "npz_dir", "leaflet", "min_cluster_size", "visualize", "frame", "no_labels",
    "full_center_x", "full_center_y", "periodic_lx", "periodic_ly", "match_tol",
    "csv_out", "bridge_prune", "bridge_prune_all",
}


# ==================================================
# Recognized config keys
# ==================================================
# Every key (and accepted alias) the pipeline reads from input.in. The
# start-up check warns about any key in input.in that is in neither this
# set nor IGNORED_CONFIG_KEYS, which is how a typo like "triangle_sise" gets
# noticed instead of silently falling back to the default. A new option has
# to be added here too.
KNOWN_CONFIG_KEYS = {
    "verbose", "cpu_workers", "workers", "resume_from",
    "input", "model", "neutral", "custom_ff",
    "res_name", "atom_name",
    "triangle_size", "triangle_area", "triangle_max_cv", "min_triangle_count",
    "triangle_kd_tree",
    "output_name_prefix", "output name prefix",
    "fit_output_prefix", "analysis_output_prefix", "classification_output_prefix",
    "curvature_output_prefix", "out_prefix",
    "fitting",
    "min_defect_size", "min defect size", "fit_min_defect_size", "analysis_min_defect_size",
    "max_defect_size", "max defect size", "fit_max_defect_size", "analysis_max_defect_size",
    "min_probability", "min probability", "fit_min_probability", "analysis_min_probability",
    "cluster_count", "clusters_per_frame", "coverage", "distribution", "defect_type_coverage",
    "layer_analysis", "layer_thickness", "layer_thickness_tol", "layer_max_pair_dist",
    "layer_bilayer_frac", "layer_defect_mesh",
    "curvature_analysis", "curvature_full_mesh", "curvature_defect_mesh", "curvature_frames",
}


# ==================================================
# Output path rebasing
# ==================================================
# Every path constant defined above, in definition order. Order does not
# matter for correctness (each value is joined onto the base independently,
# not rebuilt from its parent), but keeping it grouped by step makes an
# omission easy to spot.

_REBASE_PATH_GLOBALS = (
    "RESULTS_DIR", "OUTPUT_DIR", "ATOM_CSV",
    "MESH_DIR", "MESH_UPPER_DIR", "MESH_LOWER_DIR", "MESH_NPZ_DIR",
    "RUN_LOG",
    "DEFECT_INPUT_DIR", "DEFECT_NPZ_DIR", "DEFECT_ATOM_CSV",
    "DEFECT_OUTPUT_DIR", "DEFECT_RAW_UPPER_DIR", "DEFECT_RAW_LOWER_DIR",
    "DEFECT_RAW_NPZ_DIR",
    "DEDUP_INPUT_NPZ_DIR", "DEDUP_OUTPUT_NPZ_DIR",
    "PRUNE_INPUT_NPZ_DIR", "PRUNE_OUTPUT_DIR", "PRUNE_UPPER_DIR",
    "PRUNE_LOWER_DIR", "PRUNE_NPZ_DIR", "PRUNE_CSV_OUT",
    "ANALYSIS_INPUT_CSV", "ANALYSIS_OUTPUT_DIR",
    "CLASSIFY_MESH_NPZ_DIR", "CLASSIFY_PRUNED_NPZ_DIR", "CLASSIFY_OUTPUT_DIR",
    "CURVATURE_MESH_NPZ_DIR", "CURVATURE_OUTPUT_DIR", "CURVATURE_NPZ_DIR",
)


def rebase_output_dirs(base_dir):
    """Rewrite every output path constant in this module to sit under base_dir.

    base_dir: folder to write into, i.e. input_pdb.parent.
    Returns: the resolved base folder as a str.
    """
    g = globals()
    base = str(Path(base_dir).resolve())

    for name in _REBASE_PATH_GLOBALS:
        g[name] = os.path.join(base, g[name])

    g["OUTPUT_ROOT"] = base

    # A path constant added above but not listed in _REBASE_PATH_GLOBALS
    # would still be relative here, and its output would silently land in
    # the current working directory instead of next to the input PDB.
    # Fail loudly rather than scatter files.
    stray = sorted(
        name
        for name, value in g.items()
        if name.isupper()
        and not name.endswith("_NAME")
        and isinstance(value, str)
        and (
            value in (RESULTS_DIR_NAME, OUTPUT_DIR_NAME)
            or value.startswith(RESULTS_DIR_NAME + os.sep)
            or value.startswith(OUTPUT_DIR_NAME + os.sep)
        )
    )
    if stray:
        raise RuntimeError(
            "Output path constant(s) missing from _REBASE_PATH_GLOBALS: "
            + ", ".join(stray)
            + ". Add them there so they are rebased with the rest."
        )

    return base

# ==================================================
# Entry point
# ==================================================


def print_welcome_banner():
    banner = r"""
==================================================
 _     _       _______      ___  
| |   (_)     (_)  _  \    / _ \ 
| |    _ _ __  _| | | |___/ /_\ \
| |   | | '_ \| | | | / _ \  _  |
| |___| | |_) | | |/ /  __/ | | |
\_____/_| .__/|_|___/ \___\_| |_/
        | |                      
        |_|                      
        
  LipiDeA {version} -- Lipid Defect Analyzer
  Arvin Nazari and Yu-ming M. Huang
==================================================
""".format(version=__version__)
    progress.notice(banner)

def is_mesh_worker_process():
    """True when this process is the isolated Step-3 mesh worker, re-invoked as a subprocess.

    Set by run_step3_mesh_generation_with_failsafe (lib/helpers.py), which
    launches this same script again with MESH_WORKER_ENV=1 in the child's
    environment. main() checks this at startup and, if true, jumps straight
    to run_step3_mesh_generation instead of running the normal pipeline --
    see main()'s own comment at that check for why (segfault isolation).
    """
    return os.environ.get(MESH_WORKER_ENV, "") == "1"



def steps_to_run(cfg, resume_from_step):
    """The pipeline steps this run will execute: from resume_from on, minus 7.2/7.3 when switched off."""
    will_run = {s for s in PIPELINE_STEPS if should_run_step(s, resume_from_step)}
    if not as_bool(get_value(cfg, "layer_analysis", default="on"), default=True):
        will_run.discard(7.2)
    if not as_bool(get_value(cfg, "curvature_analysis", default="on"), default=True):
        will_run.discard(7.3)
    return will_run


def resource_plan(cfg, resume_from_step, model):
    """The settings the start-up memory and disk estimates need (see lib/estimate.py)."""
    def on(key):
        return as_bool(get_value(cfg, key, default="on"), default=True)

    return {
        "steps": sorted(steps_to_run(cfg, resume_from_step)),
        "triangle_size": float(get_value(cfg, "triangle_size", "triangle_area", default=1.0)),
        "ignore_resnames": IGNORE_RESNAMES,
        "model": model,
        "toggles": {
            key: on(key)
            for key in ("layer_defect_mesh", "curvature_full_mesh", "curvature_defect_mesh")
        },
    }


def missing_resume_inputs(cfg, resume_from_step):
    """List outputs of skipped steps that a step about to run needs but cannot find.

    Used only for the start-up warning (diagnostics.run_preflight): with
    resume_from: N, Steps 1..N-1 do not run, so whatever they wrote has to
    be on disk already. Steps 7.2 and 7.3 count only when switched on.

    Returns: list of (path, producing step, needing step).
    """
    will_run = steps_to_run(cfg, resume_from_step)

    # (producing step, path, file pattern or None for a single file, needing steps)
    outputs = [
        (1, ATOM_CSV, None, (4,)),
        (2, OUTPUT_DIR, FRAME_PATTERN, (3, 4)),
        (3, MESH_NPZ_DIR, "frame_*_mesh_predefect.npz", (4, 7.2, 7.3)),
        (4, DEFECT_RAW_NPZ_DIR, "frame_*_radius_defects.npz", (5,)),
        (5, DEDUP_OUTPUT_NPZ_DIR, "*.npz", (6,)),
        (6, PRUNE_CSV_OUT, None, (7.1,)),
        (6, PRUNE_NPZ_DIR, "*.npz", (7.2, 7.3)),
    ]

    missing = []
    for producer, path, pattern, consumers in outputs:
        if producer in will_run:
            continue
        needed_by = sorted(will_run.intersection(consumers))
        if not needed_by:
            continue
        found = os.path.isfile(path) if pattern is None else bool(glob.glob(os.path.join(path, pattern)))
        if not found:
            missing.append((path, producer, needed_by[0]))
    return missing


def stop_if_atom_csv_has_problems(problems):
    """Stop the run with a plain report when atom_info.csv has rows Step 4 cannot use.

    problems: list from lib/prep.py atom_csv_problems.
    """
    if problems:
        n_rows = len({(res, name) for res, name, _ in problems})
        raise diagnostics.AtomCsvNeedsFix(ATOM_CSV, format_atom_csv_problems(problems), n_rows)


def step_outputs():
    """{step: [files and folders the step writes]}, for the disk line of the performance summary."""
    return {
        1: [ATOM_CSV],
        2: [OUTPUT_DIR],
        3: [MESH_DIR],
        4: [DEFECT_OUTPUT_DIR],
        5: [os.path.dirname(DEDUP_OUTPUT_NPZ_DIR)],
        6: [PRUNE_OUTPUT_DIR, PRUNE_CSV_OUT],
        7.1: [ANALYSIS_OUTPUT_DIR],
        7.2: [CLASSIFY_OUTPUT_DIR],
        7.3: [CURVATURE_OUTPUT_DIR],
    }


def run_pipeline():
    # Usage:
    #   python main.py input.in
    # If no config file is given, it uses input.in in the current folder.
    check_only = "--check" in sys.argv[1:]
    config_args = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    config_path = Path(config_args[0]) if config_args else Path("input.in")
    config_path = config_path.resolve()
    config_dir = config_path.parent
    script_dir = Path(__file__).resolve().parent

    cfg = load_input_file(config_path)

    # The output folder is made next to the input PDB.
    input_pdb = cfg_path(get_value(cfg, "input", default=None), config_dir)
    input_found = input_pdb is not None and input_pdb.is_file()
    if input_found:
        rebase_output_dirs(input_pdb.parent)

    configure_pipeline_helpers(SimpleNamespace(**{
        name: value
        for name, value in globals().items()
        if name.isupper()
    }))

    # Every setting, checked now with the rules the steps use later. The
    # problems are reported by run_preflight below, together with the rest
    # of the start-up check; until then cfg holds only the usable values
    # (defaults in place of bad ones). Without an input file there is no
    # output folder to report into, so that stops here, listing them all.
    setting_problems, cfg = check_settings(cfg, config_dir)
    if not input_found:
        raise diagnostics.StartupProblems(setting_problems, config_path.name)

    apply_user_config_overrides(cfg)

    # Output mode. The Step-3 mesh worker is a subprocess whose fd 1 its
    # parent already pointed at the run log, so it draws bars but must not
    # open or swap that log a second time.
    worker_mode = is_mesh_worker_process()
    verbose = as_bool(
        get_value(cfg, "verbose", default=("on" if VERBOSE_DEFAULT else "off")),
        default=VERBOSE_DEFAULT,
    )
    os.makedirs(RESULTS_DIR, exist_ok=True)
    progress.configure(
        verbose=verbose,
        log_path=(None if worker_mode else RUN_LOG),
        capture_stdout=not worker_mode,
    )
    # The user's value, read again here: apply_user_config_overrides sets it
    # inside lib/helpers.py, not in this module's CPU_WORKERS.
    cpu_workers = max(1, int(get_value(cfg, "cpu_workers", "workers", default=CPU_WORKERS)))
    diagnostics.configure(
        results_dir=RESULTS_DIR,
        config_path=config_path,
        log_path=RUN_LOG,
        verbose=verbose,
        worker=worker_mode,
        settings={
            "version": __version__,
            "input": str(input_pdb.resolve()),
            "cpu_workers": cpu_workers,
        },
    )

    try:
        if not worker_mode:
            print_welcome_banner()
            progress.notice(f"Output folder: {OUTPUT_ROOT}")
            if not verbose:
                progress.notice(f"verbose: off -> full output goes to {RUN_LOG}")

            # Temporary files an earlier, killed run could not clean up.
            for stale in diagnostics.remove_stale_temp_frames(OUTPUT_ROOT, OUTPUT_DIR):
                print(f"[cleanup] Removed a leftover temporary file from an earlier run: {stale}")

        model = str(get_value(cfg, "model", default="CG")).upper().strip()

        # input_pdb was resolved, validated, and used as the output base at
        # the top of main() -- see rebase_output_dirs there.
        output_dir = Path(OUTPUT_DIR)
        output_csv = Path(ATOM_CSV)
        tiled_dir = output_dir / TILED_DIR_NAME

        # Mesh worker mode is internal. It is used only by the parent process to
        # isolate Step 3 so a C/C++ segfault does not kill the whole pipeline.
        if worker_mode:
            with progress.step(3, PIPELINE_STEPS[3]):
                run_step3_mesh_generation(cfg, config_dir, output_dir)
            return

        resume_from_step = parse_resume_from_step(get_value(cfg, "resume_from", default=""))
        min_triangle_count = get_min_triangle_count(cfg)

        ignored_keys = sorted(k for k in cfg if k in IGNORED_CONFIG_KEYS)
        if ignored_keys:
            print(
                "[info] Ignoring legacy config key(s): "
                + ", ".join(ignored_keys)
                + ". These settings are fixed/internal in main.py."
            )

        print(f"Resume from: step {resume_from_step} ({PIPELINE_STEPS.get(resume_from_step, 'unknown')})")

        # Frames glued together (no END or ENDMDL between them) or frames of
        # different sizes stop the run here, before anything reads the whole
        # trajectory as one frame. Also run by --check. Cached in
        # results/frame_check.json while the input file is unchanged.
        frame_layout = get_or_check_frame_layout(input_pdb, RESULTS_DIR)

        # Machine report, memory and disk estimates, and cheap checks for
        # problems that would otherwise only show up later in the run. Shown
        # on the terminal in both output modes. Warnings, except a run that
        # cannot fit in memory even with cpu_workers: 1, which stops here.
        diagnostics.run_preflight(
            version=__version__,
            cfg=cfg,
            config_path=config_path,
            input_pdb=input_pdb,
            resume_from_step=resume_from_step,
            cpu_workers=cpu_workers,
            known_keys=KNOWN_CONFIG_KEYS | IGNORED_CONFIG_KEYS,
            missing_inputs=missing_resume_inputs(cfg, resume_from_step),
            run_plan=resource_plan(cfg, resume_from_step, model),
            check_only=check_only,
            frame_layout=frame_layout,
            setting_problems=setting_problems,
        )
        if check_only:
            diagnostics.mark_finished("checked")
            return

        # A run that resumes past Step 1 uses the atom_info.csv already on
        # disk. Check it now, before anything is computed, so a row left
        # UNKNOWN stops the run here instead of hours later in Step 4.
        if not should_run_step(1, resume_from_step) and any(
            should_run_step(s, resume_from_step) for s in (2, 3, 4)
        ) and os.path.isfile(ATOM_CSV):
            stop_if_atom_csv_has_problems(atom_csv_problems(ATOM_CSV))

        # Canonical per-frame box size (X, Y, Z), cached to results/box_size.csv.
        # Computed regardless of resume_from: Steps 2/5/7 can each be entered
        # directly without Step 1 having run this session, and all three need it.
        frame_box_xyz = get_or_build_frame_box_csv(input_pdb, RESULTS_DIR)

        # Time, CPU, memory and disk of every step, reported as each one ends
        # (see lib/performance.py).
        performance.configure(
            results_dir=RESULTS_DIR,
            cpu_workers=cpu_workers,
            frames=len(frame_box_xyz),
            outputs=step_outputs(),
            estimates=diagnostics.memory_estimates,
        )

        temp_frames = None
        input_dir = None

        if should_run_step(1, resume_from_step) or should_run_step(2, resume_from_step):
            if resume_from_step <= 2:
                # Next to the output, not in the system temp folder: /tmp is
                # often RAM-backed (tmpfs), where a multi-GB trajectory split
                # into frames would be held in memory for the whole run.
                temp_frames = tempfile.TemporaryDirectory(
                    prefix=diagnostics.TEMP_FRAMES_PREFIX, dir=OUTPUT_ROOT
                )
                diagnostics.note_temp_dir(temp_frames.name)
                input_dir = Path(temp_frames.name)
                n_split = split_multiframe_pdb(input_pdb, input_dir, frame_prefix="frame")
                print(f"Split multi-frame PDB into {n_split} temporary frame files: {input_dir}")
                for text in diagnostics.split_frame_warnings(input_dir, FRAME_PATTERN):
                    diagnostics.show(f"WARNING: {text}")

        if should_run_step(1, resume_from_step):
            # No frame loop to count: Step 1 reads one frame, so its bar is a
            # spinner rather than a fraction.
            with performance.measure(1, PIPELINE_STEPS[1]), progress.step(1, PIPELINE_STEPS[1]):
                atom_problems = run_step1_atom_csv(
                    cfg=cfg,
                    config_path=config_path,
                    config_dir=config_dir,
                    script_dir=script_dir,
                    input_pdb=input_pdb,
                    input_dir=input_dir,
                    output_csv=output_csv,
                    model=model,
                )
            # Rows the force field could not fill in: the user fixes them in
            # atom_info.csv and resumes from Step 2.
            stop_if_atom_csv_has_problems(atom_problems)

        if should_run_step(2, resume_from_step):
            if input_dir is None:
                raise RuntimeError("Internal error: Step 2 requires split temporary PDB frames.")
            with performance.measure(2, PIPELINE_STEPS[2]), progress.step(2, PIPELINE_STEPS[2]):
                run_step2_tiling_and_cutting(
                    input_dir=input_dir,
                    output_dir=output_dir,
                    tiled_dir=tiled_dir,
                    frame_box_xyz=frame_box_xyz,
                )

        # Steps 1-2 were the only readers of the split frames.
        if temp_frames is not None:
            temp_frames.cleanup()
            temp_frames = None
            diagnostics.note_temp_dir(None)

        if should_run_step(3, resume_from_step):
            # No progress.step here on purpose: Step 3 runs in a subprocess and
            # draws its own bar from inside, where the frame count is known.
            with performance.measure(3, PIPELINE_STEPS[3]):
                run_step3_mesh_generation_with_failsafe(
                    config_path,
                    script_path=Path(__file__).resolve(),
                    worker_env=MESH_WORKER_ENV,
                    max_restarts=MESH_MAX_SEGFAULT_RESTARTS,
                )

        if should_run_step(4, resume_from_step):
            with performance.measure(4, PIPELINE_STEPS[4]), progress.step(4, PIPELINE_STEPS[4]):
                run_step4_defect_finding()

        cluster_npz_dir = PRUNE_INPUT_NPZ_DIR

        if should_run_step(5, resume_from_step):
            with performance.measure(5, PIPELINE_STEPS[5]), progress.step(5, PIPELINE_STEPS[5]):
                cluster_npz_dir = run_step5_deduplication(
                    frame_box_xyz=frame_box_xyz,
                    min_triangle_count=min_triangle_count,
                )

        if should_run_step(6, resume_from_step):
            with performance.measure(6, PIPELINE_STEPS[6]), progress.step(6, PIPELINE_STEPS[6]):
                run_step6_pruning(
                    cluster_npz_dir=cluster_npz_dir,
                    min_triangle_count=min_triangle_count,
                )

        if should_run_step(7.1, resume_from_step):
            with performance.measure(7.1, PIPELINE_STEPS[7.1]), progress.step(7.1, PIPELINE_STEPS[7.1]):
                run_step7_fitting(cfg=cfg, frame_box_xyz=frame_box_xyz)

        if should_run_step(7.2, resume_from_step):
            with performance.measure(7.2, PIPELINE_STEPS[7.2]), progress.step(7.2, PIPELINE_STEPS[7.2]):
                run_step8_layers(cfg)

        if should_run_step(7.3, resume_from_step):
            with performance.measure(7.3, PIPELINE_STEPS[7.3]), progress.step(7.3, PIPELINE_STEPS[7.3]):
                run_step9_curvature_cfg(cfg)

        run_post_pipeline_cleanup()

        summary_path = performance.write_summary()
        if summary_path is not None:
            progress.notice(f"Performance summary: {summary_path}")

        diagnostics.mark_finished()
        progress.notice("🎉 Full pipeline finished successfully.")
    finally:
        progress.close()


def main():
    """Run the pipeline, and turn anything that goes wrong into a plain report.

    Every exception ends up in diagnostics.handle_failure, which records
    what failed and where (results/run_status.json, traceback in
    results/run.log). The supervisor process then prints one report with
    the likely cause, what to try, and how to resume.
    """
    try:
        run_pipeline()
    except SystemExit:
        raise
    except BaseException as exc:
        sys.exit(diagnostics.handle_failure(exc))


if __name__ == "__main__":
    main()
