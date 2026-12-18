"""Pipeline orchestration: one run_stepN_* function per pipeline step.

Called exclusively from main.py's main(), which drives the whole run:
    if should_run_step(N, resume_from_step): run_stepN_...(...)
for N in 1..9, plus run_post_pipeline_cleanup() at the end (the per-step
performance summary is lib/performance.py). This file owns no step's actual
algorithm -- each run_stepN_* function is a thin layer that reads input.in
config, prints a step header, and calls into the real implementation
living in lib/prep.py, lib/mesh.py,
lib/defects.py, lib/cleanup.py, lib/analysis.py, lib/classify.py, or
lib/curvature.py.

Two different import styles are used for those modules, deliberately:
  from .prep import *      } functions from these three land directly in
  from .utilities import * } this module's namespace -- e.g. get_value(...),
  from .mesh import *      } cfg_path(...), process_pdb_to_meshes(...) are
                            } called bare, with no module prefix.
  from . import defects as defect_tools    } these four are namespaced --
  from . import cleanup as cleanup_tools   } defect_tools.xxx(...),
  from . import analysis as analysis_tools } cleanup_tools.xxx(...), etc.
  from . import classify as classify_tools }
  from . import curvature as curvature_tools

Workflow constants (RESULTS_DIR, MESH_NPZ_DIR, DEFECT_TRI_K, and every other
ALL_CAPS name referenced but not defined in this file) are not defined
here -- they live in main.py and are injected into this module's globals by
configure_pipeline_helpers, called once at the start of main.py's main().
"""


from pathlib import Path
from types import SimpleNamespace
from collections import Counter, defaultdict
import logging
import os
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from .prep import *
from .utilities import *
from .mesh import *
from . import defects as defect_tools
from . import cleanup as cleanup_tools
from . import analysis as analysis_tools
from . import classify as classify_tools
from . import curvature as curvature_tools
from . import progress
from . import diagnostics


def apply_user_config_overrides(cfg):
    """Read the small set of user-facing options from input.in that override a main.py default.

    Only two exist: triangle_kd_tree (Step 4's DEFECT_TRI_K) and cpu_workers/
    workers (CPU_WORKERS, used across Steps 2/5/6/8/9). Called once by
    main.py's main(), before configure_pipeline_helpers exports these
    globals to every other module -- so the override must land here first.
    """
    global DEFECT_TRI_K, CPU_WORKERS

    DEFECT_TRI_K = max(
        1,
        int(get_value(cfg, "triangle_kd_tree", default=DEFECT_TRI_K))
    )

    CPU_WORKERS = max(
        1,
        int(get_value(cfg, "cpu_workers", "workers", default=CPU_WORKERS))
    )


def configure_pipeline_helpers(settings):
    """Expose main.py's internal settings to every function in this module.

    main.py is intentionally the single place where workflow constants
    live. This function is how they reach helpers.py: main.py calls it once
    at startup with a SimpleNamespace built from its own ALL_CAPS globals,
    and every constant referenced-but-undefined throughout this file (e.g.
    RESULTS_DIR, MESH_NPZ_DIR, DEFECT_TRI_K) resolves through this injection.
    """
    globals().update(vars(settings))



# ==================================================
# Mesh input-file settings
# ==================================================

def _strip_optional_quotes(value):
    """Remove one matching pair of surrounding quotes from a config value.

    Lets a input.in value be written either bare or quoted
    (custom_ff: input/forcefield vs custom_ff: "input/forcefield") without
    the quote characters leaking into the parsed value.
    """
    text = str(value).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        return text[1:-1]
    return text


def _selection_list(value):
    """Parse a config value into a list of tokens suitable for an MDAnalysis selection.

    Thin wrapper around as_list (lib/utilities.py) that also strips one
    layer of optional surrounding quotes first, via _strip_optional_quotes.
    """
    items = as_list(_strip_optional_quotes(value))
    return [x for x in items if x]


def build_leaflet_select(res_name_value, atom_name_value, ignored_pairs=None):
    """Build the LeafletFinder MDAnalysis selection string from input.in's res_name and atom_name.

    e.g. res_name="POPC,DOPE,SAPI", atom_name="GL2" ->
         "(resname POPC DOPE SAPI) and name GL2"

    Any selected (resname, atom_name) pair flagged "i" in atom_info.csv is
    excluded explicitly, e.g. "... and not ((resname DOPE and name GL2))",
    so LeafletFinder ignores it even on prepared frames written before the
    pair was flagged.

    Raises ValueError if either input parses to an empty list, or if every
    selected pair is ignored -- an empty LeafletFinder selection would match
    zero atoms and fail confusingly much later, inside mesh.py's
    leaflet_positions_from_pdb, rather than here with a clear cause.
    """
    res_names = _selection_list(res_name_value)
    atom_names = _selection_list(atom_name_value)

    if not res_names:
        raise ValueError("res_name must contain at least one residue name for LeafletFinder.")
    if not atom_names:
        raise ValueError("atom_name must contain at least one atom/bead name for LeafletFinder.")

    select = f"(resname {' '.join(res_names)}) and name {' '.join(atom_names)}"

    selected_pairs = {(res, name) for res in res_names for name in atom_names}
    excluded = sorted(selected_pairs & set(ignored_pairs or ()))
    if not excluded:
        return select
    if len(excluded) == len(selected_pairs):
        raise ValueError(
            f"Every res_name/atom_name pair selected for LeafletFinder is flagged "
            f"'{IGNORE_FLAG}' in atom_info.csv: {format_ignored_pairs(excluded)}"
        )

    clauses = " or ".join(f"(resname {res} and name {name})" for res, name in excluded)
    return f"{select} and not ({clauses})"



def parse_arguments(cfg, config_dir, prepared_input_dir):
    """Build the SimpleNamespace of settings Step 3 (mesh generation) needs.

    Mesh-generation settings, default and user-facing.

    input on the returned namespace is the prepared/cut PDB folder Step 2
    produced (prepared_input_dir), not the original multi-frame trajectory
    PDB the user gave as input.in's `input` key -- easy to confuse since both
    are called "input" in different contexts.
    """
    mesh_input = Path(prepared_input_dir)

    atom_name_value = _strip_optional_quotes(get_value(cfg, "atom_name", default="GL2"))
    res_name_value = _strip_optional_quotes(get_value(cfg, "res_name", default="POPC,DOPE,SAPI"))
    leaflet_select_value = build_leaflet_select(res_name_value, atom_name_value, load_ignored_pairs(ATOM_CSV))

    return SimpleNamespace(
        # The prepared/cut PDB folder produced by Step 2, not the original
        # multi-frame trajectory PDB.
        input=str(mesh_input),

        # User-facing mesh selection values.
        atom_name=atom_name_value,
        res_name=res_name_value,

        # LeafletFinder is fixed/internal. The selection is generated from
        # res_name + atom_name above.
        use_leaflet_finder=USE_LEAFLET_FINDER,
        leaflet_select=leaflet_select_value,
        leaflet_cutoff=LEAFLET_CUTOFF,
        leaflet_pbc=LEAFLET_PBC,

        # Automatic triangle-size control. User-facing options:
        #   triangle_size   -> target mean triangle area in Å^2
        #   triangle_max_cv -> triangle-area uniformity gate
        # Everything else is intentionally controlled by the internal constants
        # near the top of this file.
        triangle_size=float(get_value(cfg, "triangle_size", "triangle_area", default=1.0)),
        triangle_max_cv=float(get_value(cfg, "triangle_max_cv", default=0.25)),
        min_triangle_count=max(
            1,
            int(get_value(cfg, "min_triangle_count", default=MIN_TRIANGLE_COUNT_DEFAULT)),
        ),
        triangle_tolerance=TRIANGLE_TOLERANCE,
        triangle_method=TRIANGLE_METHOD,
        triangle_max_iters=TRIANGLE_MAX_ITERS,
        triangle_remesh_iters=TRIANGLE_REMESH_ITERS,
        triangle_max_subdivide_iters=TRIANGLE_MAX_SUBDIVIDE_ITERS,
        triangle_auto_subdivide_method=TRIANGLE_AUTO_SUBDIVIDE_METHOD,
        triangle_remesh_if_needed=TRIANGLE_REMESH_IF_NEEDED,

        # Automatic unsupported-edge trimming.
        auto_edge_trim=AUTO_EDGE_TRIM,
        manifold_qc=MESH_MANIFOLD_QC,

        # Mesh-frame resume is internal and always ON. The user-facing
        # resume_from key now controls pipeline steps, not frame indices.
        resume=MESH_RESUME,
        resume_from=None,
    )


# ==================================================
# Pipeline step-resume helpers
# ==================================================


def parse_resume_from_step(value):
    """Parse a user-facing resume_from value ('step 2', 'mesh generation', or a bare number) into a step number.

    Checks STEP_ALIASES (main.py) first for named forms, then falls back to
    parsing "step N" or a bare N

    Returns 1 (the pipeline start) for an empty or missing value.
    Raises ValueError for anything unrecognized, listing every valid
    "step N" form from PIPELINE_STEPS.
    """
    if value is None or str(value).strip() == "":
        return 1

    text = str(value).strip().lower().replace("-", " ").replace("_", " ")
    text = " ".join(text.split())

    if text in STEP_ALIASES:
        return STEP_ALIASES[text]

    max_step = max(PIPELINE_STEPS)

    if text.startswith("step "):
        maybe_num = text.split("step ", 1)[1].strip()
        if maybe_num.isdigit() and 1 <= int(maybe_num) <= max_step:
            return int(maybe_num)

    if text.isdigit() and 1 <= int(text) <= max_step:
        return int(text)

    valid = ", ".join(f"{k:g}" for k in sorted(PIPELINE_STEPS))
    raise ValueError(f"resume_from: '{value}' is not a step. Use one of {valid}.")

def should_run_step(step_number, resume_from_step):
    """True if step_number is at or after the resume point -- the gate every run_stepN_* call in main.py uses.

    Compared as numbers, not as int(): int() made 7.1, 7.2 and 7.3 all 7,
    so resume_from: 7.3 ran Steps 7.1 and 7.2 again first.
    """
    return float(step_number) >= float(resume_from_step)

def print_step_header(step_number, title):
    """Print the boxed 'Step N: Title' banner every run_stepN_* function starts with."""
    print("\n==============================")
    print(f"Step {step_number}: {title}")
    print("==============================")

def get_min_triangle_count(cfg):
    """Read input.in's min_triangle_count, shared as-is by Steps 5 and 6 (dedup/prune cluster-size floor)."""
    return max(
        1,
        int(get_value(cfg, "min_triangle_count", default=MIN_TRIANGLE_COUNT_DEFAULT)),
    )


# ==================================================
# Start-up check of every setting
# ==================================================
# Each step reads its own settings only when it starts, so a typo in a
# Step 7 setting used to stop a run after hours of Steps 1-6. check_settings
# reads every setting at start-up instead (in a normal run and with
# --check), with the same rules the steps use, and lists every problem at
# once. A new input.in option needs a rule here as well as in
# KNOWN_CONFIG_KEYS (main.py).

# Settings with aliases, as Steps 7.1-7.3 read them (the first name is the
# one input.in and the README use).
_MIN_SIZE_KEYS = ("min_defect_size", "min defect size", "fit_min_defect_size", "analysis_min_defect_size")
_MAX_SIZE_KEYS = ("max_defect_size", "max defect size", "fit_max_defect_size", "analysis_max_defect_size")
_MIN_PROBABILITY_KEYS = ("min_probability", "min probability", "fit_min_probability", "analysis_min_probability")
_PREFIX_KEYS = {
    7.1: ("output_name_prefix", "output name prefix", "fit_output_prefix", "analysis_output_prefix", "out_prefix"),
    7.2: ("output_name_prefix", "output name prefix", "classification_output_prefix", "out_prefix"),
    7.3: ("output_name_prefix", "output name prefix", "curvature_output_prefix", "out_prefix"),
}

# (setting and its aliases, default) for every on/off setting.
_ON_OFF_SETTINGS = (
    (("verbose",), "off"),
    (("fitting",), "on"),
    (("cluster_count", "clusters_per_frame"), "on"),
    (("coverage",), "on"),
    (("distribution",), "on"),
    (("defect_type_coverage",), "on"),
    (("layer_analysis",), "on"),
    (("layer_defect_mesh",), "on"),
    (("curvature_analysis",), "on"),
    (("curvature_full_mesh",), "on"),
    (("curvature_defect_mesh",), "on"),
)

# (setting and its aliases, kind, smallest allowed, what it is, example).
# kind: "int" (whole number, at least the smallest value) or "float" (a
# number above the smallest value).
_NUMBER_SETTINGS = (
    (("cpu_workers", "workers"), "int", 1, "the number of CPU cores to use", "4"),
    (("triangle_size", "triangle_area"), "float", 0, "the target triangle area in Å²", "1.0"),
    (("triangle_max_cv",), "float", 0, "the largest allowed spread of triangle areas", "0.25"),
    (("min_triangle_count",), "int", 1, "the smallest defect cluster, in triangles", "2"),
    (("triangle_kd_tree",), "int", 1, "the number of neighbouring triangles searched", "48"),
    (_MIN_SIZE_KEYS, "float", None, "the smallest defect size in the fit, in Å²", "15"),
    (_MAX_SIZE_KEYS, "float", None, "the largest defect size in the fit, in Å²", "250"),
    (("layer_thickness_tol",), "float", 0, "a distance in Å", "8.0"),
    (("layer_max_pair_dist",), "float", 0, "a distance in Å", "40.0"),
)


def _setting_in_use(cfg, keys):
    """(the key input.in uses for this setting, its value), or (None, None) when it is not set."""
    for key in keys:
        value = str(cfg.get(key, "")).strip()
        if value != "":
            return key, value
    return None, None


def _finite_number(text):
    """float(text) for a finite number, else None ("nan", "inf" and words are not numbers)."""
    try:
        number = float(text)
    except ValueError:
        return None
    return number if np.isfinite(number) else None


def check_settings(cfg, config_dir):
    """Check every setting in input.in, with the rules the steps use later.

    cfg:        dict from load_input_file.
    config_dir: folder of input.in (relative paths are read from there).
    Returns: (problems, usable_cfg)
      problems:   list of texts; each starts with the setting's name and
                  says what to write instead.
      usable_cfg: cfg without the bad values. The rest of the start-up
                  check (frames, memory, disk) runs on it, with defaults in
                  their place, so --check can report everything in one go.
    """
    problems = []
    bad = set()

    def flag(key, text):
        problems.append(text)
        if key is not None:
            bad.add(key)

    # ---- input ----
    key, value = _setting_in_use(cfg, ("input",))
    if key is None:
        flag(None, "input: missing. Give the trajectory as one multi-frame PDB file, "
                   "e.g. input: input/traj.pdb")
    else:
        path = cfg_path(value, config_dir).resolve()
        if path.is_dir():
            flag(key, f"input: {path} is a folder. Give one multi-frame PDB file, "
                      "e.g. input: input/traj.pdb")
        elif not path.is_file():
            flag(key, f"input: no file at {path}. Paths are read from the folder of input.in.")

    # ---- resume_from ----
    key, value = _setting_in_use(cfg, ("resume_from",))
    resume_from_step = 1
    if key is not None:
        try:
            resume_from_step = parse_resume_from_step(value)
        except ValueError as exc:
            flag(key, str(exc))

    # ---- model and custom_ff ----
    key, value = _setting_in_use(cfg, ("model",))
    models = sorted(p.name for p in (Path(__file__).resolve().parent / "lists" / "ff").iterdir() if p.is_dir())
    if key is not None and value.upper() not in models:
        flag(key, f"model: '{value}' is not available. Use one of {', '.join(models)}.")

    key, value = _setting_in_use(cfg, ("custom_ff",))
    if key is not None and value.lower() not in {"0", "false", "f", "no", "n", "off"}:
        folder = cfg_path(_strip_optional_quotes(value), config_dir).resolve()
        builtin = "or leave custom_ff empty to use the built-in MARTINI 3 force field."
        if value.lower() in {"1", "true", "t", "yes", "y", "on"} and not folder.is_dir():
            flag(key, f"custom_ff: write the folder that holds the force field's .itp files "
                      f"(e.g. custom_ff: FF), not '{value}'; {builtin}")
        elif not folder.is_dir():
            flag(key, f"custom_ff: no folder at {folder}. Make it and put the force field's .itp "
                      f"files in it, {builtin}")
        elif not any(p.is_file() and p.suffix.lower() == ".itp" for p in folder.iterdir()):
            flag(key, f"custom_ff: {folder} has no .itp files. Put the force field's .itp files "
                      f"in it, {builtin}")

    # ---- on/off ----
    on = {}
    for keys, default in _ON_OFF_SETTINGS:
        key, value = _setting_in_use(cfg, keys)
        on[keys[0]] = default == "on"
        if key is None:
            continue
        try:
            on[keys[0]] = as_bool(value)
        except ValueError:
            flag(key, f"{key}: write on or off. Got '{value}'.")

    # ---- numbers ----
    numbers = {}
    for keys, kind, smallest, what, example in _NUMBER_SETTINGS:
        key, value = _setting_in_use(cfg, keys)
        if key is None:
            continue
        if kind == "int":
            try:
                number = int(value)
            except ValueError:
                number = None
            if number is None or number < smallest:
                flag(key, f"{key}: write a whole number of {smallest} or more ({what}), "
                          f"e.g. {key}: {example}. Got '{value}'.")
                continue
        else:
            number = _finite_number(value)
            if number is None or (smallest is not None and number <= smallest):
                above = "" if smallest is None else f" above {smallest:g}"
                flag(key, f"{key}: write a number{above} ({what}), e.g. {key}: {example}. "
                          f"Got '{value}'.")
                continue
        numbers[keys[0]] = number

    key, value = _setting_in_use(cfg, ("layer_bilayer_frac",))
    if key is not None:
        number = _finite_number(value)
        if number is None or not 0 < number <= 1:
            flag(key, f"layer_bilayer_frac: write a fraction above 0 and at most 1, "
                      f"e.g. layer_bilayer_frac: 0.5. Got '{value}'.")

    key, value = _setting_in_use(cfg, _MIN_PROBABILITY_KEYS)
    if key is not None:
        number = _finite_number(value)
        if number is None or not 0 < number <= 1:
            flag(key, f"{key}: write a probability above 0 and at most 1, e.g. {key}: 1e-4. "
                      f"Got '{value}'.")

    key, value = _setting_in_use(cfg, ("layer_thickness",))
    if key is not None and value.lower() != "auto":
        number = _finite_number(value)
        if number is None or number <= 0:
            flag(key, f"layer_thickness: write auto, or a thickness in Å such as 29.5. Got '{value}'.")

    key, value = _setting_in_use(cfg, ("curvature_frames",))
    if key is not None:
        try:
            first, last = _parse_frame_range(cfg, key)
        except ValueError:
            first = last = None
        if first is None or first < 0:
            flag(key, f"curvature_frames: write the first and last frame as start-end, counted "
                      f"from 0, e.g. curvature_frames: 0-99. Got '{value}'.")

    # ---- settings that depend on each other ----
    low, high = numbers.get("min_defect_size"), numbers.get("max_defect_size")
    if low is not None and high is not None and low >= high:
        flag(None, f"min_defect_size ({low:g}) must be smaller than max_defect_size ({high:g}).")

    # ---- settings the steps of this run need ----
    will_run = {s for s in PIPELINE_STEPS if should_run_step(s, resume_from_step)}
    if not on["layer_analysis"]:
        will_run.discard(7.2)
    if not on["curvature_analysis"]:
        will_run.discard(7.3)
    analysis_steps = sorted(will_run & {7.1, 7.2, 7.3})
    no_prefix = [s for s in analysis_steps if _setting_in_use(cfg, _PREFIX_KEYS[s])[0] is None]
    if no_prefix:
        listed = ", ".join(f"{s:g}" for s in no_prefix)
        flag(None, f"output_name_prefix: missing. Step(s) {listed} start their file names with it, "
                   "e.g. output_name_prefix: DAG025")
    # Steps 7.2 and 7.3 always reuse the fit window of Step 7.1.
    fit_steps = [s for s in analysis_steps if s != 7.1 or on["fitting"]]
    if fit_steps:
        listed = ", ".join(f"{s:g}" for s in fit_steps)
        for keys, example in ((_MIN_SIZE_KEYS, "15"), (_MAX_SIZE_KEYS, "250")):
            if _setting_in_use(cfg, keys)[0] is None:
                flag(None, f"{keys[0]}: missing. The defect-size fit of Step(s) {listed} needs it, "
                           f"e.g. {keys[0]}: {example}")
    if 7.1 in fit_steps and _setting_in_use(cfg, _MIN_PROBABILITY_KEYS)[0] is None:
        flag(None, "min_probability: missing. The defect-size fit of Step 7.1 needs it, "
                   "e.g. min_probability: 1e-4 (or set fitting: off)")

    for keys in _PREFIX_KEYS.values():
        key, value = _setting_in_use(cfg, keys)
        if key is not None and key not in bad and ("/" in value or "\\" in value):
            flag(key, f"{key}: '{value}' contains a / or \\. It starts file names, so it cannot "
                      "name a folder.")

    usable = {k: v for k, v in cfg.items() if k not in bad}
    return problems, usable

def is_segfault_returncode(returncode):
    """True if a subprocess return code indicates it was killed by SIGSEGV.

    Covers all three forms a segfault can surface as, depending on platform
    and how the return code was captured: the raw negative signal number,
    the shell convention of 128+signal, and the specific value 139 (the
    concrete 128+SIGSEGV on Linux, spelled out since SIGSEGV's numeric
    value isn't otherwise guaranteed portable). Used only by
    run_step3_mesh_generation_with_failsafe to decide whether a Step 3
    subprocess crash should trigger a silent restart.
    """
    return returncode in {-signal.SIGSEGV, 128 + signal.SIGSEGV, 139}


# ==================================================
# Step implementations
# ==================================================

# ---------- Step 1: Atom CSV ----------

def run_step1_atom_csv(
    cfg,
    config_path,
    config_dir,
    script_dir,
    input_pdb,
    input_dir,
    output_csv,
    model,
):
    """Step 1: build results/atom_info.csv from the first frame of the trajectory.

    Resolves custom_ff (input.in) into a type_folder/radius_folder pair --
    either the user's own custom_ff directory (both type and radius files
    expected in the same folder) or the built-in lib/lists/ff/<model>/
    {type,radius} defaults. "off"/"0"/"false"/"f"/"no"/"n" (case-insensitive)
    all mean "use the built-ins"; anything else non-empty is treated as a
    folder path.

    An existing atom_info.csv is kept as it is, not rebuilt, when it has a
    usable row for every (resname, atom_name) in the first frame and was
    built with the same settings and force-field files (see
    atom_csv_settings in lib/prep.py). That is what lets a user fix the CSV
    by hand and then run from Step 1 again without losing the fix.

    Delegates the actual CSV-building to prep.py's write_atom_info_csv --
    this function is config resolution, validation, and reporting around
    that call.

    Returns: list of (resname, atom_name, reason) for rows Step 4 cannot
             use (atom_csv_problems). main.py stops the run when it is not
             empty.
    """
    print_step_header(1, "Atom CSV")

    pdb_file = find_default_representative_pdb(input_dir, FRAME_PATTERN)
    base = script_dir / "lib" / "lists" / "ff" / model

    custom_ff_value = get_value(cfg, "custom_ff", default="")
    custom_ff_text = str(custom_ff_value).strip()

    if custom_ff_text and custom_ff_text.lower() not in {"0", "false", "f", "no", "n", "off"}:
        custom_ff = True
        custom_ff_folder = cfg_path(custom_ff_text, config_dir)
        type_folder = custom_ff_folder
        radius_folder = custom_ff_folder
    else:
        custom_ff = False
        custom_ff_folder = None
        type_folder = base / "type"
        radius_folder = base / "radius"

    neutral_values = as_list(get_value(cfg, "neutral", default=""))
    neutral_resnames = parse_neutral_resnames(neutral_values, model)
    # main.py's IGNORE_RESNAMES, normalized the same way as the PDB residue names.
    ignore_resnames = {normalize_resname(r, model) for r in IGNORE_RESNAMES if str(r).strip()}

    if not pdb_file.exists():
        raise FileNotFoundError(f"Representative PDB not found: {pdb_file.resolve()}")
    for folder in (type_folder, radius_folder):
        if folder.is_dir():
            continue
        if custom_ff:
            raise FileNotFoundError(
                f"custom_ff: no folder at {folder.resolve()}. Make it and put the force field's "
                ".itp files in it, or leave custom_ff empty to use the built-in force field."
            )
        raise FileNotFoundError(
            f"The built-in force-field folder is missing: {folder.resolve()}. "
            "The LipiDeA folder is incomplete; copy it again."
        )

    print(f"Config file:      {config_path}")
    print(f"Input PDB:        {input_pdb.resolve()}")
    print(f"First frame used: {pdb_file.resolve()}")
    print(f"Output CSV:       {output_csv.resolve()}")

    # ---- keep a CSV that is already complete ----
    settings = atom_csv_settings(model, type_folder, radius_folder, neutral_resnames, ignore_resnames)
    first_frame_pairs = unique_pairs_from_pdb(pdb_file, model)
    if output_csv.is_file():
        saved = read_atom_csv_settings(output_csv)
        problems = atom_csv_problems(output_csv, first_frame_pairs)
        if saved == settings and not problems:
            counts = Counter(row["flag"].lower() for row in read_atom_csv_rows(output_csv).values())
            print(
                "\natom_info.csv already exists, has a usable row for every bead in the first frame, "
                "and was built with the same settings and force-field files. Kept as it is, not rebuilt."
            )
            print("Delete it (and atom_info_settings.json) to build it again from the force field.")
            print("\nFlag counts:")
            for flag, n in sorted(counts.items()):
                print(f"  {flag}: {n}")
            progress.notice(f"Step 1: {output_csv} is complete and was kept as it is (not rebuilt).")
            return []
        if saved is None:
            why = "no record of the settings it was built with"
        elif saved != settings:
            changed = sorted(k for k in settings if saved.get(k) != settings[k])
            why = "built with different settings (" + ", ".join(changed) + ")"
        else:
            why = f"{len({(r, n) for r, n, _ in problems})} row(s) cannot be used as they are"
        print(f"\nRebuilding the existing atom_info.csv: {why}.")

    counts, unknown_rows, n_pairs, ff_file_used, carried_ignored, carried_filled = write_atom_info_csv(
        pdb_file=pdb_file,
        output_csv=output_csv,
        model=model,
        type_folder=type_folder,
        radius_folder=radius_folder,
        neutral_resnames=neutral_resnames,
        ignore_resnames=ignore_resnames,
    )
    write_atom_csv_settings(output_csv, settings)

    print(f"Unique pairs:     {n_pairs}")
    print(f"Custom FF:        {custom_ff}")
    if custom_ff_folder is not None:
        print(f"Custom FF folder: {custom_ff_folder.resolve()}")
    print(f"Type folder:      {type_folder.resolve()}")
    print(f"Radius folder:    {radius_folder.resolve()}")
    if ff_file_used:
        print("Martini FF files with radii:")
        for one_ff_file in ff_file_used:
            print(f"  {one_ff_file.resolve()}")

    if neutral_resnames:
        print(f"Neutral lipids:   {', '.join(sorted(neutral_resnames))}")
    else:
        print("Neutral lipids:   none")

    print("\nFlag counts:")
    for flag, n in counts.items():
        print(f"  {flag}: {n}")
    print(f"Auto-ignore resnames (main.py IGNORE_RESNAMES): {', '.join(sorted(ignore_resnames)) or 'none'}")
    print(f"Ignored pairs ('{IGNORE_FLAG}'): {format_ignored_pairs(load_ignored_pairs(output_csv))}")
    if carried_ignored:
        print(
            f"Kept '{IGNORE_FLAG}' from the existing atom_info.csv (not in IGNORE_RESNAMES): "
            f"{format_ignored_pairs(carried_ignored)}"
        )
    if carried_filled:
        print(
            "Kept hand-filled atom_type/vdw_radius/flag from the existing atom_info.csv "
            f"(the force field has no entry): {format_ignored_pairs(carried_filled)}"
        )

    if unknown_rows:
        print(f"\nWARNING: {len(unknown_rows)} pairs had UNKNOWN atom_type.")
        print("First few UNKNOWN pairs:")
        for resname, atom_name in unknown_rows[:20]:
            print(f"  {resname:8s} {atom_name}")

    return atom_csv_problems(output_csv, first_frame_pairs)



# ---------- Step 2: Tiling and cutting ----------

def run_step2_tiling_and_cutting(input_dir, output_dir, tiled_dir, frame_box_xyz):
    """Step 2: tile each frame 3x3 and cut a centered window back out.

    Fixed geometry (tile count, cut scale) is not user-facing. Beads flagged
    "i" in atom_info.csv are dropped here, so the prepared frames never
    contain them.
    """
    ignored_pairs = load_ignored_pairs(ATOM_CSV)

    print_step_header(2, "Tiling and cutting")
    print(f"Fixed tiling:      {TILE_NX} x {TILE_NY}")
    print(f"Fixed cut scale:   {CUT_SCALE:.3f}x each frame's box_size.csv box in x/y")
    print("Center rule:       original/tiled/cut use the original atom-coordinate center")
    print("Box source:        per-frame results/box_size.csv (X, Y, Z; CRYST1, see its source column)")
    print(f"CPU workers:       {CPU_WORKERS}")
    print(f"Keep tiled files:  {KEEP_TILED}")
    if KEEP_TILED:
        print(f"Tiled folder:      {tiled_dir.resolve()}")
    print(f"Ignored pairs:     {format_ignored_pairs(ignored_pairs)}")

    n_ok, n_total = process_pdb_folder(
        input_dir=input_dir,
        output_dir=output_dir,
        cut_scale=CUT_SCALE,
        nx=TILE_NX,
        ny=TILE_NY,
        pattern=FRAME_PATTERN,
        keep_tiled=KEEP_TILED,
        tiled_dir=tiled_dir,
        workers=CPU_WORKERS,
        frame_box_xyz=frame_box_xyz,
        ignored_pairs=ignored_pairs,
    )

    print(f"\nDone: {n_ok}/{n_total} prepared PDB files written to {output_dir.resolve()}")



# ---------- Step 3: Mesh generation ----------

def run_step3_mesh_generation(cfg, config_dir, output_dir):
    """Step 3: leaflet mesh generation for every prepared frame.

    Runs inside the isolated mesh-worker subprocess (see main.py's
    is_mesh_worker_process check and run_step3_mesh_generation_with_failsafe
    below) -- never called directly from the normal pipeline flow, so a
    PyMeshLab/Open3D segfault here kills only this subprocess, not the
    whole run.

    The progress bar for Step 3 is drawn from here, not from main()'s parent
    process: only this side knows the frame count, and only this side sees a
    frame finish. Every path out of the frame loop ticks exactly once --
    resume-skip, mesh failure, and success alike -- so the bar reaches its
    total on any run that completes.

    Beads flagged "i" in atom_info.csv are dropped from every frame before
    meshing (and from the LeafletFinder selection), so they cannot support
    a mesh edge during the unsupported-edge trim.
    """
    print_step_header(3, "Mesh generation")

    args = parse_arguments(cfg, config_dir, output_dir)
    ignored_pairs = load_ignored_pairs(ATOM_CSV)

    # Fallback selection lists. LeafletFinder is the default, but these are kept
    # for the fallback path inside process_pdb_to_meshes.
    atom_name_filter = _selection_list(args.atom_name)
    res_name_filter = _selection_list(args.res_name)

    upper_mesh_dir = MESH_UPPER_DIR
    lower_mesh_dir = MESH_LOWER_DIR
    npz_dir = MESH_NPZ_DIR

    os.makedirs(upper_mesh_dir, exist_ok=True)
    os.makedirs(lower_mesh_dir, exist_ok=True)
    os.makedirs(npz_dir, exist_ok=True)

    if args.use_leaflet_finder and not args.leaflet_select:
        raise ValueError("LeafletFinder selection could not be generated from res_name and atom_name.")

    print(f"📁 Reading PDB frames from: {args.input}")
    print(f"📦 Saving upper meshes to: {upper_mesh_dir}")
    print(f"📦 Saving lower meshes to: {lower_mesh_dir}")
    print(f"💾 Saving per-frame NPZs to: {npz_dir}")
    print(f"LeafletFinder: {'ON' if args.use_leaflet_finder else 'OFF'}")
    if args.use_leaflet_finder:
        print(f"  select='{args.leaflet_select}', cutoff={args.leaflet_cutoff}, pbc={args.leaflet_pbc}")
    else:
        print(f"  atom_name={atom_name_filter}, res_name={res_name_filter}")
    print(f"Ignored pairs: {format_ignored_pairs(ignored_pairs)}")

    print("Triangle sizing:")
    print(f"  target mean area={args.triangle_size} Å^2")
    if args.triangle_max_cv > 0:
        print(f"  max CV={args.triangle_max_cv}")
    else:
        print("  max CV=disabled")
    print("  internal method=hybrid: loop subdivision + light isotropic correction if needed")
    print("Automatic edge trim:")
    print(f"  unsupported-between-mesh boundary rule={'ON' if args.auto_edge_trim else 'OFF'}")
    print(
        "  remove only actual mesh-boundary triangles when no atom/bead exists "
        "between the local upper/lower mesh surfaces"
    )
    print(
    f"Manifold QC (non-manifold vertex repair + disconnected-island drop): "
    f"{'ON' if args.manifold_qc else 'OFF'}"
    )

    t0 = time.perf_counter()
    completed_frames = get_completed_frames(npz_dir) if args.resume else set()

    # Bar total. The frame loop below iterates a generator, so len() is not
    # available; count the prepared PDBs on disk instead.
    progress.set_total(len(glob.glob(os.path.join(str(args.input), FRAME_PATTERN))))

    for frame_idx, frame_data, pdb_file, pdb_path in parse_pdb_files(args.input):
        if args.resume and frame_idx in completed_frames:
            print(f"⏭️  Frame {frame_idx} already processed — skipping")
            progress.tick()
            continue

        print(f"\n🟦 Processing frame {frame_idx} ({pdb_file})")
        diagnostics.checkpoint(frame_idx)

        frame_data["atoms"], n_ignored = drop_ignored_atoms(frame_data["atoms"], ignored_pairs)
        if n_ignored:
            print(f"[ignore] dropped {n_ignored} atom(s) flagged '{IGNORE_FLAG}' in atom_info.csv")

        mesh_upper, mesh_lower = process_pdb_to_meshes(
            frame_data=frame_data,
            output_dir_upper=upper_mesh_dir,
            output_dir_lower=lower_mesh_dir,
            frame_idx=frame_idx,

            # LeafletFinder
            pdb_path=(pdb_path if args.use_leaflet_finder else None),
            leaflet_select=(args.leaflet_select if args.use_leaflet_finder else None),
            leaflet_cutoff=args.leaflet_cutoff,
            leaflet_pbc=args.leaflet_pbc,

            # fallback selection
            atom_name_filter=atom_name_filter,
            res_name_filter=res_name_filter,

            # Automatic triangle-size control
            target_triangle_area=args.triangle_size,
            triangle_tolerance=args.triangle_tolerance,
            triangle_max_cv=args.triangle_max_cv,
            triangle_method=args.triangle_method,
            triangle_max_iters=args.triangle_max_iters,
            triangle_remesh_iters=args.triangle_remesh_iters,
            triangle_max_subdivide_iters=args.triangle_max_subdivide_iters,
            triangle_auto_subdivide_method=args.triangle_auto_subdivide_method,
            triangle_remesh_if_needed=args.triangle_remesh_if_needed,

            # automatic unsupported-edge trimming
            auto_edge_trim=args.auto_edge_trim,

            # final manifold/connectivity QC
            manifold_qc=args.manifold_qc,
        )

        if (
            mesh_upper is None
            or mesh_lower is None
            or (not mesh_upper.has_triangles())
            or (not mesh_lower.has_triangles())
        ):
            print(f"⚠️  Frame {frame_idx}: No mesh generated, skipping NPZ.")
            progress.tick()
            continue

        # ----------------
        # Extract arrays (triangle normals + centroids)
        # ----------------
        mesh_upper.compute_triangle_normals()
        verts_up = np.asarray(mesh_upper.vertices)
        tris_up = np.asarray(mesh_upper.triangles)
        normals_up = np.asarray(mesh_upper.triangle_normals)
        cent_up = np.mean(verts_up[tris_up], axis=1)

        mesh_lower.compute_triangle_normals()
        verts_lo = np.asarray(mesh_lower.vertices)
        tris_lo = np.asarray(mesh_lower.triangles)
        normals_lo = np.asarray(mesh_lower.triangle_normals)
        cent_lo = np.mean(verts_lo[tris_lo], axis=1)

        all_centroids = np.vstack([cent_up, cent_lo])
        all_normals = np.vstack([normals_up, normals_lo])
        n_up = np.int32(len(cent_up))

        frame_npz = {
            "verts_up": verts_up.astype(np.float32),
            "tris_up": tris_up.astype(np.int32),
            "normals_up": normals_up.astype(np.float32),
            "centroids_up": cent_up.astype(np.float32),

            "verts_lo": verts_lo.astype(np.float32),
            "tris_lo": tris_lo.astype(np.int32),
            "normals_lo": normals_lo.astype(np.float32),
            "centroids_lo": cent_lo.astype(np.float32),

            "all_centroids": all_centroids.astype(np.float32),
            "all_normals": all_normals.astype(np.float32),
            "n_up": n_up,

            "frame_idx": np.int32(frame_idx),
            "pdb_file": np.bytes_(pdb_file),
        }

        frame_npz_path = os.path.join(npz_dir, f"frame_{frame_idx:04d}_mesh_predefect.npz")
        np.savez(frame_npz_path, **frame_npz)
        print(f"💾 Saved per-frame NPZ → {frame_npz_path}")

        progress.tick()

    print(f"\n⏱️ Mesh processing time: {(time.perf_counter() - t0) / 60:.2f} minutes")
    print("🎉 Mesh generation finished successfully.")

    

def run_step3_mesh_generation_with_failsafe(config_path, script_path, worker_env, max_restarts):
    """Run Step 3 in a child process so a segfault can be restarted instead of killing the whole run.

    Python cannot catch a C/C++ segfault inside the same process -- PyMeshLab
    and Open3D are both compiled extensions capable of segfaulting on a
    pathological mesh. Running Step 3 in a subprocess lets this parent
    process detect that crash (via is_segfault_returncode) from the outside
    and restart it, up to max_restarts times, instead of the whole pipeline
    dying.

    worker_env is set to "1" in the child's environment; main.py's
    is_mesh_worker_process() checks for exactly that, and calls
    run_step3_mesh_generation directly instead of running the normal
    pipeline flow when it's set. Mesh-frame resume is always on internally,
    so a restarted Step 3 skips every frame NPZ already written before the
    crash -- no work is repeated except the one frame that was in flight.

    The child's stdout is handed the run log explicitly in quiet mode. It has
    to be: subprocess inherits the OS-level file descriptor, not the Python
    sys.stdout object lib/progress.py swapped, so redirection in this process
    would otherwise have no effect on the child. progress.log_stream()
    returns None in verbose mode, which is subprocess's own "inherit".
    Stderr is never redirected, so the child's progress bar reaches the
    terminal either way. On a segfault restart the bar restarts from the
    resume point rather than from zero.

    Raises diagnostics.WorkerDied if Step 3 segfaults more than max_restarts
    times, or if the worker is killed or exits with any other non-zero
    return code (that failure mode is never retried, since a silent restart
    could mask a real bug behind an apparent success). The return code is
    carried on the exception, and lib/diagnostics.py turns it into a plain
    explanation (-9 = killed, usually out of memory; -11 = segfault; ...).
    A Python error inside the worker is recorded by the worker itself, and
    surfaces here as diagnostics.AlreadyReported.
    """
    script_path = Path(script_path).resolve()
    attempts = 0

    # The worker sets the step itself once it is up, but it can die while
    # still importing; the status file should say Step 3 by then.
    diagnostics.set_step(3, PIPELINE_STEPS[3])

    while True:
        env = os.environ.copy()
        env[worker_env] = "1"
        env[diagnostics.PARENT_PID_ENV] = str(os.getpid())

        proc = subprocess.run(
            [sys.executable, str(script_path), str(config_path)],
            env=env,
            stdout=progress.log_stream(),
        )

        if proc.returncode == 0:
            return

        if is_segfault_returncode(proc.returncode) and attempts < int(max_restarts):
            attempts += 1
            # Restart: the completed-frame resume logic inside Step 3 will
            # skip already written mesh NPZs. Not shown on the terminal, but
            # noted in the log so a frame that keeps crashing can be found.
            frame = diagnostics.read_status(RESULTS_DIR).get("frame")
            print(
                f"⚠️  Mesh worker segfaulted at frame {frame}; "
                f"restart {attempts}/{int(max_restarts)}."
            )
            continue

        if diagnostics.worker_reported_failure():
            raise diagnostics.AlreadyReported()

        raise diagnostics.WorkerDied("the mesh worker", proc.returncode, restarts=attempts)

# ---------- Step 4: Defect finding ----------

def defect_radius_npz_path(output_npz_dir, frame_idx):
    """Build the Step-4 raw defect NPZ path for one frame (frame_####_radius_defects.npz)."""
    return os.path.join(
        str(output_npz_dir),
        f"frame_{int(frame_idx):04d}_radius_defects.npz",
    )

def _is_valid_completed_defect_npz(npz_path):
    """Check that a Step-4 NPZ has every key it should, before trusting it for resume.

    Guards against resume skipping a frame whose output file was only
    partially written before an interrupted run -- a truncated or
    still-being-written NPZ would otherwise look "present" and get
    silently treated as complete.

    Returns False for any read failure (missing file, corrupt data,
    wrong format) as well as for a structurally incomplete one -- both
    mean "don't trust this, recompute."
    """
    required_keys = {
        "verts_up", "tris_up",
        "verts_lo", "tris_lo",
        "n_up",
        "defect_up", "defect_lo",
        "is_defect",
    }

    try:
        with np.load(npz_path, allow_pickle=True) as data:
            return required_keys.issubset(set(data.files))
    except Exception:
        return False

def get_completed_defect_frames(npz_dir):
    """Return frame indices that already have a valid, complete Step-4 raw defect NPZ.

    """
    completed = set()
    if not os.path.isdir(npz_dir):
        return completed

    for fname in os.listdir(npz_dir):
        if not (fname.startswith("frame_") and fname.endswith("_radius_defects.npz")):
            continue

        try:
            frame_idx = int(fname.split("_")[1])
        except (IndexError, ValueError):
            continue

        npz_path = os.path.join(npz_dir, fname)
        if _is_valid_completed_defect_npz(npz_path):
            completed.add(frame_idx)
        else:
            print(f"⚠️  Existing Step-4 NPZ is incomplete/corrupt and will be recomputed: {npz_path}")

    return completed


def _prepare_step4_append_log(path, header, resume_enabled):
    """Create one of Step 4's optional debug log files, without clobbering it on a resumed run.
    """
    if resume_enabled and os.path.exists(path) and os.path.getsize(path) > 0:
        return

    with open(path, "w") as f:
        f.write(header)


def run_step4_defect_finding():
    """Step 4: radius-aware defect classification for every mesh NPZ frame.

    Delegates every real computation to defect_tools (lib/defects.py) --
    this function's job is orchestration: resume-frame bookkeeping, the
    optional debug logs, per-frame timing (via defect_tools.timed), and
    printing a running summary.

    Resume is only actually enabled when BOTH DEFECT_RESUME is true AND
    DEFECT_STORE_DEBUG_NPZ is true -- resume depends on reading back the
    raw defect NPZ that DEFECT_STORE_DEBUG_NPZ gates the writing of, so
    resume can't work without it regardless of DEFECT_RESUME's own setting.

    Raises FileNotFoundError if the required input directories
    (DEFECT_INPUT_DIR, DEFECT_NPZ_DIR) don't exist.
    """
    print_step_header(4, "Defect finding")
    print(f"Input PDB folder:     {DEFECT_INPUT_DIR}")
    print(f"Mesh NPZ folder:      {DEFECT_NPZ_DIR}")
    print(f"Atom table CSV:       {DEFECT_ATOM_CSV}")
    print(f"Output folder:        {DEFECT_OUTPUT_DIR}")
    print(f"Triangle KD-tree k:  {DEFECT_TRI_K}")

    # logging writes to stderr by default, which is where the progress bar
    # lives. In quiet mode send records to the run log and raise the level to
    # WARNING, so only things worth interrupting a bar for reach the terminal.
    if progress.is_verbose():
        logging.basicConfig(
            level=logging.DEBUG if DEFECT_VERBOSE else logging.INFO,
            format="%(levelname)s: %(message)s",
            force=True,
        )
    else:
        logging.basicConfig(
            level=logging.WARNING,
            format="%(levelname)s: %(message)s",
            stream=sys.stdout,
            force=True,
        )

    logging.info(f"Numba threads: {defect_tools.get_num_threads()}")

    if not os.path.isdir(DEFECT_INPUT_DIR):
        raise FileNotFoundError(
            f"Prepared PDB folder not found: {DEFECT_INPUT_DIR}\n"
            "Step 2 writes it. Rerun with resume_from: 2 or earlier."
        )
    if not os.path.isdir(DEFECT_NPZ_DIR):
        raise FileNotFoundError(
            f"Mesh NPZ folder not found: {DEFECT_NPZ_DIR}\n"
            "Step 3 writes it. Rerun with resume_from: 3 or earlier."
        )

    os.makedirs(DEFECT_OUTPUT_DIR, exist_ok=True)
    ply_up_dir = DEFECT_RAW_UPPER_DIR
    ply_lo_dir = DEFECT_RAW_LOWER_DIR
    debug_npz_dir = DEFECT_RAW_NPZ_DIR
    os.makedirs(ply_up_dir, exist_ok=True)
    os.makedirs(ply_lo_dir, exist_ok=True)
    os.makedirs(debug_npz_dir, exist_ok=True)

    resume_requested = bool(globals().get("DEFECT_RESUME", True))
    resume_enabled = resume_requested and bool(DEFECT_STORE_DEBUG_NPZ)
    completed_defect_frames = get_completed_defect_frames(debug_npz_dir) if resume_enabled else set()

    if resume_requested and not DEFECT_STORE_DEBUG_NPZ:
        print("Step-4 resume: OFF because DEFECT_STORE_DEBUG_NPZ is False")
    else:
        print(f"Step-4 resume:       {'ON' if resume_enabled else 'OFF'}")
    if resume_enabled:
        print(f"Completed frames found: {len(completed_defect_frames)}")

    tri_map_path = os.path.join(DEFECT_OUTPUT_DIR, "triangle_bead_map.txt")
    radius_log_path = os.path.join(DEFECT_OUTPUT_DIR, "radius_coverage_map.txt")
    if not DEFECT_SKIP_TRIANGLE_MAP:
        _prepare_step4_append_log(
            tri_map_path,
            f"{'frame num':<15}{'triangle num':<20}{'bead (atom numbers)'}\n",
            resume_enabled=resume_enabled,
        )
    if not DEFECT_SKIP_RADIUS_LOG:
        _prepare_step4_append_log(
            radius_log_path,
            "# frame/triangle radius-aware coverage log\n",
            resume_enabled=resume_enabled,
        )

    atom_table = defect_tools.load_atom_table_csv(DEFECT_ATOM_CSV)
    ignored_pairs = {key for key, info in atom_table.items() if info["flag"] == IGNORE_FLAG}
    print(f"Ignored pairs:        {format_ignored_pairs(ignored_pairs)}")
    # Same generator problem as Step 3: count the prepared PDBs for the total.
    progress.set_total(len(glob.glob(os.path.join(str(DEFECT_INPUT_DIR), FRAME_PATTERN))))
    total_times = defaultdict(float)
    n_frames_done = 0
    t0_total = time.perf_counter()

    for frame_idx, frame_data, pdb_file in defect_tools.parse_pdb_files(DEFECT_INPUT_DIR):
        if resume_enabled and frame_idx in completed_defect_frames:
            out_npz = defect_radius_npz_path(debug_npz_dir, frame_idx)
            print(f"⏭️  Frame {frame_idx} already has Step-4 defect NPZ — skipping ({out_npz})")
            progress.tick()
            continue

        frame_times = defaultdict(float)
        print(f"\n🟦 Processing frame {frame_idx} from file: {pdb_file}")
        diagnostics.checkpoint(frame_idx)

        with defect_tools.timed("load_frame_npz", frame_times):
            mesh_fname = (
                f"frame_{frame_idx:0{max(0, DEFECT_FRAME_PAD)}d}_mesh_predefect.npz"
                if DEFECT_FRAME_PAD > 0
                else f"frame_{frame_idx}_mesh_predefect.npz"
            )
            frame_npz_path = os.path.join(DEFECT_NPZ_DIR, mesh_fname)
            if not os.path.exists(frame_npz_path):
                logging.warning(f"No mesh NPZ for frame {frame_idx}: {frame_npz_path}; skipping")
                progress.tick()
                continue
            with np.load(frame_npz_path, allow_pickle=True) as frame_npz:
                verts_up = frame_npz["verts_up"]
                tris_up = frame_npz["tris_up"]
                verts_lo = frame_npz["verts_lo"]
                tris_lo = frame_npz["tris_lo"]
                all_centroids = frame_npz["all_centroids"]
                all_normals = frame_npz["all_normals"]
                n_up = int(frame_npz["n_up"])

        with defect_tools.timed("positions_from_pdb_csv", frame_times):
            # Ignored beads are removed before positions are built, so they
            # never enter the kNN assignment or the coverage/veto check.
            atoms, n_ignored = drop_ignored_atoms(frame_data["atoms"], ignored_pairs)
            if n_ignored:
                print(f"[ignore] dropped {n_ignored} atom(s) flagged '{IGNORE_FLAG}' in atom_info.csv")
            for a in atoms:
                key = (a.get("res_name"), a.get("atom_name"))
                info = atom_table.get(key)
                if info is None:
                    raise KeyError(f"Missing (res, atom) in CSV: {key}")
                a["flag"] = info["flag"]
                a["vdw_radius"] = float(info["vdw_radius"])

            positions = np.array([[a["x"], a["y"], a["z"]] for a in atoms], dtype=np.float64)

        with defect_tools.timed("build_triangle_kdtree", frame_times):
            kdt_tri = defect_tools.build_triangle_centroid_kdtree(all_centroids)

        with defect_tools.timed(f"assign_beads_kNN(k={DEFECT_TRI_K})", frame_times):
            tri_map_idx = defect_tools.assign_beads_to_triangles_kNN(
                positions=positions,
                kdt_tri=kdt_tri,
                k=max(1, int(DEFECT_TRI_K)),
                centroids=all_centroids,
                verts_up=verts_up,
                tris_up=tris_up,
                verts_lo=verts_lo,
                tris_lo=tris_lo,
                n_up=n_up,
            )

        if not DEFECT_SKIP_TRIANGLE_MAP:
            with defect_tools.timed("write_triangle_bead_map", frame_times):
                defect_tools.write_triangle_bead_map(
                    tri_map_path,
                    frame_idx,
                    tri_map_idx,
                    all_centroids,
                    all_normals,
                    positions,
                    atoms,
                )

        with defect_tools.timed("radius_aware_classification", frame_times):
            results = defect_tools.classify_all_triangles_radius_aware(
                tri_map_idx=tri_map_idx,
                atoms=atoms,
                positions=positions,
                verts_up=verts_up,
                tris_up=tris_up,
                verts_lo=verts_lo,
                tris_lo=tris_lo,
                n_up=n_up,
                signed_lower=float(DEFECT_SIGNED_LOWER),
                signed_upper=float(DEFECT_SIGNED_UPPER),
                type_signed_lower=float(DEFECT_TYPE_SIGNED_LOWER),
                type_signed_upper=float(DEFECT_TYPE_SIGNED_UPPER),
                head_threshold=float(DEFECT_HEAD_THRESHOLD),
                radius_scale=float(DEFECT_RADIUS_SCALE),
                grid_samples=max(2, int(DEFECT_GRID_SAMPLES)),
                min_total_coverage=float(DEFECT_MIN_TOTAL_COVERAGE),
            )

        if not DEFECT_SKIP_RADIUS_LOG:
            with defect_tools.timed("write_radius_debug_log", frame_times):
                defect_tools.write_radius_debug_log(radius_log_path, frame_idx, results, n_up)

        with defect_tools.timed("validate_triangle_indices", frame_times):
            defect_tools.validate_triangle_indices(verts_up, tris_up, results["defect_up"], "upper")
            defect_tools.validate_triangle_indices(verts_lo, tris_lo, results["defect_lo"], "lower")

        with defect_tools.timed("save_ply_upper", frame_times):
            upper_defect_groups = {int(t): "No Beads" for t in results["defect_up"]}
            defect_tools.save_defects_only_ply(
                verts_up,
                tris_up,
                results["defect_up"],
                frame_idx,
                ply_up_dir,
                "upper_radius",
                defect_type_code=results["defect_type_code"],
                defect_groups=upper_defect_groups,
            )

        with defect_tools.timed("save_ply_lower", frame_times):
            lower_defect_groups = {int(t + n_up): "No Beads" for t in results["defect_lo"]}
            defect_tools.save_defects_only_ply(
                verts_lo,
                tris_lo,
                results["defect_lo"],
                frame_idx,
                ply_lo_dir,
                "lower_radius",
                defect_type_code=results["defect_type_code"],
                defect_groups=lower_defect_groups,
                global_offset=n_up,
            )

        if DEFECT_STORE_DEBUG_NPZ:
            with defect_tools.timed("save_radius_npz", frame_times):
                out_npz = defect_tools.save_radius_npz(
                    out_dir=debug_npz_dir,
                    frame_idx=frame_idx,
                    verts_up=verts_up,
                    tris_up=tris_up,
                    verts_lo=verts_lo,
                    tris_lo=tris_lo,
                    n_up=n_up,
                    results=results,
                )
                logging.info(f"Saved radius NPZ: {out_npz}")

        n_frames_done += 1
        for k, v in frame_times.items():
            total_times[k] += v

        print(
            f"✅ Frame {frame_idx}: defects upper={len(results['defect_up'])}, "
            f"lower={len(results['defect_lo'])}"
        )
        print("— Timing summary (this frame) —")
        for k in sorted(frame_times, key=lambda x: frame_times[x], reverse=True):
            print(f"  {k:<36} {frame_times[k]:9.4f} s")

        # One tick per frame. This sits outside the timing loop above on
        # purpose -- inside it, it fires once per timed section.
        progress.tick()

    total_dt = time.perf_counter() - t0_total
    print("\n🎉 Radius-aware defect pipeline finished.")
    print(f"Frames processed: {n_frames_done}")
    print(f"Wall time total: {total_dt:.4f} s")
    if n_frames_done > 0:
        print("\n=== PER-FRAME AVERAGES ===")
        for k in sorted(total_times, key=lambda x: total_times[x], reverse=True):
            print(f"  {k:<36} {total_times[k] / n_frames_done:9.4f} s/frame")


# ---------- Step 5: Deduplication ----------

def run_step5_deduplication(frame_box_xyz, min_triangle_count):
    """Step 5: raw connected-component clustering of Step 4's defects, then periodic duplicate removal.

    frame_box_xyz's per-frame Lx/Ly range is printed here purely as a
    sanity check for the user -- a suspiciously narrow or wide range can
    be a fast visual clue that box_size.csv is stale or wrong before the
    run gets any further.

    Returns: the cluster NPZ output directory (str), which main.py then
             passes straight into run_step6_pruning as its input.
    """
    print_step_header(5, "Deduplication")
    print(f"Minimum triangle count per cluster: {min_triangle_count}")
    boxes = list(frame_box_xyz.values())
    lxs = [b[0] for b in boxes]
    lys = [b[1] for b in boxes]
    print(
        f"Periodic box source: per-frame results/box_size.csv -> "
        f"Lx min/mean/max = {min(lxs):.3f}/{sum(lxs)/len(lxs):.3f}/{max(lxs):.3f} Å, "
        f"Ly min/mean/max = {min(lys):.3f}/{sum(lys)/len(lys):.3f}/{max(lys):.3f} Å"
    )
    print(f"CPU workers: {CPU_WORKERS}")
    print(f"Open3D visualization: {DEDUP_VISUALIZE}")
    if DEDUP_VISUALIZE:
        print(
            f"  leaflet={DEDUP_VISUALIZE_LEAFLET}, "
            f"frame={DEDUP_VISUALIZE_FRAME}, "
            f"labels={DEDUP_VISUALIZE_LABELS}, "
            f"max_frames={DEDUP_VISUALIZE_MAX_FRAMES}"
        )

    cluster_npz_dir = cleanup_tools.run_periodic_deduplication(
        npz_dir=DEDUP_INPUT_NPZ_DIR,
        output_npz_dir=DEDUP_OUTPUT_NPZ_DIR,
        frame_box_xyz=frame_box_xyz,
        match_tol=DEDUP_MATCH_TOL,
        min_cluster_size=min_triangle_count,
        full_center_x=DEDUP_FULL_CENTER_X,
        full_center_y=DEDUP_FULL_CENTER_Y,
        visualize=DEDUP_VISUALIZE,
        visualize_frame=DEDUP_VISUALIZE_FRAME,
        visualize_leaflet=DEDUP_VISUALIZE_LEAFLET,
        visualize_labels=DEDUP_VISUALIZE_LABELS,
        visualize_max_frames=DEDUP_VISUALIZE_MAX_FRAMES,
        workers=CPU_WORKERS,
    )
    return cluster_npz_dir

# ---------- Step 6: Pruning ----------

def run_step6_pruning(cluster_npz_dir, min_triangle_count):
    """Step 6: bridge pruning on Step 5's deduplicated clusters.

    cluster_npz_dir is Step 5's return value, passed straight through as
    this step's input.
    """
    print_step_header(6, "Pruning")
    print(f"Minimum triangle count per cluster: {min_triangle_count}")
    print(f"Bridge pruning: {PRUNE_BRIDGE_PRUNE}")
    print(f"Bridge prune all: {PRUNE_BRIDGE_PRUNE_ALL}")
    print(f"CPU workers: {CPU_WORKERS}")
    print(f"Open3D visualization: {PRUNE_VISUALIZE}")
    if PRUNE_VISUALIZE:
        print(
            f"  leaflet={PRUNE_VISUALIZE_LEAFLET}, "
            f"frame={PRUNE_VISUALIZE_FRAME}, "
            f"labels={PRUNE_VISUALIZE_LABELS}, "
            f"max_frames={PRUNE_VISUALIZE_MAX_FRAMES}"
        )

    cleanup_tools.run_pruning(
        npz_dir=cluster_npz_dir,
        output_npz_dir=PRUNE_NPZ_DIR,
        output_upper_dir=PRUNE_UPPER_DIR,
        output_lower_dir=PRUNE_LOWER_DIR,
        min_cluster_size=min_triangle_count,
        bridge_prune=PRUNE_BRIDGE_PRUNE,
        bridge_prune_all=PRUNE_BRIDGE_PRUNE_ALL,
        csv_out=PRUNE_CSV_OUT,
        visualize=PRUNE_VISUALIZE,
        visualize_frame=PRUNE_VISUALIZE_FRAME,
        visualize_leaflet=PRUNE_VISUALIZE_LEAFLET,
        visualize_labels=PRUNE_VISUALIZE_LABELS,
        visualize_max_frames=PRUNE_VISUALIZE_MAX_FRAMES,
        workers=CPU_WORKERS,
    )

# ---------- Step 7: Analysis ----------
def _get_required_float(cfg, *keys):
    """Read a required float config value, raising a clear error if missing.

    Used by Step 7's fitting analysis for min_defect_size/max_defect_size/
    min_probability.

    user-chosen window.
    """
    value = get_value(cfg, *keys, default=None)
    if value is None or str(value).strip() == "":
        raise ValueError(f"{keys[0]}: missing. Set it in input.in.")
    return float(value)

def _get_required_text(cfg, *keys):
    """Read a required text config value, raising a clear error if missing.
    """
    value = get_value(cfg, *keys, default=None)
    if value is None or str(value).strip() == "":
        raise ValueError(f"{keys[0]}: missing. Set it in input.in.")
    return str(value).strip()

# ---------- Step 7: Analysis ----------

def run_step7_fitting(cfg, frame_box_xyz=None):
    """Step 7: five independently-toggleable analyses over results/pruned.csv (Step 6's output).

    Each analysis (fitting, cluster_count, coverage, distribution,
    defect_type_coverage) is gated by its own input.in on/off key and writes
    its own summary file -- turning one off does not affect the others.

    frame_box_xyz is required only if coverage is on (coverage needs each
    frame's real box area to compute percent-of-surface); every other
    analysis works without it. Passing None while coverage is on raises a
    clear ValueError here rather than failing deep inside coverage's own
    code.
    """
    print_step_header(7.1, "Analysis")

    # Per-analysis toggles. Add future analyses here with their own on/off key.
    fitting_on = as_bool(get_value(cfg, "fitting", default="on"), default=True)
    cluster_count_on = as_bool(get_value(cfg, "cluster_count", "clusters_per_frame", default="on"), default=True)
    coverage_on = as_bool(get_value(cfg, "coverage", default="on"), default=True)
    distribution_on = as_bool(get_value(cfg, "distribution", default="on"), default=True)
    defect_type_coverage_on = as_bool(get_value(cfg, "defect_type_coverage", default="on"), default=True)
    output_prefix = _get_required_text(cfg, *_PREFIX_KEYS[7.1])

    print(f"Input cluster CSV:  {ANALYSIS_INPUT_CSV}")
    print(f"Output folder:      {ANALYSIS_OUTPUT_DIR}")
    print(f"Output name prefix: {output_prefix}")
    print(f"  fitting:        {'on' if fitting_on else 'off'}")
    print(f"  cluster_count:  {'on' if cluster_count_on else 'off'}")
    print(f"  coverage:       {'on' if coverage_on else 'off'}")
    print(f"  distribution:   {'on' if distribution_on else 'off'}")
    print(f"  defect_type_coverage: {'on' if defect_type_coverage_on else 'off'}")

    ran_any = False
    # Five sub-analyses, each one tick, whether it runs or is toggled off.
    progress.set_total(5)

    # ---- Analysis: fitting ----
    if fitting_on:
        ran_any = True
        min_defect_size = _get_required_float(cfg, *_MIN_SIZE_KEYS)
        max_defect_size = _get_required_float(cfg, *_MAX_SIZE_KEYS)
        min_probability = _get_required_float(cfg, *_MIN_PROBABILITY_KEYS)
        if not (0.0 < min_probability <= 1.0):
            raise ValueError(
                "min_probability must be a probability between 0 and 1. "
                "Example: min_probability: 1e-4"
            )
        min_probability_power = np.log10(min_probability)

        print(f"\n[fitting] min defect size = {min_defect_size:.4f} Å^2")
        print(f"[fitting] max defect size = {max_defect_size:.4f} Å^2")
        print(f"[fitting] min probability = {min_probability:.6g}")

        summary = analysis_tools.run_simple_fit(
            cluster_csv=ANALYSIS_INPUT_CSV,
            output_dir=ANALYSIS_OUTPUT_DIR,
            output_prefix=output_prefix,
            min_defect_size=min_defect_size,
            max_defect_size=max_defect_size,
            min_probability_power=min_probability_power,
            bin_width=ANALYSIS_BIN_WIDTH,
            dpi=ANALYSIS_DPI,
        )
        print(f"[fitting] pi = {summary['pi_A2']:.4f} Å^2, R^2 = {summary['r2']:.4f}")
        print(f"[fitting] wrote {summary['summary_txt']}")
    else:
        print("\n[fitting] off -> skipped.")
    progress.tick()

    # ---- Analysis: defect clusters per frame ----
    if cluster_count_on:
        ran_any = True
        cc = analysis_tools.run_cluster_count(
            cluster_csv=ANALYSIS_INPUT_CSV,
            output_dir=ANALYSIS_OUTPUT_DIR,
            output_prefix=output_prefix,
        )
        print(f"\n[cluster_count] frames = {cc['n_frames']}, total clusters = {cc['n_clusters_total']}")
        print(f"[cluster_count] wrote {cc['cluster_count_txt']}")
    else:
        print("\n[cluster_count] off -> skipped.")

    progress.tick()

    # ---- Analysis: defect surface coverage per frame ----
    if coverage_on:
        if not frame_box_xyz:
            raise ValueError(
                "coverage analysis needs the per-frame box sizes (frame_box_xyz), "
                "but it was not provided to run_step7_fitting."
            )
        box_area_by_frame = {
            frame: float(lx) * float(ly)
            for frame, (lx, ly, _lz) in frame_box_xyz.items()
        }
        ran_any = True
        cov = analysis_tools.run_coverage(
            cluster_csv=ANALYSIS_INPUT_CSV,
            output_dir=ANALYSIS_OUTPUT_DIR,
            output_prefix=output_prefix,
            box_area_by_frame=box_area_by_frame,
            dpi=ANALYSIS_DPI,
        )
        areas = list(box_area_by_frame.values())
        print(
            f"\n[coverage] box area per leaflet (per-frame): min={min(areas):.4f}, "
            f"mean={sum(areas)/len(areas):.4f}, max={max(areas):.4f} Å^2, "
            f"frames = {cov['n_frames']}"
        )
        print(f"[coverage] wrote {cov['coverage_txt']}")
        print(f"[coverage] wrote {cov['png_plot']}")
        print(f"[coverage] wrote {cov['pdf_plot']}")
    else:
        print("\n[coverage] off -> skipped.")

    progress.tick()

    # ---- Analysis: defect type coverage (neutral lipid vs. tail) ----
    if defect_type_coverage_on:
        ran_any = True
        dt = analysis_tools.run_defect_type_coverage(
            pruned_npz_dir=PRUNE_NPZ_DIR,
            output_dir=ANALYSIS_OUTPUT_DIR,
            output_prefix=output_prefix,
            dpi=ANALYSIS_DPI,
        )
        print(f"\n[defect_type_coverage] frames = {dt['n_frames']}")
        print(f"[defect_type_coverage] neutral = {dt['neutral_pct']:.2f}%, tail = {dt['tail_pct']:.2f}%")
        print(f"[defect_type_coverage] wrote {dt['defect_type_txt']}")
        print(f"[defect_type_coverage] wrote {dt['png_plot']}")
        print(f"[defect_type_coverage] wrote {dt['pdf_plot']}")
    else:
        print("\n[defect_type_coverage] off -> skipped.")

    progress.tick()
    # ---- Analysis: defect size distribution ----
    if distribution_on:
        ran_any = True
        dist = analysis_tools.run_distribution(
            cluster_csv=ANALYSIS_INPUT_CSV,
            output_dir=ANALYSIS_OUTPUT_DIR,
            output_prefix=output_prefix,
            bin_width=ANALYSIS_BIN_WIDTH,
            dpi=ANALYSIS_DPI,
        )
        print(f"\n[distribution] clusters = {dist['n_clusters']}")
        print(f"[distribution] wrote {dist['distribution_txt']}")
        print(f"[distribution] wrote {dist['png_plot']}")
        print(f"[distribution] wrote {dist['pdf_plot']}")
    else:
        print("\n[distribution] off -> skipped.")

    progress.tick()

    if not ran_any:
        print("\nStep 7.1: every individual analysis is off -> nothing was written.")



def _resolve_subanalysis_fit_bound(cfg, keys, step):
    """Read a bound of the fit window (min/max_defect_size) for the fit inside Step 7.2 or 7.3.

    Both always reuse the fit window of Step 7.1, so they read the same
    setting with the same aliases (keys: _MIN_SIZE_KEYS or _MAX_SIZE_KEYS).
    step only names the step in the error (check_settings normally finds a
    missing value at start-up already).
    """
    raw = get_value(cfg, *keys, default=None)
    if raw is not None and str(raw).strip() != "":
        return float(raw)
    raise ValueError(
        f"{keys[0]}: missing. The defect-size fit of Step {step} needs it "
        f"(Steps 7.2 and 7.3 reuse the fit window of Step 7.1)."
    )


# ---------- Step 8: Layer classification ----------

def _resolve_subanalysis_min_probability(cfg):
    """Resolve the Step 7.2/9 sub-analysis probability floor from Step 7's min_probability.

    Shared by both layer_fitting and curvature_fitting -- always reuses
    Step 7's own min_probability, None (no floor) if that isn't set either.
    """
    raw = get_value(cfg, *_MIN_PROBABILITY_KEYS, default=None)
    if raw is not None and str(raw).strip() != "":
        return float(raw)
    return None

def _get_optional_float(cfg, *keys, default):
    """Read an optional float config value, falling back to default if absent or empty."""
    value = get_value(cfg, *keys, default=None)
    if value is None or str(value).strip() == "":
        return float(default)
    return float(value)


def _parse_thickness_setting(cfg):
    """Parse input.in's layer_thickness: "auto" (per-frame median, the default) or a fixed Å value.

    Returns None for "auto" -- classify.py's classify_cluster_layers treats
    None as the signal to compute a per-frame median itself, rather than
    this function resolving the number.
    """
    raw = get_value(cfg, "layer_thickness", default="auto")
    text = str(raw).strip().lower()
    if text in ("", "auto"):
        return None
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"layer_thickness must be 'auto' or a number in Å. Got {raw!r}.")

    

def run_step8_layers(cfg):
    """Step 7.2: per-cluster monolayer/bilayer tagging, plus its always-on packing-defect-constant sub-analysis.
    """
    print_step_header(7.2, "Layer classification")

    layer_on = as_bool(get_value(cfg, "layer_analysis", default="on"), default=True)
    if not layer_on:
        print("layer_analysis: off -> skipping Step 7.2.")
        return

    output_prefix = _get_required_text(cfg, *_PREFIX_KEYS[7.2])

    thickness = _parse_thickness_setting(cfg)
    thickness_tol = _get_optional_float(cfg, "layer_thickness_tol", default=CLASSIFY_LAYER_THICKNESS_TOL)
    max_pair_dist = _get_optional_float(cfg, "layer_max_pair_dist", default=CLASSIFY_LAYER_MAX_PAIR_DIST)
    bilayer_frac = _get_optional_float(cfg, "layer_bilayer_frac", default=CLASSIFY_LAYER_BILAYER_FRAC)
    if not (0.0 < bilayer_frac <= 1.0):
        raise ValueError(f"layer_bilayer_frac must be in (0, 1]. Got {bilayer_frac!r}.")

    layer_defect_mesh_on = as_bool(get_value(cfg, "layer_defect_mesh", default="on"), default=True)

    thick_desc = "auto (per-frame median)" if thickness is None else f"{thickness:.3f} Å"
    print(f"Mesh NPZ dir:   {CLASSIFY_MESH_NPZ_DIR}")
    print(f"Pruned NPZ dir: {CLASSIFY_PRUNED_NPZ_DIR}")
    print(f"Output folder:  {CLASSIFY_OUTPUT_DIR}")
    print(f"Output prefix:  {output_prefix}")
    print(f"thickness={thick_desc}, tol={thickness_tol:.3f} Å, "
          f"max_pair={max_pair_dist:.3f} Å, bilayer_frac={bilayer_frac:.3f}")
    print(f"Defect PLY writing: {'on' if layer_defect_mesh_on else 'off'}")

    result = classify_tools.run_step8_layers(
        mesh_npz_dir=CLASSIFY_MESH_NPZ_DIR,
        pruned_npz_dir=CLASSIFY_PRUNED_NPZ_DIR,
        output_dir=CLASSIFY_OUTPUT_DIR,
        output_prefix=output_prefix,
        thickness=thickness,
        thickness_tol=thickness_tol,
        max_pair_dist=max_pair_dist,
        bilayer_frac=bilayer_frac,
        write_ply=layer_defect_mesh_on,
        workers=CPU_WORKERS,
    )
    c = result["counts"]
    print(f"frames={result['frames_processed']}  "
        f"bilayer={c['bilayer']}  monolayer={c['monolayer']}")
    print(f"CSV: {result['layers_csv']}")
    print(f"TXT: {result['layers_txt']}")

    # ---- Sub-analysis: monolayer vs bilayer packing-defect constant fit ----
    # Always runs now (no layer_fitting toggle); always reuses Step 7's
    # min_defect_size/max_defect_size/min_probability.
    fit_min = _resolve_subanalysis_fit_bound(cfg, _MIN_SIZE_KEYS, 7.2)
    fit_max = _resolve_subanalysis_fit_bound(cfg, _MAX_SIZE_KEYS, 7.2)
    fit_min_prob = _resolve_subanalysis_min_probability(cfg)

    fit_result = analysis_tools.run_defect_constant_fit(
        layers_csv=result["layers_csv"],
        output_dir=Path(CLASSIFY_OUTPUT_DIR) / "layers",
        output_prefix=output_prefix,
        min_defect_size=fit_min,
        max_defect_size=fit_max,
        min_probability=fit_min_prob,
        bin_width=ANALYSIS_BIN_WIDTH,
        dpi=ANALYSIS_DPI,
    )
    print(f"[layer_fitting] fit window = [{fit_min:.3f}, {fit_max:.3f}] Å^2")
    for region, pi in fit_result["pi_by_region"].items():
        print(f"[layer_fitting] {region}: pi = {pi:.4f} Å^2")
    print(f"[layer_fitting] wrote {fit_result['summary_txt']}")
    print(f"[layer_fitting] wrote {fit_result['png_plot']}")
    print(f"[layer_fitting] wrote {fit_result['pdf_plot']}")


# ---------- Step 9: Curvature ----------

def _parse_frame_range(cfg, *keys, default=None):
    """Parse input.in's curvature_frames "start-end" (e.g. "1990-2000") into an inclusive (start, end) int tuple.

    Returns default (None = all frames) if unset. Raises ValueError for
    anything that isn't two integers separated by a single "-", or where
    start > end.
    """
    raw = get_value(cfg, *keys, default=None)
    if raw is None or str(raw).strip() == "":
        return default
    text = str(raw).strip()
    if "-" not in text:
        raise ValueError(f"{keys[0]} must look like 'start-end' (e.g. '1990-2000'). Got {raw!r}.")
    lo_s, _, hi_s = text.partition("-")
    try:
        lo, hi = int(lo_s.strip()), int(hi_s.strip())
    except ValueError:
        raise ValueError(f"{keys[0]} must be two integers separated by '-'. Got {raw!r}.")
    if lo > hi:
        raise ValueError(f"{keys[0]} start must be <= end. Got {raw!r}.")
    return (lo, hi)


def run_step9_curvature_cfg(cfg):
    """Step 7.3: curvature analysis, plus its always-on packing-defect-constant-by-H-segment sub-analysis.

    Segment count (CURVATURE_FIT_SEGMENTS) is a main.py constant, not a
    input.in key.
    """
    print_step_header(7.3, "Curvature analysis")

    curvature_on = as_bool(get_value(cfg, "curvature_analysis", default="on"), default=True)
    if not curvature_on:
        print("curvature_analysis: off -> skipping Step 7.3.")
        return

    full_mesh_on = as_bool(get_value(cfg, "curvature_full_mesh", default="on"), default=True)
    defect_mesh_on = as_bool(get_value(cfg, "curvature_defect_mesh", default="on"), default=True)
    frame_range = _parse_frame_range(cfg, "curvature_frames", default=None)

    print(f"Mesh NPZ dir:   {CURVATURE_MESH_NPZ_DIR}")
    print(f"Pruned NPZ dir: {PRUNE_NPZ_DIR}")
    print(f"Output folder:  {CURVATURE_OUTPUT_DIR}")
    print(f"Method:         {CURVATURE_METHOD}")
    print(f"CPU workers:    {CPU_WORKERS}")
    print(f"Full-mesh PLY:  {'on' if full_mesh_on else 'off'}")
    print(f"Defect PLY:     {'on' if defect_mesh_on else 'off'}")
    print(
        "PLY frame range: "
        + ("all frames" if frame_range is None else f"{frame_range[0]}-{frame_range[1]}")
    )
    print("Curvature NPZ + defects CSV are always written (toggles gate PLYs only).")

    result = curvature_tools.run_step9_curvature(
        mesh_npz_dir=CURVATURE_MESH_NPZ_DIR,
        pruned_npz_dir=PRUNE_NPZ_DIR,
        output_dir=CURVATURE_OUTPUT_DIR,
        method=CURVATURE_METHOD,
        workers=CPU_WORKERS,
        write_full_mesh_ply=full_mesh_on,
        write_defect_ply=defect_mesh_on,
        frame_range=frame_range,
    )

    print(f"Step 7.3: jobs_processed={result['frames_processed']} "
          f"jobs_skipped(resume)={result['frames_skipped']}")
    print(f"Step 7.3: new cluster rows this run={result['clusters_classified']}")
    print(f"Step 7.3: curvature NPZ -> {result['npz_dir']}")
    print(f"Step 7.3: CSV           -> {result['csv_path']}")
    if full_mesh_on:
        print(f"Step 7.3: full-mesh PLY -> {result['full_mesh_dir']}")
    if defect_mesh_on:
        print(f"Step 7.3: defect PLY    -> {result['defects_dir']}")

    # ---- Sub-analysis: packing-defect constant fit by H segment ----
    # Always runs now (no curvature_fitting toggle); always reuses Step 7's
    # min_defect_size/max_defect_size/min_probability. Segment count is fixed
    # internally (CURVATURE_FIT_SEGMENTS in main.py), no longer a input.in key.
    output_prefix = _get_required_text(cfg, *_PREFIX_KEYS[7.3])
    fit_min = _resolve_subanalysis_fit_bound(cfg, _MIN_SIZE_KEYS, 7.3)
    fit_max = _resolve_subanalysis_fit_bound(cfg, _MAX_SIZE_KEYS, 7.3)
    fit_min_prob = _resolve_subanalysis_min_probability(cfg)
    n_segments = max(1, int(CURVATURE_FIT_SEGMENTS))

    seg_result = analysis_tools.run_curvature_segment_fit(
        defects_csv=result["csv_path"],
        output_dir=result["defects_dir"],
        output_prefix=output_prefix,
        min_defect_size=fit_min,
        max_defect_size=fit_max,
        min_probability=fit_min_prob,
        n_segments=n_segments,
        bin_width=ANALYSIS_BIN_WIDTH,
        dpi=ANALYSIS_DPI,
    )
    print(f"[curvature_fitting] fit window = [{fit_min:.3f}, {fit_max:.3f}] Å^2, segments = {n_segments}")
    for seg_key, pi in seg_result["pi_by_segment"].items():
        print(f"[curvature_fitting] {seg_key}: pi = {pi:.4f} Å^2")
    print(f"[curvature_fitting] wrote {seg_result['summary_txt']}")
    print(f"[curvature_fitting] wrote {seg_result['png_plot']}")
    print(f"[curvature_fitting] wrote {seg_result['pdf_plot']}")


# ==================================================
# Post-run cleanup
# ==================================================

def _delete_folder_if_requested(label, path):
    """Delete one generated output folder, if it exists, printing what happened either way.

    Called only for folders whose KEEP_* flag is False -- run_post_pipeline_
    cleanup already filters that before calling here. 
    """
    folder = Path(path)

    if not folder.exists():
        print(f"  {label}: not found → nothing to delete ({folder})")
        return

    if not folder.is_dir():
        print(f"  {label}: path exists but is not a folder → skipped ({folder})")
        return

    try:
        shutil.rmtree(folder)
        print(f"  {label}: deleted ({folder})")
    except OSError as exc:
        print(f"  {label}: WARNING could not delete {folder}: {exc}")


def run_post_pipeline_cleanup():
    """Delete intermediate output folders whose KEEP_* flag (main.py) is False, after a successful run.

    Prints a one-line "nothing to delete" summary instead of a full report
    when every KEEP_* flag is True, so a default run (which keeps
    everything) doesn't print a cleanup section that did nothing.
    """
    cleanup_targets = [
        (
            "prepared PDB files",
            KEEP_PDB_FILES,
            OUTPUT_DIR,
        ),
        (
            "raw defect NPZ files",
            KEEP_DEFECT_RAW_NPZ,
            DEFECT_RAW_NPZ_DIR,
        ),
        (
            "cluster NPZ files",
            KEEP_DEFECT_CLUSTER_NPZ,
            DEDUP_OUTPUT_NPZ_DIR,
        ),
        (
            "pruned NPZ files",
            KEEP_DEFECT_PRUNED_NPZ,
            PRUNE_NPZ_DIR,
        ),
        (
            "mesh NPZ files",
            KEEP_MESH_NPZ,
            MESH_NPZ_DIR,
        ),
        (
            "curvature NPZ files",
            KEEP_CURVATURE_NPZ,
            CURVATURE_NPZ_DIR
        ),
    ]

    if all(keep for _, keep, _ in cleanup_targets):
        print("\nPost-run cleanup: all keep flags are True, so no folders were deleted.")
        return

    print("\n==============================")
    print("Post-run cleanup")
    print("==============================")

    for label, keep, path in cleanup_targets:
        if keep:
            print(f"  {label}: kept ({path})")
        else:
            _delete_folder_if_requested(label, path)
