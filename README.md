# LipiDeA v1.1

```text
 _     _       _______      ___  
| |   (_)     (_)  _  \    / _ \ 
| |    _ _ __  _| | | |___/ /_\ \
| |   | | '_ \| | | | / _ \  _  |
| |___| | |_) | | |/ /  __/ | | |
\_____/_| .__/|_|___/ \___\_| |_/
        | |                      
        |_|                      
```

LipiDeA (Lipid Defect Analyzer) is an open-source Python tool for identifying and quantifying lipid packing defects using trajectories from molecular dynamics simulations. It uses surface-adaptive triangulated meshes to analyze membrane packing in curved, heterogeneous, bilayer, and monolayer systems without assuming a fixed membrane normal. LipiDeA quantifies defect size, coverage, packing defect constants, local curvature, and defect composition, including contributions from phospholipid tails and neutral lipids. The current implementation is designed for coarse-grained molecular dynamics trajectories.

## Contents

- [1 Quick start](#1-quick-start)
- [2 Installation](#2-installation)
  - [2.1 Requirements](#21-requirements) · [2.2 Install with conda](#22-install-with-conda)
- [3 How LipiDeA works](#3-how-lipidea-works)
  - [3.1 Pipeline overview](#31-pipeline-overview) · [3.2 What each step does](#32-what-each-step-does)
- [4 Preparing the input PDB](#4-preparing-the-input-pdb)
  - [4.1 What the file must look like](#41-what-the-file-must-look-like) · [4.2 Box size per frame](#42-box-size-per-frame) · [4.3 Writing the PDB with GROMACS](#43-writing-the-pdb-with-gromacs) · [4.4 Writing the PDB with VMD](#44-writing-the-pdb-with-vmd-recommended) · [4.5 Checking the file](#45-checking-the-file)
- [5 Settings: `input.in`](#5-settings-inputin)
  - [5.1 How `input.in` is read](#51-how-inputin-is-read) · [5.2 Global](#52-global-settings) · [5.3 Step 1](#53-step-1-atom-csv) · [5.4 Step 3](#54-step-3-mesh-generation) · [5.5 Step 4](#55-step-4-defect-finding) · [5.6 Step 7.1](#56-step-71-fitting-and-analysis) · [5.7 Step 7.2](#57-step-72-layer-classification) · [5.8 Step 7.3](#58-step-73-curvature)
- [6 Running LipiDeA](#6-running-lipidea)
  - [6.1 Check, then run](#61-check-then-run) · [6.2 The start-up report](#62-the-start-up-report) · [6.3 Progress and performance summary](#63-progress-and-performance-summary) · [6.4 Memory use](#64-memory-use) · [6.5 Restart analysis](#65-restart-analysis) · [6.6 Exit codes](#66-exit-codes)
- [7 The bead table: `atom_info.csv`](#7-the-bead-table-atom_infocsv)
  - [7.1 Flags](#71-flags-head-tail-neutral-ignore) · [7.2 Custom force field](#72-custom-force-field)
- [8 Output](#8-output)
  - [8.1 Folder layout](#81-folder-layout) · [8.2 Reading results](#82-reading-results) · [8.3 Temporary files](#83-temporary-files)
- [9 Visualization](#9-visualization)
  - [9.1 Programs to use](#91-programs-to-use) · [9.2 How to look at one frame with its meshes](#92-how-to-look-at-one-frame-with-its-meshes)
- [10 Troubleshooting](#10-troubleshooting)
  - [10.1 When a run stops](#101-when-a-run-stops) · [10.2 What the report title means](#102-what-the-report-title-means) · [10.3 Common problems](#103-common-problems) · [10.4 Reporting a problem](#104-reporting-a-problem)
- [11 Useful links](#11-useful-links)
- [12 Authors](#12-authors)

---

## 1 Quick start

1. **Install** the Python packages and required libraries one time (see [Installation](#2-installation) for details and suggested version for each library):

   ```bash
   conda create -n lipidea -c conda-forge python=3.12 numpy scipy matplotlib mdanalysis open3d pymeshlab numba
   conda activate lipidea
   ```

2. **Prepare one trajectory as one multi-frame PDB**, wrapped, without water and
   ions, every frame ending with `END` or `ENDMDL` (see [Preparing the input PDB](#4-preparing-the-input-pdb)).
3. **Set up a folder for the system**, with a copy of LipiDeA's `input.in`:

   ```
   my_system/
   ├── input.in        input.in from LipiDeA
   └── input/
       └── traj.pdb    User's trajectory PDB file
   ```

4. **Check the format of input files**

   ```bash
   python /path/to/LipiDeA/main.py input.in --check
   ```

5. **Run:**

   ```bash
   python /path/to/LipiDeA/main.py input.in
   ```

6. **Read the results** in `input/results/`. The packing defect constant π is in
   `results/fitting/<prefix>_fit_summary.txt` (see [Reading results](#82-reading-results)).

---

## 2 Installation

### 2.1 Requirements

An active conda (or other Python) environment with the following:

| Package | Used for | Suggested library version |
|---|---|---|
| `numpy` | all steps | 1.26.4
| `scipy` | KD-trees (Steps 3, 7.2, 7.3) | 1.16.3
| `matplotlib` | plots (Steps 7.1, 7.2, 7.3) | 3.10.8
| `MDAnalysis` | box sizes and leaflet splitting (Steps 3–7) | 2.10.0
| `open3d` | mesh construction, KD-trees, PLY output (Steps 3-7) | 0.19.0
| `pymeshlab` | mesh refinement and curvature (Step 7.3)| 2025.7.post1
| `numba` | parallel defect classification (Step 4) | 0.63.1

### 2.2 Install with conda

```bash
conda create -n lipidea -c conda-forge python=3.12 numpy scipy matplotlib mdanalysis open3d pymeshlab numba
conda activate lipidea
```

---

## 3 How LipiDeA works

### 3.1 Pipeline overview

LipiDeA needs two files:

1. **The trajectory**: one multi-frame PDB file. Every frame ends with an `END` or `ENDMDL` line.
2. **`input.in`**: Users assign parameters for analysis.

It creates two folders:

1. **`results/`**: the analysis results and output files.
2. **`pdb_files/`**: the frames prepared in Step 2.

The analysis runs in following steps:

```
input PDB + input.in
      │
      ▼
Step 1    atom csv               → results/atom_info.csv
      ▼
Step 2    tiling and cutting     → pdb_files/
      ▼
Step 3    mesh generation        → results/meshes/
      ▼
Step 4    defect finding         → results/defect/raw/
      ▼
Step 5    deduplication          → results/defect/cluster/
      ▼
Step 6    pruning                → results/defect/pruned/, results/pruned.csv
      ▼
Step 7.1  fitting / analysis     → results/fitting/
      ▼
Step 7.2  layer classification   → results/classification/
      ▼
Step 7.3  curvature              → results/curvature/
      │
      ▼
results/performance_summary.txt
```

### 3.2 What each step does

- **Step 1: atom CSV.** Reads the first frame and lists every
  residue–bead pair in `results/atom_info.csv`, with its force-field bead
  type, its van der Waals radius and bead categories: (head, tail, neutral lipid or
  ignore). Step 4 uses the radii and the bead categories. See
  [The bead table](#7-the-bead-table-atom_infocsv).
- **Step 2: tiling and cutting.** Splits the trajectory into one PDB per
  frame, tiles each frame 3×3 in x and y with that frame's box, and cuts a
  centered window 1.5 times the box size back out
  `pdb_files/frame_<N>.pdb`. The margin gives the surface in Step 3 real
  neighbors across the periodic boundary instead of a hard edge.
- **Step 3: mesh generation.** MDAnalysis's LeafletFinder splits the
  membrane into an upper and a lower leaflet. Each leaflet becomes a triangulated surface
  (Open3D Poisson reconstruction), refined according the mean `triangle_size` and for even areas `triangle_max_cv`, 
  and trimmed at the edges.
- **Step 4: defect finding.** Every bead is matched to its
  `triangle_kd_tree` nearest triangles. For each triangle, the beads in a
  slab above and below it, along its normal, are projected onto it as discs
  of their van der Waals radius. If a head-group bead covers any part of the
  triangle, it is not a defect; the other triangles are packing defects.
  Each defect triangle is classified **neutral lipid** or **phospholipid tail**,
  by whichever of the two covers more of it.
- **Step 5: deduplication.** Joins neighboring defect triangles into
  clusters. Removes double-counted defects at the box edge.
- **Step 6: pruning.** Clusters again. Separates one defect into two if it has a thin bridge/neck. 
  Clusters smaller than `min_triangle_count` triangles are removed. The final clusters and
  their areas are reported at `results/pruned.csv`.
- **Step 7.1: fitting and analysis.** Report the packing
  defect constant π, clusters per frame, defect coverage, the size
  distribution and lipid types. See
  [Reading results](#82-reading-results).
- **Step 7.2: layer classification.** Report defect properties based on membrane types (**Bilayer** or **Monolayer**)
- **Step 7.3: curvature.** Report the mean curvature H of each leaflet
  surface (PyMeshLab), the area-weighted H of every defect cluster, and π for
  five ranges of H.

---

## 4 Preparing the input PDB

### 4.1 What the file must look like

Prepare your trajectory as **one multi-frame PDB file**.

- **End every frame with either `END` or `ENDMDL`.** LipiDeA splits the file into frames at the
  `END` or `ENDMDL` lines.

  ```
  CRYST1  ...                 <- box of frame 0
  ATOM    ...
  ...
  END                         <- end of frame 0
  CRYST1  ...                 <- box of frame 1
  ATOM    ...
  ...
  END                         <- end of frame 1
  ```

- **Wrap the trajectory.** All molecules should remain inside the primary
  periodic box. Unwrapped coordinates can interfere with leaflet
  reconstruction and defect detection in Steps 3–4. Wrap it (using GROMACS or
  VMD) and look at it to make sure it is wrapped before continuing.

- **Remove water and ions.** Remove them to save memory.

### 4.2 Box size per frame

Step 2 tiles each frame by its periodic box, read from that frame's `CRYST1`
line. A `CRYST1` belongs to the frame whose `END` or `ENDMDL` follows it. See [What the file must look like](#41-what-the-file-must-look-like).

As a best practice, analyze an equilibrated membrane, where the box size hardly
changes: usually the last 2,000 frames of a production run are a good
choice.

When frames have no `CRYST1`, their box is estimated. It will be less accurate and might create seams in between the tiled boxes.
Check the first few tiled frames in `pdb_files` and if there is a problem, provide the `CRYST1` information for each frame in `results/box_size.csv` or follow one of the following
methods.

### 4.3 Writing the PDB with GROMACS 

Start from the wrapped trajectory. Make an index group without water and ions,
then write that group as a PDB:

```bash
gmx select -s topol.tpr -select 'not resname W ION' -on index.ndx
echo 0 | gmx trjconv -f wrapped.xtc -s topol.tpr -n index.ndx -o traj.pdb
```

`echo 0` answers the prompt for the output group (group 0 is the only group in
`index.ndx`). GROMACS writes each frame as `CRYST1`, `MODEL`, the atoms,
`TER` and `ENDMDL`.

### 4.4 Writing the PDB with VMD (recommended)

Start from the wrapped trajectory. The following example tcl script (`write_pdb.tcl`) helps to prepare an input trajectory with box size listed at `CRYST1`.

```tcl
mol new system.gro waitfor all
mol addfile wrapped.xtc waitfor all
animate delete beg 0 end 0 [molinfo top]            ;# drop the frame read from system.gro
set sel [atomselect top "not resname W ION"]

set out [open traj.pdb w]
set n [molinfo top get numframes]
for {set i 0} {$i < $n} {incr i} {
    # One frame per write: CRYST1 (this frame's box), atoms, END
    animate write pdb frame.tmp.pdb beg $i end $i waitfor all sel $sel [molinfo top]
    set f [open frame.tmp.pdb r]
    puts -nonewline $out [read $f]
    close $f
}
close $out
file delete frame.tmp.pdb
quit
```

Run the tcl script:

```bash
vmd -dispdev text -e write_pdb.tcl
```

### 4.5 Checking the file

Run `python main.py input.in --check` to check the format of input files. `Input:` line gives
the number of frames and atoms per frame, and it stops with an `ERROR:` if the
frames are not what LipiDeA expects (see [Frame check](#62-the-start-up-report)).

---

## 5 Settings: `input.in`

### 5.1 How `input.in` is read

- One setting per line, as `name: value`. Everything after `#` is a comment.
- On/Off settings take `on` or `off` (`yes/no`, `true/false`, and `1/0` work too) 
- In `input.in`, set at least `input`, `res_name`, `atom_name`, `neutral` and
   `output_name_prefix`.

**Required** settings have no default. The others can be left out.

### 5.2 Global settings

| Setting | Default | What it does |
|---|---|---|
| `verbose` | `off` | `off`: a progress bar per step on the screen, the details in `results/run.log`. `on`: the details on the screen. **Windows users see below** |
| `cpu_workers` | `4` | Number of CPU processes for Steps 2, 5, 6, 7.2 and 7.3. Steps 3 and 4 do not use it. More CPUs need more memory (see [Memory use](#64-memory-use)). |
| `resume_from` | `1` | The step to restart. `1` indicates no restart. See [Resuming a run](#65-restart-analysis). |

#### 5.2.1 Windows

Set **`verbose: on`** in `input.in`. With `verbose: off`, LipiDeA draws
progress bars, which the Windows terminal does not support.

### 5.3 Step 1: atom CSV

| Setting | Default | What it does |
|---|---|---|
| `input` | **required** | Name of the input file, e.g. `input/traj.pdb`. |
| `neutral` | none | Residue names of the neutral lipids, separated by commas, e.g. `TAG,DAG,TOG,DOG`. Leave it empty when there are none. |
| `custom_ff` | built-in Martini 3 | Name of the folder with your own force-field `.itp` files, e.g. `FF`. Leave it empty with default built-in Martini 3. See [Custom force field](#72-custom-force-field). |

### 5.4 Step 3: mesh generation

| Setting | Default | What it does |
|---|---|---|
| `res_name` | `POPC,DOPE,SAPI` | The residues that make up the two leaflets, separated by commas. Set it for your system. |
| `atom_name` | `GL2` | The bead to build surface mesh. |
| `triangle_size` | `1.0` | The target mean triangle area, in Å². Larger means fewer triangles, less memory and time, and coarser defects. |
| `triangle_max_cv` | `0.25` | The largest allowed coefficient of variation of the triangle areas: how even the triangles must be. |
| `min_triangle_count` | `2` | The smallest defect cluster kept, in triangles. Used by steps 5 and 6. |

### 5.5 Step 4: defect finding

| Setting | Default | What it does |
|---|---|---|
| `triangle_kd_tree` | `48` | The number of nearest triangles each bead to find defects. |


### 5.6 Step 7.1: fitting and analysis

| Setting | Default | What it does |
|---|---|---|
| `output_name_prefix` | **required** for Steps 7.1–7.3 | Name reported from steps 7.1-7.3, e.g. `DAG025`. No `/` or `\`. |
| `fitting` | `on` | The packing defect constant π. |
| `min_defect_size` | **required** when `fitting: on`| The smallest defect area in the fit, in Å², e.g. `15`. |
| `max_defect_size` | **required** when `fitting: on`| The largest defect area in the fit, in Å², e.g. `250`. |
| `min_probability` | **required** when `fitting: on`| Bins less than `min_probability` are left out of the fit, e.g. `1e-4`. Number should be between 0 and 1. |
| `cluster_count` | `on` | Count the defect clusters per frame. |
| `coverage` | `on` | Report percentage of defect area of each frame's box area. |
| `distribution` | `on` | Report Mean cluster size per frame and the pooled size histogram. |
| `defect_type_coverage` | `on` | Report defect coverage from neutral-lipid vs. phospholipid-tail. |

"A fit runs" means `fitting: on`, `layer_analysis: on` or
`curvature_analysis: on`: Steps 7.2 and 7.3 fit π with the same
`min_defect_size` and `max_defect_size`.

### 5.7 Step 7.2: layer classification

| Setting | Default | What it does |
|---|---|---|
| `layer_analysis` | `on` | Run Step 7.2. `off` skips it. |
| `layer_thickness` | `auto` | The distance between the two leaflet surfaces. `auto`: Automatically compute the median of each frame. Assign a number for a fixed thickness in Å, e.g. `29.5`. |
| `layer_thickness_tol` | `8.0` | Tolerance (Å) on `layer_thickness` for a triangle to be considered bilayer. |
| `layer_max_pair_dist` | `40.0` |  Maximum distance (Å) searched for the opposite leaflet; beyond it a triangle is from a monolayer. |
| `layer_bilayer_frac` | `0.5` | A cluster that has larger than 0.5 triangles belong to bilayer will be classified a bilayer. Number should be between 0 to 1. |
| `layer_defect_mesh` | `on` | Report the colored PLY meshes of the bilayer and monolayer clusters. |

### 5.8 Step 7.3: curvature

| Setting | Default | What it does |
|---|---|---|
| `curvature_analysis` | `on` | Run Step 7.3. `off` skips it. |
| `curvature_full_mesh` | `on` | Report curvature colored heatmap PLYs of the whole leaflets. |
| `curvature_defect_mesh` | `on` | Report colored PLYs of the defect clusters colored by curvature. |
| `curvature_frames` | all frames | Assign frame number to report colored PLYs for, as `start-end` (both included), e.g. `0-9`. |

---

## 6 Running LipiDeA

### 6.1 Check, then run

1. **Check everything first.** This takes a few seconds and runs nothing:

   ```bash
   python main.py input.in --check
   ```

   It reads every setting in `input.in`, the input PDB and the machine, and
   reports issues found (see [The start-up report](#62-the-start-up-report)). Try to fix each before starting a run. 
   
2. **Run LipiDeA:**

   ```bash
   python main.py input.in
   ```
   
### 6.2 The start-up report

Every run first shows a short report on the screen, with `verbose: on` and
`verbose: off` alike, and keeps it at the top of `results/run.log`. For
example:

```
==============================
Environment
==============================
LipiDeA 1.1 | Python 3.12.12 | Linux-7.0.0-43-generic-x86_64-with-glibc2.43
Packages: numpy 1.26.4, scipy 1.16.3, matplotlib 3.10.8, MDAnalysis 2.10.0, open3d 0.19.0, pymeshlab 2025.7.post1, numba 0.63.1
CPUs: 16 usable | cpu_workers: 8
Memory: 62.7 GB total, 49.8 GB available, swap 512 MB | job/container limit 6.0 GB
Disk: 2860.0 GB free in /home/user/mam
Input: /home/user/mam/m.pdb (137 MB)
Config: /home/user/mam/input.in
INFO: Input: 11 frame(s), 165,705 atoms per frame (88,800 after water and ions are dropped), box 450 x 450 Å, about 909,821 triangles per frame.
WARNING: Memory: about 12.2 GB may be needed at the peak, in Step 2 (tiling and cutting), but this job's memory limit is 6.0 GB. The run may be killed for lack of memory. cpu_workers: 3 should fit (about 4.7 GB).
INFO: Disk: about 2.3 GB needed for the files this run writes (2.2 GB kept afterwards); 2860.0 GB free in /home/user/mam.
```

Each check is one line:

| Label | Meaning |
|---|---|
| `INFO:` | Report information. |
| `WARNING:` | Something does not meet the check in the settings or input. Warnings never stop the run. |
| `ERROR:` | Report issue that cause LipiDeA to stop. |


### 6.3 Progress and performance summary

When a step finishes, the progress will be summarized as the following:

```
Step 3: mesh generation  ████████████████████████████ 11/11 100%    412.3s
    6 min 54 s | CPU 1.9 cores avg | peak RAM 2.31 GB (est. 2.45 GB) | disk +312.4 MB
```

- **time**: wall-clock time of the step.
- **CPU**: CPU time divided by wall time, i.e. how many cores were running on
  average.
- **peak RAM**: the most memory required, monitored every 0.5 s. If a
  measured peak well above the estimate, please plan a larger run accordingly.
- **disk**: the space used for a given step.

The performance details can also be found in `run.log` and `results/performance_summary.txt`.

### 6.4 Memory use

Memory use depends on the step:

- **Steps 1–2** scale with the number of atoms.
  Step 2 holds `cpu_workers` frames at once, each tiled 3×3 and read back in,
  so it is usually the peak for large systems: about 1.4 GB per worker for a
  166,000-atom Martini frame.
- **Steps 3 onwards** scale with the number of triangles, so a larger
  `triangle_size` (assigned from Step 3) reduces the cost.

In Steps 2, 5, 6, 7.2 and 7.3, depends on the number of CPUs assigned by `cpu_workers`, so reduces memory use in proportion.

LipiDeA performs the initial memory estimation and reports the estimated memory used in `INFO:` and `run.log`. The exact memory used is reported in both `run.log`
and `performance_summary.txt` (see [Progress and performance summary](#63-progress-and-performance-summary)). A `WARNING:` is shown once per step if less than 10% of machine memory is available. 

`results/memory_usage.csv` reports detailed memory information as below:

```
time,elapsed_s,step,frame,lipidea_gb,system_available_gb,job_memory_gb,job_limit_gb
```

### 6.5 Restart analysis

LipiDeA can restart analysis at each step. However some steps require files from previous steps, which are listed below:

| Step | Required files |
|---|---|
| Step 3 | Step 2: `pdb_files/frame_*.pdb` |
| Step 4 | Step 1: `results/atom_info.csv`<br>Step 2: `pdb_files/frame_*.pdb`<br>Step 3: `results/meshes/npz/frame_*_mesh_predefect.npz` |
| Step 5 | Step 4: `results/defect/raw/npz/frame_*_radius_defects.npz` |
| Step 6 | Step 5: `results/defect/cluster/npz/*.npz` |
| Step 7.1 | Step 6: `results/pruned.csv` |
| Step 7.2 | Step 3: `results/meshes/npz/frame_*_mesh_predefect.npz`<br>Step 6: `results/defect/pruned/npz/*.npz` |
| Step 7.3 | Step 3: `results/meshes/npz/frame_*_mesh_predefect.npz`<br>Step 6: `results/defect/pruned/npz/*.npz` |

If required files are missing `python /path/to/LipiDeA/main.py input.in --check` will report `ERROR:`.

### 6.6 Exit codes

For scripts and job files:

| Code | Meaning |
|---|---|
| `0` | Success. |
| `1` | Failure, or `--check` found an `ERROR:`. |
| `130` | Ctrl-C. |
| `128 + signal` | The pipeline process itself was killed: `137` for `SIGKILL` (usually out of memory), `143` for `SIGTERM`. |

---

## 7 The bead table: `atom_info.csv`

### 7.1 Flags: head, tail, neutral, ignore

Step 1 writes one row for every `(resname, atom_name)` pair of the first frame:

```
resname,atom_name,atom_type,vdw_radius,flag
DOPE,NH3,Q4p,2.6377858135270267,h
DOPE,PO4,Q5,2.6377858135270267,h
DOPE,GL1,SN4a,2.3010471990342145,h
```

`atom_type` is the force-field bead type from the assigned force-field, `vdw_radius` its van der Waals
radius in Å, and the index of flag is listed below:

| Flag | Meaning |
|---|---|
| `h` | phospholipid head group (considered not defect)|
| `t` | phospholipid tail |
| `n` | neutral lipid (residues listed in `neutral`) |
| `i` | ignore: left out of the whole analysis |

Users can edit `atom_info.csv` file to customize the properties of each bead e.g. VdW radius and classification.

### 7.2 Custom force field

LipiDeA supports the Martini 2 and Martini 3 force fields. By default, Step 1
reads the built-in Martini 3 files in `lib/lists/ff/CG/`. To use a custom CG force field, assign the path of the .itp file at `custom_ff`.

---

## 8 Output

### 8.1 Folder layout

```
<folder containing your input PDB>/
├── traj.pdb                                          User input trajectory
├── pdb_files/                                        Step 2 : tiled + cut frames
├── lipidea_tmp_frames_*/                             Steps 1-2 only : split input frames
└── results/
    ├── atom_info.csv                                 Step 1
    ├── atom_info_settings.json                       Step 1 : settings the CSV was built with
    ├── box_size.csv                                  per-frame box and its source, cached
    ├── frame_check.json                              frame check result, cached
    ├── run.log                                       verbose: off only
    ├── performance_summary.txt                       time, CPU, memory, disk per step
    ├── run_status.json                               current step and frame; how the run ended
    ├── memory_usage.csv                              memory over time (Linux only)
    ├── debug_report.txt                              after a failure only
    ├── crash_traces.log                              after a crash only
    ├── meshes/
    │   ├── upper/, lower/                            Step 3 : leaflet surface PLYs
    │   └── npz/frame_####_mesh_predefect.npz         Step 3
    ├── defect/
    │   ├── raw/{upper,lower}/                        Step 4 : per-triangle defect PLYs
    │   ├── raw/npz/frame_####_radius_defects.npz     Step 4
    │   ├── cluster/npz/                              Step 5
    │   └── pruned/{upper,lower}/, pruned/npz/        Step 6
    ├── pruned.csv                                    Step 6 : final cluster table
    ├── fitting/                                      Step 7.1 : summaries + PNG/PDF plots
    ├── classification/                               Step 7.2 : layers CSV/TXT
    │   └── layers/                                   Step 7.2 : π per layer type
    │       └── <bilayer|monolayer>/<upper|lower>/    Step 7.2 : PLYs
    └── curvature/
        ├── npz/frame_####_curvature_<side>.npz       Step 7.3
        ├── full_mesh/<side>/                         Step 7.3 : heatmap PLYs
        └── defects/
            ├── defects_curvature.csv                 Step 7.3 : frame, cluster, area_angstrom2, H
            ├── <prefix>_curvature_segments.*         Step 7.3 : π per curvature range
            └── <side>/                               Step 7.3 : merged defect-cluster PLYs
```

### 8.2 Reading results

#### 8.2.1 Defect clusters: `pruned.csv`

One row per final defect cluster:

```
frame,cluster,area_angstrom2
0,upper:0,319.321472
0,upper:1,158.449203
```

Indicate the frame number, the membrane leaflet each cluster belongs to, and the area of each cluster (in Å²)

#### 8.2.2 Packing defect constant π (Step 7.1)

All cluster areas, for all frames and both leaflets, are used to build a histogram
P(A) with 1 Å² bins. The bins between `min_defect_size` and `max_defect_size`
whose probability is at least `min_probability` are fitted with
ln P(A) = intercept + slope · A, and **π = 1 / |slope|**. P(A) falls by a
factor of e for every π Å² of area, so a larger π indicates large
defects.

`fitting/<prefix>_fit_summary.txt` reports the result:

```
pi = 47.2186 Å^2
R^2 = 0.7210
slope = -0.0211781
fit points = 124
fitting range = 15.0000 to 241.0000 Å^2
```

with the plot in `fitting/<prefix>_pdf_fit.png` and `.pdf`. Before checking π,
examine at the plot and at `R^2` and `fit points`: few frames or few defects give
a noisy histogram and an unreliable π.

#### 8.2.3 Clusters, coverage, sizes and defect types (Step 7.1)

| File | What it has |
|---|---|
| `fitting/<prefix>_cluster_counts.txt` | defect clusters per frame, upper and lower leaflet |
| `fitting/<prefix>_coverage.txt` (+ `_coverage_vs_frame` plot) | defect area as a percentage of each frame's box area (x × y), per leaflet, and the mean over frames |
| `fitting/<prefix>_distribution.txt` (+ `_size_distribution` plot) | mean cluster size per frame, and the histogram of all sizes |
| `fitting/<prefix>_defect_type.txt` (+ `_defect_type_coverage` plot) | the share of the defect area under neutral lipids and under phospholipid tails, pooled and per frame |

#### 8.2.4 Monolayer and bilayer defects (Step 7.2)

| File | What it has |
|---|---|
| `classification/<prefix>_layers.csv` | one row per cluster, with the columns `frame`, `cluster`, `region_type`, `area_angstrom2` and `paired_fraction`. `region_type` is `bilayer` or `monolayer`; `paired_fraction` is the fraction of its triangles with the opposite leaflet at the bilayer thickness. |
| `classification/<prefix>_layers.txt` | the thickness used and the number of clusters of each type |
| `classification/layers/<prefix>_defect_constant.txt` (+ plot) | π, `R^2` and fit points for bilayer and monolayer clusters separately; a type with too few defects is skipped |

#### 8.2.5 Curvature (Step 7.3)

| File | What it has |
|---|---|
| `curvature/defects/defects_curvature.csv` | one row per cluster, with the columns `frame`, `cluster`, `area_angstrom2` and `H`. `H` is the cluster's area-weighted mean curvature in Å⁻¹, as computed, not normalized. |
| `curvature/defects/<prefix>_curvature_segments.txt` (+ plot) | the range of H split into 5 equal parts, and π fitted for the clusters of each part |

A curvature range with few clusters gives a poor fit. A line marked
`[WARNING: positive slope]`, or with a very low `R^2` or few
`n_fit_points`, cannot report a reasonable π.

### 8.3 Temporary files

The `lipidea_tmp_frames_*` folder holds the input trajectory split into one
file per frame. Only Steps 1 and 2 read it, so it is deleted after Step 2
finishes. A run that is killed during Steps 1–2 leaves it behind; the next run
in the same folder deletes it, together with any `pdb_files/tiled_*.pdb`, the
temporary 3×3-tiled frame Step 2 writes while it works on each frame.

---

## 9 Visualization

### 9.1 Programs to use

**VMD**, **ChimeraX**, **MeshLab**, and the **Open3D GUI** are recommended to use for checking `.ply` files:

| Folder | What it shows |
|---|---|
| `results/meshes/{upper,lower}/` | full leaflet surfaces (Step 3) |
| `results/defect/raw/{upper,lower}/` | colored per-triangle defect classification (Step 4) |
| `results/defect/pruned/{upper,lower}/` | colored final cleaned clusters (Step 6) |
| `results/classification/layers/…` | colored clusters split by monolayer/bilayer (Step 7.2) |
| `results/curvature/full_mesh/<side>/` | colored curvature heatmaps (Step 7.3) |
| `results/curvature/defects/<side>/` | defect clusters colored by curvature (Step 7.3) |

- **VMD or ChimeraX** to overlay a mesh on the lipid coordinates and check that
  the mesh and defect regions line up with them (see
  [How to Look at one frame with its meshes](#92-how-to-look-at-one-frame-with-its-meshes)).
- **MeshLab or the Open3D GUI** for a quick look,
  and for anything where the coloring carries the information. **VMD does not
  display the vertex colors**: it shows the whole mesh in a single flat color
  (blue by default), so the defect-type, per-cluster, monolayer/bilayer and
  curvature coloring is invisible there.

### 9.2 How to look at one frame with its meshes

To examine the mesh, load the coordinates and its
`.ply` files for a given frame.

1. **Pick a frame index** `<N>`. Frame numbering starts at 0.
2. **Load the coordinates** from `pdb_files/frame_<N>.pdb`.
3. **Load the meshes for the same frame** as additional molecules in the same
   session:
   - `results/meshes/upper/upper_mesh_frame_<N>.ply` and
     `results/meshes/lower/lower_mesh_frame_<N>.ply`: the two leaflet surfaces.
   - `results/defect/pruned/upper/frame_<NNNN>_pruned_clusters_upper.ply` (and
     the `lower` one): the final defect clusters on those surfaces.
     `<NNNN>` is the frame number with four digits, e.g. `0003`.

In VMD you can either drag and drop the `.ply` files onto the window, or load
everything from the command line:

```bash
vmd pdb_files/frame_<N>.pdb -f results/meshes/upper/upper_mesh_frame_<N>.ply -f results/meshes/lower/lower_mesh_frame_<N>.ply
```

---

## 10 Troubleshooting

### 10.1 When a run stops

When a run fails, LipiDeA prints one report that shows where it stopped, potential errors, and how to fix it. For example, a run that ran out of memory would show:

```
==============================================================
 LipiDeA stopped: out of memory
==============================================================
  Where    : Step 7.3 (curvature)
  What     : LipiDeA was killed by the operating system (signal 9, SIGKILL; return code -9).
  Evidence : The out-of-memory killer fired inside this job's memory limit during the run.
             This run is limited to 900 MB of memory (job or container limit) and reached 900 MB.
  Try      : - Lower cpu_workers (now 4). Each worker holds one frame in memory in this step, ...
             - Use a larger triangle_size and rerun from Step 3: ...
             - Ask for more memory for the job (its limit was 900 MB).
  Resume   : Set resume_from: 7.3 in input.in and rerun. Earlier steps are kept, and frames
             already finished in Step 7.3 are skipped.
  Details  : .../results/run.log
             .../results/debug_report.txt
  Last log : (the last lines the run wrote before it stopped)
==============================================================
```

The **Resume** line gives the `resume_from` value that continues the run (see
[Restart a run](#65-restart-analysis)).

### 10.2 What the report title means

| Report title | What happened | What to do |
|---|---|---|
| **out of memory** / **almost certainly out of memory** | The system killed LipiDeA (`-9`, `SIGKILL`). "out of memory" means an out-of-memory killer fired during the run. "almost certainly" means free memory, or the job's limit, was nearly used up. | See [Memory use](#64-memory-use): lower `cpu_workers`, use a larger `triangle_size`, or ask for more memory. |
| **killed, most likely out of memory** | Killed, but memory could not be measured (e.g. on macOS). | As above. On a cluster, check the job record. |
| **killed, but memory does not look like the cause** | Killed while plenty of memory was free. | Someone or something ended it: `kill -9`, a shutdown, or a scheduler's time limit. Memory is checked every 2 s, so a very fast jump would not show. |
| **crash in a compiled library (segmentation fault)** | PyMeshLab, Open3D or another compiled library crashed (`-11`). Step 3 restarts the mesh worker by itself up to 50 times; this report means it kept crashing, or the crash was in another step. | Check the frame named in **Where**: open `pdb_files/frame_<N>.pdb` and make sure the membrane is whole. Try a slightly different `triangle_size`. `results/crash_traces.log` shows the Python line that was running. |
| **asked to stop (SIGTERM)** | Another program ended the run: the `kill` command, a shutdown, or a job scheduler at the job's time limit. The run stops at once. Nothing is wrong with the input or the settings. | Ask the scheduler for more time if it was the time limit, then resume from the step named. |
| **terminal closed** | The terminal or SSH session closed during the run. | Run long jobs inside `tmux` or `screen`, or with `nohup`. |
| **interrupted** | Ctrl-C. | Resume from the step named. |
| **the disk is full** | Writing a file failed for lack of space. | Free up space, or move the input PDB to a larger disk (output is written next to it). |
| **too many open files** | The system's open-file limit was reached. | `ulimit -n 4096` in the same shell before running, or lower `cpu_workers`. |
| **no permission to write** | LipiDeA could not write next to the input PDB. | Move the PDB and `input.in` to a folder you can write to. |
| **a Python package is missing or broken** | An import failed. | Activate the LipiDeA environment, or install the [requirements](#21-requirements). |
| **atom_info.csv needs fixing** | Step 1 found beads the force field does not know (`UNKNOWN`). Not a crash. | Fill in or ignore the listed rows, then resume from Step 2.|
| **problem with the input or settings** | A setting, an input file, or a frame LipiDeA cannot use. The message comes from LipiDeA itself and names the problem; at start-up it lists every problem found (see [Settings check](#62-the-start-up-report)). | Fix what the message names. `--check` tests everything without running. |
| **bus error** / **illegal CPU instruction** | A rare crash: a full disk or `/dev/shm`, a network drive that dropped out, or packages built for another processor. | For the CPU case, create a fresh environment on this machine. |
| **unexpected error** | Anything else. This may be a bug. | See [Reporting a problem](#104-reporting-a-problem). |

Note that, when a job scheduler or a memory limit ends a job, it often kills every
process in it at once, no report will be printed.


### 10.3 Common problems

- **`--check` reports a frame has a different number of atoms, or frames are
  glued together.** The PDB was not written frame by frame, or an export was
  cut short. Write it again (see [Preparing the input PDB](#4-preparing-the-input-pdb)).
- **The box is estimated (`WARNING:` or `INFO:` about `CRYST1`).** Write the
  PDB with the VMD loop or with GROMACS, so that every frame has its own
  `CRYST1` (see [Box size per frame](#42-box-size-per-frame)).
- **The run stops after Step 1 with `UNKNOWN` rows.** See
  [The bead table: `atom_info.csv`](#7-the-bead-table-atom_infocsv).
- **`res_name` or `atom_name` selects nothing.** Check the residue and bead
  names in the PDB itself (e.g. `grep -m5 POPC input/traj.pdb`) and write
  them exactly as they appear there.
- **Steps 7.2 or 7.3 stop at start-up when resuming.** They read the Step 3
  mesh NPZs and the Step 6 pruned NPZs; keep `results/meshes/npz/` and
  `results/defect/pruned/npz/` (see [Restart a run](#65-restart-analysis)).
- **`resume_from: 6` after a finished run stops at start-up.** Resume from
  Step 5 (see [Restart a run](#65-restart-analysis)).
- **The run is slow.** See **Run time** under
  [Progress and performance summary](#63-progress-and-performance-summary).

### 10.4 Reporting a problem

`results/debug_report.txt` reports the machine, package versions, settings, memory per
step, and the full traceback. **Users are welcome to report issues through the LipiDeA GitHub page**

---

## 11 Useful links

- **GitHub repository:** <https://github.com/arvin-nazari/Lipid-Defect-Analyzer-LipiDeA>
- **Software and examples:** [https://doi.org/10.5281/zenodo.25396311](https://doi.org/10.5281/zenodo.25396311)
- **Full trajectories from the manuscript:** [https://doi.org/10.5281/zenodo.23020457](https://doi.org/10.5281/zenodo.23020457)
- **Four additional systems with results:** [https://doi.org/10.5281/zenodo.25393683](https://doi.org/10.5281/zenodo.25393683)

---

## 12 Authors

Arvin Nazari (arvin.nazari@wayne.edu) and Yu-ming M. Huang (ymhuang@wayne.edu)
