# vertical-paul-trap-inverse-design

Code and data for the manuscript **"End-to-end inverse design of 3D printed micro ion traps for quantum computing"** by
N. Morrison, K. Taniguchi, A. Parakh, X. He, N. Q. Burdick, X. Xia, H. Häffner and E. Y. Ma (2026).

This repository holds:

- the two printed designs, **E2E23B2** (designed for a 12 K trap) and **E2E23R** (designed for room temperature), with every iteration
  of the runs that made them, their evaluation on a finer mesh, and their print files;
- the **conventional design** they are compared with, and its evaluation with the conventional protocol;
- the code that ran: the optimisation drivers, the differentiable gate model, the boundary-element (BEM) solver server, the fine-mesh
  evaluation, the print-file builders, and the scripts that made the figures and Supplementary tables;
- tests that rerun parts of the pipeline from this checkout and compare with the stored results.

The code is the code that produced the results, copied with its folder layout from the authors' workstation. It was not refactored
for this release; the few changes are listed under [Changes against the files as run](#changes-against-the-files-as-run).

## Results

| design | designed for | iteration | ion height z | a2 / C2ref | T | r | r of the conventional design and protocol | reduction |
|---|---|---|---|---|---|---|---|---|
| E2E23B2 | 12 K (`k12`) | 199 | 203.3 µm | 1.632 | 20.25 µs | 3.869e-5 | 3.189e-4 | ×8.2 |
| E2E23R | room temperature (`rt`) | 199 | 226.8 µm | 1.820 | 16.0 µs | 2.271e-4 | 1.162e-3 | ×5.1 |

Symbols:

- **r** is the predicted infidelity of the Mølmer–Sørensen (MS) entangling gate, the sum of the error channels of the objective
  (`r_lin` in the code). For each design, r is evaluated on a finer mesh than the optimisation used, at the (a2, T) that is best
  in the environment the design is for.
- **a2** is the axial curvature of the trap potential. **C2ref** = 9.7095e-5 V/µm² is the conventional design's value.
- **T** is the MS pulse duration, and **z** is the ion height above the electrodes.
- **k12** and **rt** are the 12 K and room-temperature environments of the objective. Their inputs are in
  `cfg/E2E22_12K.json` and `cfg/E2E22R_RT.json` (folder `e2e_fidelity/E2E20_2026-10-27`).
- The **conventional design** is the CAD starting geometry of every run (iteration −1 of run `E2E22`).
- The **conventional protocol** sets a2 = C2ref, T = 15.94 µs, τ = 1.5 µs, t_w = 2 µs, t_g = 0, ρ = 1 and z = 180 µm. Here:
  - τ is the sin² ramp time;
  - t_w is the wrapper-pulse length, and t_g is the gap between the wrapper and the MS pulse;
  - ρ = Δ/Δ0 is the Raman detuning ratio, with Δ0 = −15.3 THz at 376.6 nm.

Where the numbers are stored (paths below `code/ionTrapsClaude_06172026/erNewXparam_invDes_results/`):

- E2E23B2: `e2e_fidelity/runs/E2E23B2/cert_global/certify10_it199.json`, point `best@k12`.
- E2E23R: `e2e_fidelity/runs/E2E23R/cert_it199/certify10_it199.json`, point `best@rt`.
- Conventional design and protocol: `../scripts/paper_figs_e2e22/out/verify_eval/budgets.json`, points `seed_conventional@k12` and
  `seed_conventional@rt`.

`tests/test_budgets.py` recomputes all of these from the stored fine-mesh solutions.

## Layout

| path | contents |
|---|---|
| `code/` | the code and data, laid out as the folder `/home/openam/Desktop/Nate` of the authors' workstation (see below) |
| `code/server/` | the BEM solver server, as deployed on the GPU hosts (a flat folder) |
| `print/` | print files: one zip per state with the STEP and STL of the whole 1350 µm × 1350 µm chip (mm units); `print/checks/` holds the checks made on them |
| `reference/` | the manuscript's figure PDFs and the generated tables, used by the tests |
| `tests/` | the tests ([Tests](#tests)) |
| `setup_paths.py` | points the absolute paths in the code at this checkout ([Installation](#installation)) |

Inside `code/` (`R` = `code/ionTrapsClaude_06172026/erNewXparam_invDes_results`):

| path | contents |
|---|---|
| `R/e2e_fidelity/E2E20_2026-10-27/scripts/run_e2e23h.sh`, `run_e2e23.sh` | run launchers: `run_e2e23h.sh` made E2E23B2, `run_e2e23.sh` made E2E23R; each script's header lists its flags and history |
| `R/e2e_fidelity/E2E20_2026-10-27/cfg/` | run configurations (`E2E22_12K.json`, `E2E22R_RT.json`) and the gate configuration |
| `R/e2e_fidelity/E2E18_CAMPAIGNS_2026-10-23/` | calibration inputs (`cfg/calib_moore2023.json`) and `scripts/audit_run.py`, which wraps every run |
| `R/codesign/e2e/kerr/` | the drivers (see the next paragraph); `drc40/` holds the 40 µm support rule, the closure and the checks; `e2e23s_certify.py` is the fine-mesh evaluation |
| `R/codesign/e2e/torchphys/` | the differentiable gate model in PyTorch (`trap.py`, `gate.py`, `model.py`, `objective3.py`, `policy.py`) |
| `R/codesign/pkg/`, `R/codesign/anh_run/`, `R/codesign/anharm/` | BEM adjoint and objectives, the base driver, the electrode-layout variants |
| `R/codesign/tapeout/` | print-file builders and checks (`run_tapeout_e2e23b2.sh`, `run_tapeout_e2e23r199b.sh`, `verify_print_1107.py`, ...) |
| `R/codesign/modal_e2e22s/` | how the BEM server was deployed on Modal (B200) for E2E23B2 (reference only: the image also needs a code bundle that is not included) |
| `R/e2e_fidelity/runs/` | run records ([Data](#data)) |
| `code/ionTrapsClaude_06172026/scripts/paper_figs_e2e22/` | figure and table scripts and their inputs (`out/`) |
| `code/ionTrapsDC/` | DC BEM engine and the mesher (`invdes_rich/`) |
| `code/ionTrapsSurrogate/` | the working directory of the drivers and of the fine-mesh evaluation |

The drivers are built as layers. Each driver imports the one before it and patches it, and each file's header says what it adds. The
chain is `e2e23h_driver.py` → `e2e23g` → `e2e23s` → `e2e23` → `e2e22` → `e2e18` → `e2e16` → ... → `e2e10` → `e2e7` →
`e2e5` → `e2e3_driver.py` (in `codesign/e2e/`) → `anh_run/anh_driver.py`.

## Data

Run records are in `R/e2e_fidelity/runs/<run>/`, linked from `R/codesign/runs_anh/<run>`. Each record holds:

- `metrics.csv`: one row per iteration (−1 = start).
- `log.txt` and `stdout.txt`: the run's logs.
- `history.json` and `final.json`.
- Per iteration k:
  - `phi_it<k>.txt`: RF-blade control points (13 height sections × 30 points × (x, y)).
  - `podium_it<k>.wkt`: electrode layout (WKT polygons).
  - `C_it<k>.npy`: multipole coefficients of the electrode potentials.
  - `scalars_it<k>.json` and `scalars18_it<k>.json`: protocol and scalar variables a2, T, τ, z, t_w, t_g, with their Adam state.
  - `spec_gen<k>.npz`: the layout generator.
- `checkpoint.pkl`: resume state.
- `*_settings.json` and `v6_config.json`: the settings the run used.
- `closed_it<k>.{npz,json,wkt.json}`: the fine-mesh evaluation of iteration k. The `.npz` holds the closed geometry's fine BEM mesh
  (`tris`), its solution (`C`, `Q`, `psiQ`) and `z_ion`.

| run | contents |
|---|---|
| `E2E23B2` | the 12 K design: iterations −1 to 199; fine-mesh evaluation of iteration 199 in `cert_global/` and of iteration 0 in `cert_it0/` |
| `E2E23R` | the room-temperature design: iterations −1 to 199; fine-mesh evaluation of iteration 199 in `cert_it199/`. `cert_global/` holds an earlier evaluation of iteration 197 |
| `E2E22` | iteration −1 = the conventional design (CAD seed) at the start of a run, and its fine-mesh evaluation in `cert_seed_global/`; `R/e2e_fidelity/geom_vs_tuning_fab/seed_z180.npz` is its fine-mesh solution at z = 180 µm |
| `E2E18-H`, `E2E18R-H` | settings files read by the evaluation scripts |

The figure inputs are in `scripts/paper_figs_e2e22/out/`:

- `verify_eval/`, `verify_bem/` and `verify_grad/`: evaluations, BEM checks and gradient checks.
- `snap2/` and `cad/`: renders.
- `sem_real/`: crops of the scanning electron micrographs of the printed devices (Fig. 4).
- `controls_*.json` and `blade_sections.json`.

`out/verify_eval/` also holds studies of earlier designs (E2E22, E2E22R) that the scripts still read and the paper does not use.

The print files (`print/`) are:

- `it0`: the conventional design as printed (centre box with vertical walls, widened supports under the 45° pad tips, exact layout
  corners, extruded RF blades).
- `E2E23B2_it199` and `E2E23R_it199`: the designs as printed.

Every electrode uses the 20/5/5 profile: 30 µm tall, with a 20 µm vertical support, a 5 µm sloped underside and a 5 µm lip, so the
top overhangs the support by 10 µm. Every gap between electrodes is within the 5–15 µm print rule. `print/checks/` records:

- the STL/STEP check (`verify_*.json`);
- overhang and support (`support_lip_*`, `support40_*`);
- gaps (`stl_gaps_*`, `wide_gaps_*`, `it0_gaps.json`, `design_rule_8_12um_*`);
- seams (`seam_check_*`);
- blade surfaces (`blade_surface_*`);
- the STEP-vs-STL comparison (`stepcover_*`);
- the volume-mesh gate (`mesh_gate_*`).

Two verdicts in `verify_*.json` read FAIL, and finer checks supersede them:

- `it0`: the 0.5 µm raster of the layout check reads the widest top gap as 15.23 µm. The exact check (`it0_gaps.json`) gives
  14.849 µm.
- `E2E23R_it199`: the STEP volume computed by OpenCASCADE is 1.15 % below the STL's, outside the check's 1 % tolerance. OpenCASCADE's
  volume is unreliable on the lofted blade solids. Meshing the STEP instead gives the STL's volume to 2e-6, and every STL vertex
  lies within 0.39 µm of the STEP surface (`stepcover_E2E23R_it199.json`).

## Installation

Tested with Python 3.12 on Linux.

```bash
pip install -r requirements.txt     # drivers, evaluation, figures, print-file scripts
python3 setup_paths.py              # once after cloning, and again after moving the checkout
```

The code names its folders by absolute path, the folder `/home/openam/Desktop/Nate` where it ran. The files are committed with
that path, so they match what ran. `setup_paths.py` replaces it with this checkout's `code/` folder in every `.py`, `.sh` and `.json`
file under `code/` and in the run checkpoints:

- `python3 setup_paths.py --check` lists any file that still names another location;
- `python3 setup_paths.py --restore` (or `git checkout -- code`) undoes the change.

The BEM server has its own environment (`requirements-server.txt`: torch 2.7.0 with CUDA 12.8, numpy 1.26.4, scipy 1.13.1). It runs
on a GPU or on the CPU:

```bash
cd code/server
python3 srv_locked_lambda.py --port 8765               # GPU (as in the runs)
python3 lambda_server.py --port 8765 --device cpu      # CPU
```

The server stores a dense N×N matrix, 4·N²·8 bytes. The optimisation meshes have N ≈ 19,700–23,000 panels (about 12–17 GB). The
fine meshes have N ≈ 35,800–37,200 (41–44 GB).

The runs used NVIDIA GPUs: B200 for E2E23B2 and for the fine-mesh evaluations, and A100 for E2E23R. On a 32-core CPU, one solve on the
optimisation mesh takes about a minute and an iteration takes several minutes. The driver itself runs on the CPU and uses up to about
24 GB of RAM.

## Running

Start a BEM server first (above). The paths below are relative to `code/`.

**An optimisation run** (`run_e2e23h.sh` made E2E23B2, `run_e2e23.sh` made E2E23R):

```bash
cd ionTrapsClaude_06172026/erNewXparam_invDes_results/e2e_fidelity/E2E20_2026-10-27/scripts
ENVN=12K CFG=$PWD/../cfg/E2E22_12K.json CODESIGN_LAMBDA_URL=http://127.0.0.1:8765/ GUARD=0 bash run_e2e23h.sh MY12K 200 fresh
ENVN=RT  CFG=$PWD/../cfg/E2E22R_RT.json CODESIGN_LAMBDA_URL=http://127.0.0.1:8765/ GUARD=0 bash run_e2e23.sh  MYRT  200 fresh
```

- The record goes to `e2e_fidelity/runs/<tag>`.
- `resume` instead of `fresh` continues from the checkpoint.
- `GUARD=0` skips the workstation's memory guard (`e2e_fidelity/tools/run_guarded_cmd.py`).

**The fine-mesh evaluation** of iteration 199 runs in the folder `ionTrapsSurrogate`, with `K=../ionTrapsClaude_06172026/erNewXparam_invDes_results/codesign/e2e/kerr`:

```bash
DRC40_TIP_UM2=25 E2E3_CERT_URL=http://127.0.0.1:8765/ E2E_SCRATCH=/tmp/cert_scratch \
  python3 $K/drc40/with_tipmargin40.py $K/e2e23s_certify.py E2E23B2 199 --env k12 --others rt --a2T-global --out <dir>
DRC40_TIP_UM2=25 E2E3_CERT_URL=http://127.0.0.1:8765/ E2E_SCRATCH=/tmp/cert_scratch \
  python3 $K/drc40/with_tipmargin40.py $K/drc40/with_crumb40.py $K/e2e23s_certify.py E2E23R 199 --env rt --others k12 --a2T-global --out <dir>
```

- The evaluation writes `<dir>/certify10_it199.json`.
- It also rewrites `runs/<run>/closed_it199.*`. Copy the run under another name first to keep the stored files (`tests/test_certify.py` does this).
- The same commands are in `R/codesign/tapeout/run_tapeout_e2e23b2.sh` and `run_tapeout_e2e23r199b.sh`.

**Figures and tables** (folder `ionTrapsClaude_06172026/scripts/paper_figs_e2e22`):

- `VPT_FIGURES=<dir> python3 <script>.py` writes the figure PDFs: `fig1_overview.py` (writes `fig1_concept.pdf`), `fig2_results.py`,
  `fig4_devices.py`, `si_filter22.py`, `si_fullbudget22.py`, `si_params22.py` and `si_traces22.py`.
- `make_numbers22.py` and `make_si_tables22.py` write `out/tex/`.
- `python3 studies22.py budgets` (run from `ionTrapsSurrogate`) recomputes the budgets.

## Tests

Run `python3 setup_paths.py` first. Each test writes to `tests/out/` and prints PASS or FAIL.

| test | what it checks | needs | time |
|---|---|---|---|
| `tests/test_budgets.py` | r and every error channel of the conventional design and protocol, the conventional design and both designs, recomputed from the stored fine-mesh solutions, against `budgets.json` | CPU | ~5 min |
| `tests/test_patch.py` | the correlated-surface-noise study (Supplementary table of correlated patches) recomputed from the stored fine-mesh solutions, against `out/verify_bem/patch_corr_e2e23.json` | CPU | ~1 h |
| `tests/test_figures.py` | the 7 figure PDFs (pixels at 100 dpi) and the generated tables, against `reference/` | CPU, `pdftoppm` | ~1 min |
| `tests/test_print_files.py` | the STL/STEP check rerun on `print/*.zip`, against `print/checks/verify_*.json` | CPU, gmsh | ~3–5 min per state |
| `tests/test_loop_step.py` | a fresh E2E23B2 run (`run_e2e23h.sh`, 12 K) for one iteration, against the first rows of `runs/E2E23B2/metrics.csv` | BEM server | ~15–30 min on CPU |
| `tests/test_certify.py` | the fine-mesh evaluation of E2E23B2 iteration 199 (or E2E23R), against the stored `certify10_it199.json` | BEM server with ≥ 48 GB | ~1 h on a GPU |
| `tests/test_certify.py --mesh-only` | the same evaluation up to the BEM solve: the printable closure and the fine BEM mesh, against the stored `closed_it199.wkt.json` and `closed_it199.npz` | CPU | a few minutes |

The results of these tests on the authors' workstation (Python 3.12.3, versions of `requirements.txt`; server on the CPU with
torch 2.7.0) are in [TESTS.md](TESTS.md).

## Notes

- **E2E23R restarts.** E2E23R was resumed from its checkpoint at iterations 10, 10, 13, 51 and 56 (5–6 Nov 2026) while the `drc40`
  support-rule code was being fixed. This release ships the final versions of that code. Iterations 0–55 ran with earlier versions
  of some `drc40` modules, so a fresh E2E23R run will not repeat its history exactly. E2E23B2 ran once, without restarts, with the
  shipped code.
- **Reruns.** A rerun's numbers depend at the floating-point level on the server hardware (GPU model or CPU). Over 200 iterations
  these differences add up, so a full rerun gives a nearby design, not the identical one. The stored records are the reference.
- **Deployment details.** Some scripts mention the authors' hosts:
  - `run_guarded_cmd.py` and `memguard.py`: a memory guard based on Linux cgroups;
  - the Modal and Lambda launch files: the hosts the BEM server ran on;
  - Modal tunnel addresses in the logs, which are replaced by `<modal-tunnel-url>`.

  None of these affect the computation.
- **Solver libraries.** `triangle` and `osqp` were used from a vendored folder on the workstation
  (`ionTrapsDC/invdes_rich/pylib`, not included). `requirements.txt` installs the same versions.

## Changes against the files as run

`code/MANIFEST_sources.json` lists the source path of every file under `code/` and its MD5 checksum when copied. Apart from the
absolute paths that `setup_paths.py` rewrites, every file is as run except:

| file | change |
|---|---|
| `scripts/paper_figs_e2e22/data22.py` | figure folder settable with `VPT_FIGURES` (was the manuscript repository's `figures/`) |
| `scripts/paper_figs_e2e22/si22.py` | output folder settable with `VPT_VERIFY_OUT` (default unchanged) |
| `scripts/paper_figs_e2e22/studies22.py` | designs of the budgets stage settable with `VPT_BUDGET_DESIGNS` (default unchanged) |
| `scripts/paper_figs_e2e22/patch22.py` | output folder settable with `VPT_PATCH_OUT` (default unchanged) |
| `runs/*/stdout.txt`, `runs/*/supervisor.log` | Modal tunnel addresses replaced by `<modal-tunnel-url>` |

## License and citation

The code is released under the MIT license ([LICENSE](LICENSE)). If you use it, please cite the article ([CITATION.cff](CITATION.cff)).
