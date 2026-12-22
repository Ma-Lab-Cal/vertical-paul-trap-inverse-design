# Test results

Results of the tests in `tests/` on the authors' workstation, run from this release copy after `python3 setup_paths.py`, on
2026-12-21.  During the runs, every file access was traced: none of the tests read a file outside the release copy, and none
wrote outside it.

**Workstation.** Intel Core i9-14900KF (32 threads), 125 GiB of RAM, Ubuntu 24.04 (Linux 6.17).  Its NVIDIA RTX 4080 SUPER was not
used, because its 16 GB are too small for the BEM matrices.

**Software.** Driver and tests: Python 3.12.3 with the versions of `requirements.txt` (numpy 1.26.4, scipy 1.17.1, torch 2.11.0
CPU, shapely 2.1.2, matplotlib 3.10.9, pyvista 0.49.0, vtk 9.7.1, gmsh 4.15.2; triangle 20250106 and osqp 1.1.3 from the vendored
folder the runs used).  BEM server:
`python lambda_server.py --port 8791 --device cpu` (in `code/server/`) with torch 2.7.0, numpy 1.26.4 and scipy 1.13.1.

Symbols: r = predicted infidelity of the entangling gate (sum of the error channels of the objective, `r_lin` in the code);
N = number of boundary-element panels of a mesh; a2 = axial curvature of the trap potential; T = gate (pulse) duration;
z = ion height above the electrodes; C22 = quadrupole coefficient of the RF potential; RT = room temperature.

| test | result | details |
|---|---|---|
| `test_budgets.py` | PASS | 14 points; r and every error channel identical (largest relative difference 0) |
| `test_patch.py` | PASS | 96 rows; r and every error channel identical (largest relative difference 0) |
| `test_figures.py` | PASS | all 7 figure PDFs pixel-identical at 100 dpi; all 10 generated `.tex` files identical |
| `test_print_files.py` | PASS | all three states: every value of the STL and STEP checks identical to `print/checks/verify_*.json` |
| `test_loop_step.py` | PASS | iteration −1 to 1e-12 in r; iteration 0 to 3e-5 in r (two runs) |
| `test_certify.py --mesh-only` | PASS | E2E23B2 and E2E23R: printable closure and fine BEM mesh identical (N = 35,809 and 37,200) |
| `test_certify.py` (full) | not run | see below |

## Budgets

`test_budgets.py` recomputes r and its error channels from the stored fine-mesh solutions:

| point | r (stored) | r (recomputed) |
|---|---|---|
| conventional design and protocol, 12 K | 3.189442e-04 | 3.189442e-04 |
| conventional design and protocol, RT | 1.161919e-03 | 1.161919e-03 |
| E2E23B2 it 199 at its best (a2, T), 12 K | 3.868632e-05 | 3.868632e-05 |
| E2E23R it 199 at its best (a2, T), RT | 2.271455e-04 | 2.271455e-04 |

The reductions are ×8.24 at 12 K and ×5.12 at RT.  The test also covers the other 10 points of `budgets.json`:
the conventional design with the loop's Raman detuning, and at its best (a2, T); each design in the other environment; and each
design at the operating point of the loop.

## Correlated surface noise

`test_patch.py` reruns `patch22.py`, the study behind the Supplementary table of correlated patches.  From the stored fine-mesh
solutions (patch responses and panel areas) it builds the surface-noise tensor for patch potentials correlated over a length ℓ of
0–200 µm.  With it, r is evaluated for the conventional design and protocol, the conventional design at its best (a2, T), and both
designs at their best (a2, T), in both environments.  It also varies the noise spectrum S_E ∝ f^−α (spectral exponent α = 0 and 2
instead of 1) and the noise amplitude (×0.1 and ×10).  Here f is the frequency.  All 96 rows (r and every error channel) are
identical to the stored `patch_corr_e2e23.json`.  At ℓ = 0 the tensor agrees with the one stored with each solution to 1e-13.
Selected rows:

| variant | environment | r, conventional design and protocol | r, E2E23B2 | r, E2E23R |
|---|---|---|---|---|
| ℓ = 0 (as in the optimisation) | 12 K | 3.1894e-04 | 3.8686e-05 | 3.9795e-05 |
| ℓ = 0 | RT | 1.1619e-03 | 2.7533e-04 | 2.2715e-04 |
| ℓ = 200 µm | 12 K | 3.1896e-04 | 3.8969e-05 | 4.0463e-05 |
| ℓ = 200 µm | RT | 1.1638e-03 | 3.0081e-04 | 2.9413e-04 |
| α = 2 | RT | 1.1573e-02 | 2.3332e-03 | 2.3885e-03 |
| amplitude ×10 | RT | 1.3996e-02 | 2.1828e-03 | 1.8555e-03 |

The run took 56 minutes, with the other tests running at the same time.

## Print files

`test_print_files.py` unpacks each zip of `print/` and reruns `verify_print_1107.py` on its STL and STEP:

| state | STL triangles | smallest gap | widest top gap | largest overhang | values compared | differ |
|---|---|---|---|---|---|---|
| it0 (conventional design) | 1,517,810 | 8.985 µm | 15.232 µm (raster) | 14.849 µm | 333 | 0 |
| E2E23B2 it 199 | 2,108,350 | 8.706 µm | 13.454 µm | 14.5 µm | 297 | 0 |
| E2E23R it 199 | 1,928,206 | 7.641 µm | 13.153 µm | 18.118 µm | 297 | 0 |

The verdicts are reproduced too, including the two stored FAIL verdicts (it0's raster gap and E2E23R's OpenCASCADE volume); finer
checks supersede both (README, "Data").  The largest distance of the STEP surface outside the STL (0, 0.491 and 0.496 µm) is
reproduced exactly.

## One loop iteration

`test_loop_step.py` starts the E2E23B2 run afresh with `run_e2e23h.sh` against the CPU server.  It builds the conventional
design's loop mesh and evaluates it (iteration −1).  It then takes one optimisation step (BEM forward and adjoint solves, the gate
model's backward pass, the constrained update of the layout and the blades) and evaluates the result (iteration 0).  The test was
run twice:

| | r, iteration −1 | r, iteration 0 | largest difference, other physics columns (it 0) | N (it 0) | trench < 8 µm (it 0) |
|---|---|---|---|---|---|
| stored (B200 server) | 2.319457e-04 | 2.252489e-04 | | 20,550 | 49 µm² |
| run 1 (CPU server) | 2.319457e-04 | 2.252504e-04 | 2.9e-4 (bias voltage v_OUT) | 20,571 | 48 µm² |
| run 2 (CPU server) | 2.319457e-04 | 2.252552e-04 | 1.6e-3 (bias voltage v_OUT) | 20,605 | 94 µm² |

At iteration −1 every column agrees to 6e-10 or better.  The step amplifies the last-digit differences of the server's sums,
which are not reproducible from run to run on a multithreaded CPU either.  The two CPU runs differ from each other as much as from
the stored run.  The test therefore holds r, a2, T, z, C22 and the axial frequency to 1e-4 and the other physics columns to 1e-2.
It prints the layout diagnostics (panel count N, trench, DRC and closure areas) without comparing them; they change in steps with
sub-nanometre changes of the geometry.  One iteration took 12–19 minutes with the CPU server and the other tests running at the
same time, against 1.7 minutes on the B200.

## Fine-mesh evaluation

`test_certify.py --mesh-only` repeats the fine-mesh evaluation of iteration 199 up to the BEM solve, against a stand-in server that
records the request.  It builds the printable closure of the layout (40 µm support rule, flush pedestal, junction narrowing),
compares it with the stored `closed_it199.wkt.json`, and compares the fine BEM mesh that would be sent to the server with the stored
`closed_it199.npz` (`tris`).  Both are identical for both designs (N = 35,809 for E2E23B2, 37,200 for E2E23R); the closure took
4–5 minutes on one core.  The steps after the BEM solve use the same objective code as `test_budgets.py` and `test_loop_step.py`.

**The full fine-mesh evaluation was not rerun here.**  The fine meshes have N = 35,809 (E2E23B2) and 37,200 (E2E23R) panels.  The
dense BEM matrices (four N × N blocks in double precision) alone then take 41–44 GB, and the solve needs at least 48 GB on the
server.  That does not fit on the 16 GB GPU, and on the CPU it would exceed the memory we keep free on this shared workstation.
The stored evaluations (`runs/E2E23B2/cert_global/certify10_it199.json`, `runs/E2E23R/cert_it199/certify10_it199.json`) were
computed on an NVIDIA B200 GPU.  To repeat them, run `python3 tests/test_certify.py E2E23B2` (or `E2E23R`) with the server on a
GPU with at least 48 GB of memory.
