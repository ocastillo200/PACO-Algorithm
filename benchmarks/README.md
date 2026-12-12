# Benchmarks and validation scripts

Scripts behind the timing, memory and detection results of the accompanying paper. Run them from the repository root, e.g. `python benchmarks/round3_experiments.py null --datasets sph3 --cpu 8`; each script's docstring lists its options.

## Data

No data is included in this repository.

- **EIDC data (`challenge/subchallenge_1/`)**: the ADI datasets of subchallenge 1 of the Exoplanet Imaging Data Challenge (Cantalloube et al. 2020, Proc. SPIE 11448, 114485A), with the challenge's own file names (`sphere_irdis_cube_3.fits`, `sphere_irdis_pa_3.fits`, `sphere_irdis_psf_3.fits`, `sphere_irdis_pxscale_3.fits`, …). They are on Zenodo, [doi:10.5281/zenodo.3361544](https://doi.org/10.5281/zenodo.3361544) (`subchallenge_1.zip`, ~2 GB); unzip the files into that folder.
- **HR 8799 (SPHERE/IRDIS, ESO program 095.C-0298(C))**: used by `e10_full_frame.py` and `round3_experiments.py`, passed with `--cube`, `--angles` and `--psf`; available from the ESO Science Archive, not distributed.
- **Synthetic cubes**: generated on the fly by `_common.make_synthetic_dataset` (random correlated noise, field rotation 0–60°); no files needed.

## Scripts

`tests/` holds the unit tests: `python -m pytest`.

| Script | What it produces | Data |
|---|---|---|
| `round3_experiments.py null` | Null realizations (opposite, rolled angles), per-annulus widths, check against the true-angle map, tails, groups above 5 | EIDC, HR 8799 |
| `round3_experiments.py inject` | Companions injected at a calibrated S/N, Fast vs Full PACO | EIDC sph3, nirc2_3 |
| `round3_experiments.py ablation` | VIP's departures switched on in this code: null width and calibrated S/N of known and injected companions | EIDC, HR 8799 |
| `recompute_null_band.py` | The checks of `null` recomputed without the offsets near 0 and T, from saved realizations | outputs of `null --save-maps` |
| `r13_injection_check.py` | Injection with the normalized vs the template PSF: S/N retention and flux bias | HR 8799, EIDC |
| `r19_nirc2_patch.py` | NIRC2 null width, tail and detections against the patch size | EIDC NIRC2 |
| `s12_lmircam_binning.py` | LMIRCam calibration with frames averaged in groups | EIDC LMIRCam |
| `s19_cgroup_peak.py` | Peak memory counted by the kernel (cgroup `memory.peak`) | HR 8799 |
| `e1_null_test.py` | Null S/N maps of this implementation and VIP on one rolled sequence | EIDC sph3 |
| `e9_memory_limit.py` | Completion under a fixed memory limit, monitor or cgroup, this implementation vs VIP | EIDC sph3, nirc2_3 |
| `e10_full_frame.py` | Full 1024×1024 frame: time, memory and planet S/N | HR 8799 |
| `bench_vs_vippaco.py` | Time and memory across worker counts, this implementation vs VIP | `--data`† |
| `bench_full_cube_comparison.py` | Shared store with and without ring traversal (ring vs raster order) | `--data`† |
| `bench_ring_landscape.py` | Run time over field sizes and frame counts (time model) | synthetic |
| `ring_profile.py` | Where ring traversal spends its time | synthetic |
| `local_checks.py` | Short checks: memory budget, cubic interpolation | EIDC sph3, HR 8799 |
| `saved_checks.py` | Checks on saved outputs, no PACO run | outputs of `round3_experiments.py` |
| `run_cube.py` | Raw, self-calibrated and calibrated S/N maps of any cube, as FITS | any |
| `bench_gpu_stats.py` | GPU statistics stage vs CPU (needs CuPy and a CUDA device) | `--data`† |

† `--data real` (default: EIDC sph3) or `--data synthetic`.

`challenge/` holds the EIDC detection scripts: `run_all_eidc.py` (maps, calibrations and scores of the nine datasets), `eidc_scoring.py` (the EIDC scorer), `matched_fp.py` (detections at matched false positives), `eidc_truth.py` and `eidc_truth.json` (companion positions read from the figures of Cantalloube et al. 2020, not official), `rerun_sph3_challenge.py`, `plot_challenge_results.py`, `run_sph3_grid2.py` and `run_vippaco_sph3.py` (sph3 maps, metrics, finer grid and VIP's FastPACO), and `sph3_data.py` (data loading).

## Commands behind the paper

Run on a 32-core server (`--cpu 32`); `$HR` stands for `--cube data/HR8799/center_im.fits --angles data/HR8799/rotnth.fits --psf data/HR8799/median_unsat.fits`.

```bash
# Detection on the EIDC (maps, calibrations, scores)
python3 challenge/run_all_eidc.py run --methods full fast3 --cpu 32
python3 challenge/run_all_eidc.py run --methods null --cpu 32
python3 challenge/run_all_eidc.py run --methods vip --cpu 32
python3 challenge/run_all_eidc.py score

# Null realizations and check of the calibration
python3 benchmarks/round3_experiments.py null --datasets sph1 sph2 sph3 nirc2_1 nirc2_2 nirc2_3 \
    lmircam_1 lmircam_2 lmircam_3 --maps 32 --cpu 32 --save-maps
python3 benchmarks/round3_experiments.py null --datasets sph2 sph3 nirc2_3 --methods full --maps 16 --cpu 32 --save-maps
python3 benchmarks/round3_experiments.py null --datasets hr8799 --size 1024 --methods fast full --maps 8 --cpu 32 $HR --save-maps
python3 benchmarks/recompute_null_band.py --src challenge/outputs/round3

# Injections, Fast vs Full PACO
python3 benchmarks/round3_experiments.py inject --datasets sph3 --cubes 6 --per-cube 6 --maps 16 --cpu 32
python3 benchmarks/round3_experiments.py inject --datasets nirc2_3 --cubes 8 --per-cube 6 --maps 16 --cpu 32

# VIP's departures
python3 benchmarks/round3_experiments.py ablation --datasets sph3 --maps 16 --cubes 6 --per-cube 6 --cpu 32
python3 benchmarks/round3_experiments.py ablation --datasets hr8799 --size 400 --maps 10 --cubes 4 --per-cube 8 --cpu 32 $HR
python3 benchmarks/round3_experiments.py ablation --datasets sph2 nirc2_1 hr8799 --size 400 \
    --variants published fullsum --maps 8 --cubes 4 --per-cube 8 --targets 6 8 10 12 14 16 \
    --inject-psf template --tag _v32 --cpu 32 $HR
python3 benchmarks/r13_injection_check.py --datasets hr8799 sph3 nirc2_3 --cpu 32 --cubes 4 --per-cube 8 --size 400 $HR

# NIRC2 patch size and LMIRCam frame averaging
python3 benchmarks/r19_nirc2_patch.py --datasets nirc2_1 nirc2_2 nirc2_3 --decrements 0 4 8 10 --maps 16 --cpu 32
python3 benchmarks/s12_lmircam_binning.py --datasets lmircam_1 lmircam_2 lmircam_3 --bins 1 4 16 64 --maps 16 --cpu 32

# Scaling and ring traversal
python3 benchmarks/bench_ring_landscape.py --nproc 63 --sampling full --no-gpu --memory-backend pss
python3 benchmarks/bench_full_cube_comparison.py --data synthetic --shape 200,120,120 \
    --nproc 1,2,4,8,16,32,63 --skip-old --no-gpu --memory-backend pss
python3 benchmarks/bench_full_cube_comparison.py --data synthetic --shape 200,1024,1024 --nproc 32 \
    --skip-old --no-gpu --memory-backend pss          # also 240, 480 px
python3 benchmarks/bench_full_cube_comparison.py --data synthetic --shape 200,400,400 --nproc 32 \
    --skip-old --no-gpu --cache-memory-fraction 0.01 --memory-backend pss

# Run time and memory against VIP (sph3)
python3 benchmarks/bench_vs_vippaco.py --impls full --nproc 1,2,4,8,16,32 --repeats 3 --memory-backend pss
python3 benchmarks/bench_vs_vippaco.py --impls fast --nproc 1,2,4,8,16,32 --repeats 3 --memory-backend pss
python3 benchmarks/bench_vs_vippaco.py --impls vip --blas-threads 1 --nproc 1,2,4,8,16,32 --memory-backend pss

# Memory limit
python3 benchmarks/e9_memory_limit.py --cpu 8
python3 benchmarks/e9_memory_limit.py --cpu 8 --cgroup --dataset nirc2_3 --only ours_full ours_fast --limits 8 4 2 1
python3 benchmarks/e9_memory_limit.py --cpu 32 --cgroup --dataset nirc2_3 --only ours_full ours_fast --limits 16 8 4 2 1

# HR 8799 full frame
python3 benchmarks/e10_full_frame.py real $HR --channel 0 --cpu 32 --memory-backend pss
python3 benchmarks/local_checks.py cubic --dataset hr8799 --cpu 32 --size 1024 $HR
for m in full fast; do
    systemd-run --user --scope --quiet python3 benchmarks/s19_cgroup_peak.py --dataset hr8799 --method $m --cpu 32 --size 1024 $HR
done
```

Multiprocessing uses the `fork` start method, so the parallel benchmarks require Linux or macOS. Peak memory is measured with `psutil` by default, which counts pages shared between processes once per process; on Linux, `--memory-backend pss` gives a de-duplicated measurement.
