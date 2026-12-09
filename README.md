# lisa_pipeline_prototype

![CI](https://github.com/YOUR_USERNAME/lisa_pipeline_prototype/actions/workflows/ci.yml/badge.svg)

A prototype of a parallel data-analysis pipeline for LISA Data Challenge
("Sangria") style data: a frequency-chunked search for nearly monochromatic
sources (galactic binaries), run through several parallel backends and
benchmarked, plus a small prototype for detecting massive black-hole binary
chirps.

**Status: first working version.** It is a learning and engineering prototype,
not a LISA analysis tool. The search is validated on synthetic data; running
it on the real Sangria files is the next step (see *Status* below).

## What is in the box

| Stage | Code | What it does |
|---|---|---|
| simulate | `synthetic.py` | coloured Gaussian noise plus sinusoidal sources, with a truth catalogue |
| preprocess | `search.py` | one FFT of the series, stored as band-limited power (`work/`) |
| search | `search.py`, `kernels.py` | normalise by the local noise (block median), find peaks above a threshold in one frequency chunk |
| refine | `refine.py` | matched filter over frequency and frequency drift for each candidate (the expensive part) |
| merge | `merge.py` | combine chunk results, check that no chunk is missing, write the catalogue and a provenance record |
| evaluate | `evaluate.py` | recall, false candidates and recovery vs injected power |
| benchmark | `benchmark.py` | strong-scaling timings, speedup and efficiency plots |
| mbhb | `mbhb.py`, `mbhb_cnn.py` | toy chirp simulation, track-search baseline, optional CNN |

How the search works: a nearly monochromatic source concentrates its power in
one frequency bin, and for a sinusoid of unknown amplitude and phase the
periodogram power is the maximum-likelihood statistic. Dividing by the local
noise level gives a statistic whose noise distribution is exponential, so a
threshold of 25 means a false-alarm probability of about `exp(-25)` per
independent bin. Each chunk also reads a guard region around its band, so a
chunked run gives exactly the same candidates as an unchunked one (this is
tested).

Every merged catalogue comes with `provenance.json`: input file checksum, git
commit, parameters, software versions, devices and run times.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                          # unit tests, ~2 s
lisa-pipeline demo              # simulate -> search -> merge -> evaluate, ~5 s
```

The demo writes everything to `demo_run/`: the candidate catalogue, metrics,
`recovery.png` and `provenance.json`.

Step by step (this is what the cluster and workflow files automate):

```bash
lisa-pipeline simulate --out data/synthetic.npz --truth data/synthetic_truth.csv
lisa-pipeline preprocess --input data/synthetic.npz --work work
lisa-pipeline search --work work --backend processes --workers 4 --n-chunks 32 --refine
lisa-pipeline merge --work work
lisa-pipeline evaluate --work work --truth data/synthetic_truth.csv
```

## Example output (synthetic data)

`lisa-pipeline demo --n-samples 524288 --n-sources 60` injects 60 sources with
powers between 10 and 400 (in local-noise units) and searches for them with
matched-filter refinement:

| Injected power | Sources | Recovered |
|---|---|---|
| < 30 | 24 | 8 % |
| 30 - 60 | 13 | 92 % |
| 60 - 120 | 9 | 100 % |
| > 120 | 14 | 100 % |

There were no false candidates. The loss of sensitivity below power ~30 is what
the threshold of 25 predicts. The figure is in `docs/figures/demo_recovery.png`.

The black-hole-binary baseline (`lisa-pipeline mbhb-experiment`, 400 test
images, 1 % false-alarm rate) detects 5 % of chirps at SNR 5-10, 45 % at 15-20,
87 % at 20-25 and 100 % at 25-30 (AUC 0.80); see
`docs/figures/mbhb_detection.png`. This is on a toy waveform in white noise, so
it says how the method behaves, not how LISA will perform.

Scaling results are not included because they depend on the machine: run the
benchmark section below and add your own figure.

## Parallel backends

| Backend | How | Command |
|---|---|---|
| serial | one process | `lisa-pipeline search --backend serial` |
| processes | local worker pool | `lisa-pipeline search --backend processes --workers 4` |
| MPI | chunks round-robin over ranks (`pip install mpi4py`) | `mpiexec -n 4 lisa-pipeline search --backend mpi` |
| Slurm job array | one array task per chunk | `sbatch scripts/slurm_search.sh` |
| Snakemake | whole workflow, local or on Slurm | `snakemake -s workflow/Snakefile --cores 4` |
| GPU (CuPy) | normalisation and refinement on the GPU | add `--device gpu` |

### Slurm (Docker cluster)

`cluster/` holds the image and compose override that mount this repository at
`/project` on every node (see `cluster/up.sh`). Then, inside the controller:

```bash
docker exec -it slurmctld bash
bash /project/scripts/slurm_pipeline.sh      # whole pipeline through a job array
bash /project/scripts/bench_slurm.sh 1 2 4   # array concurrency 1, 2, 4
```

The number of chunks is the number of array tasks (`--array=0-31%4` means 32
chunks, at most 4 at a time).

## Benchmarking

```bash
lisa-pipeline simulate --out data/bench.npz --truth data/bench_truth.csv \
    --n-samples 4194304 --n-sources 150
lisa-pipeline preprocess --input data/bench.npz --work work_bench --block 2048
lisa-pipeline benchmark --work work_bench --workers 1 2 4 8 --repeats 3 \
    --n-chunks 32 --refine --out results/benchmark.csv
lisa-pipeline plot-benchmark --csv results/benchmark.csv --out docs/figures/scaling.png
```

The scaling you can measure is bounded by the physical cores of the machine
(`benchmark.json` records `cpu_count`). The Docker cluster runs on the cores of
your own computer, so its numbers are an emulation of cluster scheduling, not of
a real cluster. MPI timings: run `mpiexec -n K lisa-pipeline search --backend
mpi --timing-csv results/benchmark.csv` once per K. For the GPU, run the same
search with `--device gpu` on a machine with CuPy (for example a Colab GPU).

## Massive black-hole binary prototype

```bash
lisa-pipeline mbhb-experiment --out results/mbhb            # baseline only
lisa-pipeline mbhb-experiment --out results/mbhb --cnn      # plus a CNN (needs torch)
```

White noise plus a toy Newtonian inspiral chirp; the non-ML baseline finds the
best rising path through the spectrogram. Detection efficiency is measured at a
fixed 1 % false-alarm rate, with the threshold calibrated on noise-only data.
This is deliberately idealised: the waveform is not a realistic merger model,
the noise is white and there is no LISA response.

## Using the real Sangria data

```bash
wget -c -O data/LDC2_sangria_training_v2.h5 \
  "https://zenodo.org/records/7132178/files/LDC2_sangria_training_v2.h5?download=1"
python scripts/inspect_h5.py data/LDC2_sangria_training_v2.h5
lisa-pipeline preprocess --input data/LDC2_sangria_training_v2.h5 --work work_real \
    --f-low 1e-3 --f-high 1e-2 --channel X
lisa-pipeline search --work work_real --backend processes --workers 4 --n-chunks 64
lisa-pipeline merge --work work_real
```

Things to know before reading anything into the result:

* The training file contains 30 million galactic binaries plus 17 verification
  binaries, so most of the band is a confusion background rather than isolated
  lines. The local-median noise estimate is a first approximation.
* Real signals are modulated by LISA's orbital motion, which spreads power over
  neighbouring bins and creates sidebands. This search models only a constant
  frequency and a linear drift.
* Evaluate against the loud, resolvable sources only (for example the 17
  verification binaries, whose parameters are known); a truth CSV needs a
  `frequency` column in Hz.
* The loader assumes the observed data are in a node with fields `t, X, Y, Z`
  and picks the one starting with `obs`. Check it with `scripts/inspect_h5.py`.

## Status

| Part | State |
|---|---|
| search, refine, merge, evaluate, provenance, process-pool backend, CLI | unit-tested and run on synthetic data (CI) |
| chunk invariance, missing-chunk detection | tested |
| HDF5 loader (`loading.py`) | tested on synthetic HDF5 files in CI; not yet on the real file |
| MPI backend | rank logic tested with a fake communicator; not yet run under `mpiexec` |
| GPU (CuPy) path | written, not yet run on a GPU |
| Slurm scripts, Snakemake workflow | written; run them on the cluster and report back |
| CNN | written, not yet trained (needs PyTorch) |
| real Sangria data | not yet run |

## Limitations

* Single TDI channel, no LISA response, no source overlap handling.
* The false-alarm threshold assumes independent bins; with zero padding the
  bins are correlated, so the real false-alarm rate is somewhat lower.
* Synthetic noise has a simple analytic colour, not the Sangria noise model.

## Layout

```
src/lisa_pipeline/   package (cli.py is the entry point)
scripts/             Slurm scripts, HDF5 inspector, data exploration
cluster/             Docker image and compose override for the Slurm cluster
workflow/, config/   Snakemake workflow and its parameters
tests/               pytest suite
docs/                notes and figures
```
