# SparseCardioGS

SparseCardioGS is a continuous periodic Gaussian representation for sparse-phase 4D cardiac cine MRI. The paper “SparseCardioGS: A Continuous Periodic Gaussian Representation for Sparse-Phase 4D Cardiac Cine MRI” was accepted at CSCI 2026.

This repository contains the implementation and frozen six-phase conference configuration. Each fit starts from the end-diastolic (ED) image and segmentation. Registration to five observed phases initializes periodic motion. The pipeline fits appearance and motion, then evaluates the held-out phases and the annotations at end systole (ES).

## 1. Set up the environment

Run these commands from a Linux shell on a Slurm cluster. Use an H100 with a CUDA toolkit, a compatible C++ compiler, and a CUDA-enabled PyTorch build. The archived runs used Python 3.14.3 and PyTorch 2.10.0 with CUDA 12.8. If your cluster already supplies that environment, activate it and skip the virtual environment and PyTorch installation commands.

```bash
git clone https://github.com/AbhijitChallapalli/SparseCardioGS-CSCI2026.git
cd SparseCardioGS-CSCI2026
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[hpc]"
```

## 2. Prepare ACDC

Download the annotated training dataset from the [official ACDC challenge](https://www.creatis.insa-lyon.fr/Challenge/acdc/) and follow its data-use and citation terms. Extract it so that the ACDC directory contains `training/patient001/Info.cfg`, directly or under `database`. The loader uses each patient's cine and the annotated ED and ES masks from the training set.

The default ACDC directory is `ACDC` in your home directory. Edit `.env.local` if the data lives elsewhere. Set the cache and output directories to writable locations outside this repository.

```bash
cp .env.example .env.local
source .env.local
python scripts/create_acdc_split.py --raw-root "$ACDC_ROOT"
```

The split script regenerates the 20-subject development and 80-subject evaluation manifests using seed 2026. The conference runner checks the evaluation manifest against the frozen split before training. Leave the scientific configurations unchanged.

## 3. Check the setup

From a GPU allocation, build the CUDA renderer and run its sanity check. Load your cluster's CUDA and compiler modules first if required. The orchestration preflight only checks the configs, split, and command plan.

```bash
python scripts/check_cuda_build.py --build --sanity-check
python run_locked80_k6.py --array-index 0 --run-root "$RUN_ROOT" --preflight
```

## 4. Run the conference protocol

Submit from the repository root with the environment active. Select your site's H100 partition and account using the usual Slurm options. Keep the code, environment, and output directory consistent between submissions.

```bash
mkdir -p logs
sbatch slurm/locked80_k6_array.slurm
```

The first pass fits the ED representation, registers the observed phases, initializes Fourier motion, and stops at the Fourier preflight. After the jobs finish, check the task status before resuming.

```bash
python status_locked80_k6.py --run-root "$RUN_ROOT"
sbatch slurm/locked80_k6_array.slurm --resume
```

The second pass resumes the subject fits and runs the image, anatomy, function, deformation, and baseline evaluations. Once all 80 tasks show `complete`, aggregate the new outputs locally.

```bash
python status_locked80_k6.py --run-root "$RUN_ROOT"
python aggregate_locked80_k6.py --run-root "$RUN_ROOT" --output-dir "$RUN_ROOT/aggregate"
```

The six-phase protocol includes ED and excludes the known ES index from registration and fitting. Intensity normalization uses the full cine range before phase selection. The configurations fix the split, phase selection, model, and objective. CUDA kernels can produce small run-to-run differences.
