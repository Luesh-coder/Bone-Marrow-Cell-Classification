# Bone Marrow Cell Classification with CNNs

CAP 5610 Machine Learning (UCF, Fall 2026) project. It classifies single bone marrow cell images (250×250 RGB, May-Grünwald-Giemsa stain) into 21 cell types. The data is the [bone marrow cell dataset on Hugging Face](https://huggingface.co/datasets/ekim15/bone_marrow_cell_dataset), a copy of Matek et al., 2021. It has 137,093 train, 17,146 validation and 17,135 test images.

The class imbalance is severe: about 3,700:1 between the largest class (NGS) and the smallest (ABE, 6 training images). For that reason the primary metric is **macro-F1**.

## Project layout

```
bone_marrow/   library code, imported by everything else (no entry points)
scripts/       command-line entry points: train.py, tune.py, evaluate.py
tools/         dataset utilities (check_images.py, class_distribution.py) and
               make_presentation_figures.py
tests/         unit tests (pytest; no dataset or GPU needed)
configs/       YAML run configs; configs/tuned/ is written by `scripts/tune.py top`,
               configs/colab/ by the Colab notebook
notebooks/     colab_experiments.ipynb: experiments and final runs on a Colab T4
results/       results workbooks and resnet50_tests.csv (every ResNet-50 test, validation)
presentation_figures/  final charts and RESULTS_SUMMARY.md (the reported numbers)
```

## Pipeline

| Step | File | What it does |
|---|---|---|
| Preprocess | `bone_marrow/preprocess.py` | Resizes to `image_size` (224 px by default; 128 and 250 are also used), scales to [0, 1] and applies ImageNet normalization. Train-only augmentation comes in three presets: `light`, `medium` and `strong`. |
| Data | `bone_marrow/data.py`, `bone_marrow/loader.py` | Stratified subsets, class merge/drop, class weights, weighted sampler; a multiprocess batch loader whose workers never import torch |
| Models | `bone_marrow/models.py` | Baseline CNN (from scratch), pretrained ResNet-50, EfficientNet-B0 fallback |
| Training | `bone_marrow/engine.py`, `scripts/train.py` | Validates every epoch, early-stops on validation macro-F1, saves checkpoints |
| Tuning | `scripts/tune.py` | Optuna random search on 20% of train, then full runs for the top 3 configs |
| Evaluation | `scripts/evaluate.py`, `bone_marrow/metrics.py` | macro-F1, balanced accuracy, per-class P/R/F1, ROC-AUC, confusion matrix |
| EDA | `tools/class_distribution.py` | Per-class counts chart (`class_distribution.png` / `.csv`) |
| Data check | `tools/check_images.py` | Decodes every image and checks the corrupt-image exclusion list is current |

Settings live in `configs/*.yaml` (see `bone_marrow/config.py` for every field). Any field can be overridden with `--set key=value`.

## How to run

**What you need**
- **An NVIDIA GPU, for training.** The project was developed on an RTX 5070 under Windows 11 and also runs on Google Colab's free T4 (step 8). Without a GPU, the tests, smoke runs and evaluation still work on the CPU, but a full training run is far too slow. Apple's MPS is not used.
- **About 7 GB of free disk space** for the dataset. It downloads to the Hugging Face cache on first use.
- **Python:** 3.15 on Windows (the original setup), or 3.12 on Linux and on macOS 14+ with Apple silicon.

Run every command from the repository root, with the virtual environment activated so that `python` is its interpreter. The `configs/` and `runs/` paths are relative to the root.

### 1. Get the code

```bash
git clone https://github.com/Luesh-coder/Bone-Marrow-Cell-Classification.git
cd Bone-Marrow-Cell-Classification
```

### 2. Setup

**Windows (PowerShell), the original setup.** The CUDA 13.0 PyTorch wheels support the RTX 50-series (Blackwell) and older GPUs back to Turing (GTX 16xx / RTX 20xx).

```powershell
py -3.15 -m venv bmenv
bmenv\Scripts\activate
python -m pip install --upgrade pip
# PyYAML has no Python 3.15 wheel and its C extension needs MSVC; build the pure-Python version
$env:PYYAML_FORCE_LIBYAML = "0"; pip install pyyaml
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"
```

If PowerShell refuses to run `activate`, skip it and call `bmenv\Scripts\python` instead of `python` in every command.

**Linux and macOS (Python 3.12).** PyPI has the pinned torch 2.14.1 for Python 3.12, so `requirements.txt` installs everything. On macOS this needs Apple silicon and macOS 14 or newer; there is no torch 2.14.1 wheel for Intel Macs.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

On Linux with an NVIDIA GPU, if that check prints `False`, install the CUDA build of torch: `pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130`. macOS has no CUDA, so the check prints `False` and training runs on the CPU.

### 3. Check that everything works

```bash
python -m pytest -q                                                         # 40 unit tests; no dataset or GPU needed
python -m bone_marrow.preprocess                                            # preprocessing checks (downloads the dataset, ~6.9 GB, first time)
python scripts/train.py --config configs/resnet50test19.yaml --smoke         # 1 epoch on ~2k images, end to end
python scripts/train.py --config configs/resnet50test19.yaml --benchmark 50  # img/s and estimated time per epoch
```

The first ResNet-50 run also downloads the ImageNet weights (~100 MB).

### 4. Train the final models

These are the configs selected on validation macro-F1. The scores come from `presentation_figures/RESULTS_SUMMARY.md`.

| Model | Config | Val macro-F1 | Test macro-F1 | Time (RTX 5070) |
|---|---|---|---|---|
| Baseline CNN (tuned by random search) | `configs/tuned/baseline_search_rank1.yaml` | 0.690 | 0.660 | up to ~1 h (30 epochs, early stopping) |
| ResNet-50 (fine-tuned, lr 3e-3) | `configs/resnet50test19.yaml` | 0.738 | 0.719 | ~40 min (12 epochs) |

```bash
python scripts/train.py --config configs/tuned/baseline_search_rank1.yaml
python scripts/train.py --config configs/resnet50test19.yaml
```

- **Where the results go.** Each run prints its folder (`Run dir: runs/<timestamp>_<name>`) and writes the files listed under [Run outputs](#run-outputs).
- **Expected variation.** A rerun lands within about ±0.01 of these scores, because data order and GPU arithmetic vary between runs.
- **Overriding settings.** Any config field can be changed with `--set key=value`, for example `--set seed=43` or `--set num_workers=4`. Use fewer loader workers on a machine with fewer CPU cores or less RAM.
- **After an interruption.** Continue with `python scripts/train.py --resume runs/<run>`.
- **A possible replacement for test 19.** `configs/resnet50_best.yaml` combines the best value of every tuned hyperparameter. It replaces test 19 only if it beats it on validation at both seeds 42 and 43 (see [the Colab section](#hyperparameter-experiments-on-google-colab-t4)).

### 5. Evaluate

```bash
# Validation: any time, as often as you like
python scripts/evaluate.py --checkpoint runs/<run>/best.pt --split validation

# Test set: ONCE per final model. A second test run of the same checkpoint is refused without --force
python scripts/evaluate.py --checkpoint runs/<baseline_run>/best.pt --split test
python scripts/evaluate.py --checkpoint runs/<resnet_run>/best.pt --split test

# Side-by-side table of both models
python scripts/evaluate.py --compare runs/<baseline_run> runs/<resnet_run> --split test
```

Each evaluation writes `runs/<run>/eval_<split>/`:
- `metrics.json`
- `per_class.csv`
- `confusion_matrix.png`
- `predictions.npz`: probabilities and labels

The default is 8 loader workers; pass `--num-workers 2` on a machine with few cores. Never use the test split to choose between models or settings: choose on validation, then test once.

### 6. Rebuild the presentation figures

```bash
python tools/class_distribution.py          # class_distribution.csv / .png in the repo root (reads the dataset)
python tools/make_presentation_figures.py   # writes presentation_figures/*.png; no GPU or torch needed
```

The figure script reads the two final runs named at its top (`RESNET` and `BASE`), so point those at your own run folders first. Both runs need a test evaluation (`eval_test/`) from step 5.

### 7. Optional: repeat the tuning

```bash
# One-change ResNet-50 experiments (tests 1-26, ~40 min each on the RTX 5070; each file's header says what it changes)
for i in $(seq 1 26); do python scripts/train.py --config configs/resnet50test$i.yaml; done     # bash
1..26 | ForEach-Object { python scripts/train.py --config "configs/resnet50test$($_).yaml" }   # PowerShell

# Optuna random search on 20% of train, then full runs of the top 3
python scripts/tune.py search --model baseline --trials 30 --study baseline_search
python scripts/tune.py top --study baseline_search --k 3
python scripts/tune.py full --study baseline_search --k 3
```

`configs/baseline.yaml` and `configs/resnet50.yaml` are the untuned starting points. To keep a setting fixed during a search, pass it with `--set` (for example `--set optimizer=adamw`). An interrupted search continues when you re-run the same `search` command, because the study is stored in `runs/tuning/<study>.db`.

### 8. On Google Colab (no local GPU needed)

1. Open [`notebooks/colab_experiments.ipynb` in Colab](https://colab.research.google.com/github/Luesh-coder/Bone-Marrow-Cell-Classification/blob/main/notebooks/colab_experiments.ipynb).
2. Choose **Runtime → Change runtime type → T4 GPU**, then **File → Save a copy in Drive** so your setting changes are kept.
3. Check the settings cell in section 1: `FINAL_CONFIGS`, `FINAL_SEEDS` and `RUN_SCREENING`.
4. Choose **Runtime → Run all**, and allow Google Drive access when asked.
   - The notebook clones this repository, installs the packages, downloads the dataset, runs the tests and a smoke run, and measures speed. Then it trains.
   - Results are copied to `MyDrive/bone_marrow_colab/`.
5. If the session disconnects, open the notebook again and **Run all**. Finished runs are skipped, and an interrupted one resumes from its last epoch.

A free T4 has only 2 CPU cores and trains at about 100 img/s, so one full ResNet-50 run takes 5–6 hours. [The Colab section](#hyperparameter-experiments-on-google-colab-t4) describes what each part of the notebook does.

### Run outputs

Each training run writes `runs/<timestamp>_<name>/`:

| File | Contents |
|---|---|
| `config.yaml` | The exact settings of the run |
| `history.csv`, `curves.png` | Per-epoch loss, macro-F1, balanced accuracy, LR and speed |
| `best.pt` | Best epoch by validation macro-F1 (model, config, class names) |
| `last.pt` | Latest epoch with optimizer state, used for `--resume` |
| `val_metrics.json`, `val_best/` | Validation metrics of the best epoch, per-class CSV, confusion matrix |
| `eval_test/` | Written by `scripts/evaluate.py --split test` |

## Hyperparameter experiments on Google Colab (T4)

[`notebooks/colab_experiments.ipynb`](notebooks/colab_experiments.ipynb) runs the one-change experiments on a free Colab T4. For ResNet-50 these are `configs/resnet50test1.yaml`–`24`: tests 17–24 (the lr, weight decay and dropout sweep) have priority `sweep`, and the seed-43 repeats (tests 25–26) are left out because the notebook runs its own second-seed check. The notebook defines the matching baseline CNN list. It:

1. ranks the changes on a stratified 20% training subset (the `screen` stage), by validation macro-F1 against each model's reference;
2. combines the winners, taking one per interacting group of fields, and repeats the reference and the combination with a second seed;
3. optionally trains the combination on the full training set (the `full` stage), or you can run its exported config (`configs/colab/*.yaml`) on the RTX 5070.

The tuning itself was finished on the RTX 5070, so the screening runs are off by default (`RUN_SCREENING = False`). Section 10 trains the configs in `FINAL_CONFIGS` on the full training set and compares them with the 5070 runs of the same seed. The default is `configs/resnet50_best.yaml`, the best value of each tuned hyperparameter: test 1 plus the learning rate of test 19 (3e-3, the only change that won at both seeds) and the image size of test 10 (250 px, a tie). It replaces test 19 as the final model only if it wins on validation at both seeds 42 and 43. On a free T4 one run takes about 6 hours (about 45 minutes on the RTX 5070).

Each experiment is an ordinary `scripts/train.py` run. Runs are mirrored to Google Drive, so after a Colab disconnect, re-running the notebook skips finished runs and resumes the interrupted one. The test split is never used.

On GPUs without bf16 hardware (compute capability < 8, such as the T4), training autocasts to fp16 with a GradScaler. Ampere and newer, including the RTX 5070, keep bf16. On free Colab's 2 CPU cores the data loader, not the GPU, is usually the bottleneck. The notebook benchmarks it and estimates run times before starting.

## Imbalance options

These are config fields, and the tuner searches over most of them:

- `loss`: `ce`, `weighted_ce`, `focal` (with `class_weight_scheme`: `inv_sqrt`, `inverse`, `effective_num`, `none`)
- `sampler: weighted` draws each class with probability ∝ count^-`sampler_power`
- `rare_aug: strong` applies stronger augmentation to classes with fewer than `rare_threshold` training images
- `merge: {ABE: EOS}` / `drop: [KSC]` merge or drop classes too small to learn. Report this if you use it.

The baseline CNN's width is a config field too: `baseline_width` multiplies its channel counts (1.0 = 32-64-128-256-256, ~1M parameters; 2.0 ≈ 4M). The default baseline underfits: its final train accuracy (0.82, with augmentation) stayed below validation accuracy (0.84).

## Timings (RTX 5070, 12 loader workers, measured)

| Run | Throughput | Time |
|---|---|---|
| Baseline CNN @ 224 px | ~1,470 img/s | ~2 min per epoch with validation; 30 epochs max ≈ 1 h |
| ResNet-50 @ 224 px | ~845 img/s (limited by the GPU, 3 GB memory) | ~3 min per epoch with validation; 20 epochs max ≈ 1 h |
| Tuning trial (20% subset, ≤ 8 epochs) | | ~4–6 min; 30 trials ≈ 2–3 h, less with pruning |

Early stopping usually ends runs sooner. Re-measure with `python scripts/train.py --config <cfg> --benchmark 80`.

## Troubleshooting (Windows)

- **Why there's a custom loader (`bone_marrow/loader.py`) instead of torch's DataLoader.** On this setup (Windows, torch 2.14, Python 3.15), every DataLoader worker imports torch and its CUDA DLLs, about 1 GB of commit memory each. A full run died with `MemoryError` at epoch 6 once other programs took their share. Workers that returned torch tensors also crashed. The loader's workers import only numpy, PIL and `datasets` (~0.15 GB each) and return uint8 numpy batches. The GPU does the normalization (`preprocess.normalize`), and uint8 is 4× less data to pass between processes.
- **`MemoryError` or `[warn] training needs ~N GB of commit memory`.** RAM plus page file is nearly used up. Close other programs, lower `num_workers`, or enlarge the Windows page file (currently fixed at 16 GB).
- **Exit code 139 (segfault) after a run finishes.** This torch build crashes during Python shutdown once CUDA convolutions have run, after all outputs are written. The scripts avoid it by ending through `bone_marrow.cli.run_and_exit`, so they exit with 0 on success and 1 on error. Your own scripts that train models may still show 139 at exit; their results are fine.
- **Entry scripts (`scripts/*.py`, `tools/check_images.py`) keep heavy imports inside functions.** On Windows every worker process re-runs the main script's top level, so a top-level `import torch` would cost ~1 GB per worker again. For the same reason `bone_marrow/__init__.py` imports nothing. If torch gets into a worker anyway, the worker prints a `[warn]`.

## Notes

- The split is not patient-level, so results may be slightly optimistic. State this in the report.
- One training image is corrupt *in the source dataset*: train row 83795 (MYB) can't be decoded, and the Hugging Face Parquet file has the same broken bytes. It is excluded from every run (`bone_marrow.data.CORRUPT_IMAGES`), so training uses 137,092 images. Validation and test are clean. Re-check with `python tools/check_images.py`.
- ABE has only 1 validation and 1 test image, so its per-class scores are very noisy.
