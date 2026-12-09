# CLAUDE.md

CAP 5610 (UCF, Fall 2026) one-person project: classify 250×250 single bone marrow cell images into 21 classes with CNNs. There are two models: a from-scratch baseline CNN and a fine-tuned ImageNet ResNet-50 (EfficientNet-B0 is the fallback). The dataset is HF `ekim15/bone_marrow_cell_dataset` (137k train / 17k val / 17k test). It is already in the local HF cache (`~/.cache/huggingface`). Class imbalance is about 3,700:1 (ABE has 6 train images and 1 each in val/test). The proposal deck `CAP 5610 Project Proposal Presentation.pptx` is the spec: slide 9 covers imbalance, slide 10 the tuning grid, slide 11 evaluation.

## Environment

- Windows 11, RTX 5070 (12 GB, Blackwell), 16 CPU cores.
- Use the venv interpreter `bmenv\Scripts\python` (Python 3.15). Nothing is installed globally.
- torch/torchvision come from the **cu130** index (`--index-url https://download.pytorch.org/whl/cu130`). cu128 has no cp315 wheels, and older CUDA builds don't support Blackwell. The cu130 build also includes sm_75 (Turing).
- PyYAML has no cp315 wheel, and its C extension needs MSVC. Install it first with `$env:PYYAML_FORCE_LIBYAML = "0"; bmenv\Scripts\python -m pip install pyyaml` (pure Python). Every other dependency installs from wheels. README "Setup" has the full sequence.

## Commands

```powershell
bmenv\Scripts\python -m pytest -q                                               # unit tests (no dataset/GPU needed)
bmenv\Scripts\python scripts/train.py --config configs/resnet50.yaml --smoke     # 1 epoch on ~2k images
bmenv\Scripts\python scripts/train.py --config configs/resnet50.yaml --benchmark 50
bmenv\Scripts\python scripts/train.py --config configs/baseline.yaml [--set key=value ...]
bmenv\Scripts\python scripts/train.py --resume runs/<run>
bmenv\Scripts\python scripts/tune.py search --model resnet50 --trials 30 [--smoke]
bmenv\Scripts\python scripts/tune.py top --study resnet50_search --k 3
bmenv\Scripts\python scripts/tune.py full --study resnet50_search --k 3
bmenv\Scripts\python scripts/evaluate.py --checkpoint runs/<run>/best.pt --split validation
bmenv\Scripts\python scripts/evaluate.py --compare runs/<a> runs/<b> --split test
bmenv\Scripts\python tools/check_images.py
bmenv\Scripts\python -m bone_marrow.preprocess                                   # preprocessing sanity checks
```

Run everything from the repo root, because the `configs/` and `runs/` paths are relative to it.

## Module map

`bone_marrow/` is the library package. Nothing in it is an entry point.

- `bone_marrow/__init__.py`: docstring only. **Keep it import-free**: loader workers import `bone_marrow.preprocess`/`bone_marrow.loader`, which runs it first.
- `bone_marrow/preprocess.py`: per-image transforms. Augmentation presets are in `AUG_PRESETS`; the HF `with_transform` hook is `with_preprocessing`.
- `bone_marrow/data.py`: label access, stratified subsets, class merge/drop lookup table, class weights, weighted sampler, `make_loader`, `build_data(cfg)`.
- `bone_marrow/loader.py`: `BatchLoader`, a multiprocess batch loader (ProcessPoolExecutor, spawn) whose workers never import torch. **Keep torch out of this module.**
- `bone_marrow/models.py`: `BaselineCNN`, ResNet-50 / EfficientNet-B0 builders, `set_trainable`, `freeze_bn_stats`, `param_groups`.
- `bone_marrow/engine.py`: losses (incl. `FocalLoss`), optimizer and LR schedule, train/eval loops, `fit()` (early stopping + checkpoints, written atomically), `benchmark()`. Autocast is bf16 on compute capability ≥ 8 (RTX 5070) and fp16 + GradScaler below that (Colab T4); see `amp_dtype`/`make_scaler`.
- `bone_marrow/metrics.py`: `compute_metrics` (macro-F1 primary) and the plots.
- `bone_marrow/cli.py`: `run_and_exit(main)`. Entry scripts end through it because torch 2.14 + Python 3.15 on Windows segfaults (exit 139) at interpreter shutdown after any CUDA conv work. It uses `os._exit` after flushing, so exit codes stay meaningful (0 ok, 1 error).
- `bone_marrow/config.py`: the `TrainConfig` dataclass (every tunable field) and typed YAML/`--set` loading.
- `scripts/train.py` / `scripts/tune.py` / `scripts/evaluate.py`: the command-line entry points.
- `tools/class_distribution.py`: EDA chart and counts (writes `class_distribution.png`/`.csv` to the current directory).
- `tools/check_images.py`: decodes every image (~20 s) and checks `bone_marrow.data.CORRUPT_IMAGES` is current. Train row 83795 is corrupt in the HF source itself and is excluded; one undecodable JPEG kills a loader worker and the whole run.
- `tests/`: pytest unit tests (`pytest.ini` puts the repo root on `sys.path`).
- `notebooks/colab_experiments.ipynb`: screens the test configs and a matching baseline list on a Colab T4 (stratified subset), combines the winners, and checks them on a second seed. Each run is a `scripts/train.py` subprocess. `runs/` is mirrored to Google Drive, and interrupted runs resume. It writes `configs/colab/`. Section 10 trains `FINAL_CONFIGS` (default `configs/resnet50_best.yaml`) on the full training set and compares them with the RTX 5070 runs; screening is off by default (`RUN_SCREENING`).
- `configs/`: default configs. `resnet50test1.yaml`–`resnet50test26.yaml` are the one-change ResNet-50 experiments: tests 1–16 come from the Tuning Plan sheet of `results/resnet50_results.xlsx`, tests 17–24 sweep lr, weight_decay and dropout over the proposal's slide 10 ranges, and tests 25–26 repeat tests 1 and 19 with seed 43 (second-seed check, Tuning Plan D1). Tests 2–26 build on test 1, and each file's comments say what changed. `resnet50_best.yaml` combines the best value of each tuned hyperparameter (test 1 + lr 3e-3 from test 19 + 250 px from test 10); its header lists the evidence. `configs/tuned/` is generated by `scripts/tune.py top`.

## Rules

- **Never use the test split for tuning or model selection.** Select on validation macro-F1 only. `scripts/evaluate.py --split test` runs once per final model; it writes a `TEST_EVALUATED` marker and refuses repeats without `--force`.
- Transform functions must stay **module-level and picklable**, and every script keeps the `if __name__ == "__main__":` guard. Loader workers use `spawn` on Windows.
- **Don't use torch's DataLoader here.** Its workers import torch (~1 GB commit each), and the 12-worker setup ran out of memory at epoch 6 of a full run. Workers that return torch tensors also crash (access violation in torch's shared-memory pickling, torch 2.14 + Python 3.15 on Windows). `loader.BatchLoader` workers import only numpy/PIL/datasets (~0.15 GB, measured) and return uint8 numpy batches. `engine._to_device` makes tensors and runs `preprocess.normalize` on the GPU. Keep `preprocess_image` and `normalize` numerically identical; a test checks this.
- **Entry scripts (`scripts/*.py`, `tools/check_images.py`) import torch/engine/data only inside functions.** Spawned workers re-run the main script's top level. Tests assert that neither the loader workers nor the entry scripts' top levels load torch, and workers print a `[warn]` if they do.
- Entry scripts in `scripts/` and `tools/` start with a `sys.path.insert(0, <repo root>)` line, so `python scripts/train.py` can import `bone_marrow`. Inside `bone_marrow/`, use relative imports (`from .data import ...`). Scripts and tests use `from bone_marrow.x import ...`.
- Commit limit is 48 GB (32 GB RAM + 16 GB page file), and other apps use ~28 GB of it. Each run uses `num_workers` train + `num_workers` val workers (default 12 + 12 ≈ 4 GB); `check_worker_memory` warns when it won't fit.
- Measured speed: ResNet-50 @ 224 px trains at ~790–845 img/s (GPU-bound, ~3 min/epoch). The baseline trains at ~1,470 img/s with 12 workers (the loader delivers ~1,850 img/s with `medium` aug). Re-measure with `--benchmark` before changing loader settings.
- Read labels via `data.labels_of()` (Arrow column), never through the transform. Make subsets with `Dataset.select()`. **Never `Dataset.map()` over images**: it rewrites the ~7 GB dataset.
- The `medium` augmentation preset is the original pipeline from the proposal. Don't change it silently; add a new preset instead.
- Run outputs go to `runs/` (gitignored, like `*.pt` and `*.db`). Use `--smoke` for quick checks. **Don't launch long training or tuning runs without asking**: a full ResNet-50 run takes about an hour, and a 30-trial search takes hours.
- Code style: library modules go flat in `bone_marrow/`, command-line entry points in `scripts/`, one-off dataset utilities in `tools/`. Each file starts with a docstring explaining what it does, why, and how to run it. Comments explain the reasoning behind non-obvious choices.
