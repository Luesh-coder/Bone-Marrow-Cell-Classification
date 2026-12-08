# Results summary: numbers for the final presentation

Charts are regenerated with `python tools/make_presentation_figures.py` (no GPU needed).
Final models were chosen on validation macro-F1; each was scored once on the test set.

- **Baseline CNN**: `runs/20261113-184219_baseline_search_rank1` (best of a 30-trial random search; 128 px, light aug, AdamW lr 4.1e-3, batch 32, 30 epochs)
- **ResNet-50**: `runs/20261113-121727_resnet50test19` (ImageNet, all layers, head lr 3e-3 / backbone 3e-4, AdamW, cosine, 12 epochs, best epoch 10)

## Held-out test set (17,135 images, all 21 classes)

| Metric | Baseline CNN | ResNet-50 | Change |
|---|---|---|---|
| Macro-F1 (primary) | 0.660 | 0.719 | +0.059 |
| Balanced accuracy | 0.676 | 0.747 | +0.071 |
| Accuracy | 0.847 | 0.871 | +0.024 |
| Macro ROC-AUC | 0.983 | 0.991 | +0.008 |
| Validation macro-F1 | 0.690 | 0.738 | +0.048 |

## Key findings

- Transfer learning is the biggest win: ResNet-50 beats the tuned scratch CNN on every metric, and it passes the baseline's best validation score by epoch 5.
- Fine-tuning depth matters most: frozen backbone 0.381, last block only 0.682, all layers 0.730 (validation macro-F1).
- Class weighting is required: plain cross-entropy drops to 0.683 (−0.047). Focal loss, a weighted sampler and effective-number weights all tie with inverse-sqrt weights or come out slightly worse.
- Strong augmentation on the rare classes only collapsed to 0.569: the model learned that "looks augmented" means "rare class".
- Best single change: head lr 3e-3 (+0.008), confirmed at a second seed (+0.008). Reruns with a different seed shift scores by about 0.006–0.009, so changes under ±0.01 count as ties.
- F1 rises with training-set size. Common classes reach F1 ≥ 0.90 (EOS 0.96, EBO 0.95, NGS 0.92, LYT 0.91, PLM 0.91, ART 0.90). The rarest are weakest (LYI 0.38; ABE 0.00 from a single test image).
- The top mistakes are neighbouring maturation stages: NGS→NGB 170, NGB→NGS 157, PMO→MYB 138, NGB→MMZ 77.

## Figures

| File | Use it for |
|---|---|
| 01_test_metrics_baseline_vs_resnet50.png | Headline results |
| 02_per_class_f1_dumbbell.png | Per-class comparison of the two models |
| 03_f1_vs_training_size.png | Why rare classes are hard |
| 04_resnet50_ablation_deltas.png | All one-change ResNet-50 experiments |
| 05_learning_rate_sweep.png | How the final learning rate was chosen |
| 06_val_macro_f1_curves.png | Training progress, both models |
| 07_top_confusions.png | Error analysis |
| 08_class_distribution.png | Dataset imbalance |
| 09/10_confusion_matrix_*_test.png | Full row-normalised confusion matrices |
| 11/12_training_curves_*.png | Loss and validation curves for each model |
