"""Build the final-presentation charts from finished run outputs.

Reads only files that training/evaluation already wrote (runs/*/history.csv,
eval_test/*, results/resnet50_tests.csv, class_distribution.csv) - no torch, no
dataset, no GPU - and writes PNGs to presentation_figures/.

Run from the repo root:  python tools/make_presentation_figures.py
"""
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "presentation_figures"
OUT.mkdir(exist_ok=True)

RESNET = ROOT / "runs/20261113-121727_resnet50test19"        # final ResNet-50 (val-selected)
BASE = ROOT / "runs/20261113-184219_baseline_search_rank1"   # final tuned baseline CNN

# Palette: categorical slots 1-2 of the reference palette, light surface.
C_RES, C_BASE = "#2a78d6", "#eb6834"
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 12, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("wrote", name)


res_test = json.load(open(RESNET / "eval_test/metrics.json"))
base_test = json.load(open(BASE / "eval_test/metrics.json"))

# 1. Headline test metrics, grouped bars -------------------------------------------
metrics = [("macro_f1", "Macro-F1\n(primary)"), ("balanced_accuracy", "Balanced\naccuracy"),
           ("accuracy", "Accuracy"), ("macro_roc_auc", "Macro\nROC-AUC")]
fig, ax = plt.subplots(figsize=(9, 5))
w = 0.36
for i, (k, _) in enumerate(metrics):
    for off, m, c in ((-w / 2, base_test, C_BASE), (w / 2, res_test, C_RES)):
        ax.bar(i + off, m[k], w - 0.03, color=c)
        ax.text(i + off, m[k] + 0.012, f"{m[k]:.3f}", ha="center", va="bottom", fontsize=11, color=INK)
ax.set_xticks(range(len(metrics)), [l for _, l in metrics])
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score on held-out test set (n = 17,135)")
ax.grid(axis="x", visible=False)
ax.set_title("Test set: ResNet-50 wins on every metric")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_BASE), plt.Rectangle((0, 0), 1, 1, color=C_RES)],
          labels=["Baseline CNN (from scratch)", "ResNet-50 (ImageNet, fine-tuned)"],
          loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
save(fig, "01_test_metrics_baseline_vs_resnet50.png")

# 2. Per-class test F1, dumbbell sorted by training-set size --------------------------
counts = {r[""]: int(r["train"]) for r in read_csv(ROOT / "class_distribution.csv")}
pr = {r["class"]: float(r["f1"]) for r in read_csv(RESNET / "eval_test/per_class.csv")}
pb = {r["class"]: float(r["f1"]) for r in read_csv(BASE / "eval_test/per_class.csv")}
order = sorted(counts, key=counts.get)  # rarest at the bottom after inversion
fig, ax = plt.subplots(figsize=(9, 9))
for y, c in enumerate(order):
    ax.plot([pb[c], pr[c]], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
ax.scatter([pb[c] for c in order], range(len(order)), s=70, color=C_BASE, zorder=2,
           edgecolor=SURF, linewidth=2, label="Baseline CNN")
ax.scatter([pr[c] for c in order], range(len(order)), s=70, color=C_RES, zorder=3,
           edgecolor=SURF, linewidth=2, label="ResNet-50")
ax.set_yticks(range(len(order)), [f"{c}  ({counts[c]:,})" for c in order], fontsize=11)
ax.set_xlim(-0.02, 1.02)
ax.set_xlabel("Test F1 per class")
ax.axhline(len(order) - 14.5, color=INK2, lw=0.8, ls="--")
ax.text(0.01, len(order) - 14.3, "classes with < 500 training images below this line",
        fontsize=10, color=INK2, va="bottom")
ax.grid(axis="y", visible=False)
ax.set_title("Per-class test F1 (sorted by training images, shown in brackets)")
ax.legend(loc="lower right", frameon=False)
save(fig, "02_per_class_f1_dumbbell.png")

# 3. F1 vs training images (log x), ResNet-50 ----------------------------------------
fig, ax = plt.subplots(figsize=(9, 5.5))
xs = [counts[c] for c in order]
ys = [pr[c] for c in order]
ax.scatter(xs, ys, s=60, color=C_RES, edgecolor=SURF, linewidth=2, zorder=3)
nudge = {"BLA": (6, 6), "PMO": (6, -14), "ART": (-30, 6), "LYT": (-6, -16), "NGS": (6, 6),
         "EBO": (6, 4), "HAC": (6, 6), "BAS": (6, -14), "MYB": (6, -14), "NGB": (6, 6)}
for c, x, y in zip(order, xs, ys):
    ax.annotate(c, (x, y), xytext=nudge.get(c, (6, 4)), textcoords="offset points", fontsize=9.5, color=INK2)
ax.set_xscale("log")
ax.set_ylim(-0.05, 1.05)
ax.set_xlabel("Training images in class (log scale)")
ax.set_ylabel("ResNet-50 test F1")
ax.set_title("More training images, higher F1: the rare classes are the weak spot")
save(fig, "03_f1_vs_training_size.png")

# 4. ResNet-50 one-change study: delta vs reference, with noise band ------------------
tests = read_csv(ROOT / "results/resnet50_tests.csv")
rows = [(f"T{t['test']}: {t['change']}", float(t["delta_vs_test1"]))
        for t in tests if t["test"] not in ("1", "15", "25", "26")]  # 1 = reference, 15 = 20 classes, 25/26 = seed reruns
rows.sort(key=lambda r: r[1])
LO = -0.07
fig, ax = plt.subplots(figsize=(10, 9))
ax.axvspan(-0.01, 0.01, color="#efeeea", zorder=0)
ax.text(0.019, -0.9, "shaded: ± 0.01 noise band (seed-to-seed spread)", ha="right", va="top",
        fontsize=9.5, color=INK2)
for y, (lab, d) in enumerate(rows):
    shown = max(d, LO)
    col = C_RES if d > 0.005 else ("#b4b2a9" if d > -0.01 else C_BASE)
    ax.barh(y, shown, height=0.68, color=col)
    if d < LO:
        ax.text(LO + 0.002, y, f"{d:+.3f} (off scale)", va="center", fontsize=9.5, color=SURF, weight="bold")
    else:
        ax.text(shown + (0.001 if shown >= 0 else -0.001), y, f"{d:+.3f}", va="center",
                ha="left" if shown >= 0 else "right", fontsize=9.5, color=INK2)
ax.set_yticks(range(len(rows)), [r[0][:52] for r in rows], fontsize=9.5)
ax.set_xlim(LO, 0.02)
ax.set_ylim(-1.6, len(rows) - 0.4)
ax.axvline(0, color=INK2, lw=1)
ax.set_xlabel("Change in validation macro-F1 vs. reference run (0.730)")
ax.grid(axis="y", visible=False)
ax.set_title("ResNet-50: what each single change did")
save(fig, "04_resnet50_ablation_deltas.png")

# 5. Learning-rate sweep ---------------------------------------------------------------
lr_tests = {"17": 1e-4, "1": 3e-4, "18": 1e-3, "19": 3e-3, "20": 1e-2}
by = {t["test"]: t for t in tests}
xs = list(lr_tests.values())
ys = [float(by[k]["val_macro_f1"]) for k in lr_tests]
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(xs, ys, color=C_RES, lw=2, marker="o", ms=9, mec=SURF, mew=2)
for x, y, k in zip(xs, ys, lr_tests):
    ax.annotate(f"{y:.3f}", (x, y), xytext=(14, -14) if k == "17" else (0, 10), textcoords="offset points", ha="center", fontsize=10.5)
ax.set_xscale("log")
ax.set_xticks(xs, ["1e-4", "3e-4\n(reference)", "1e-3", "3e-3\n(chosen)", "1e-2"])
ax.minorticks_off()
ax.set_ylim(0.69, 0.745)
ax.set_xlabel("Head learning rate (backbone = 0.1×)")
ax.set_ylabel("Validation macro-F1")
ax.set_title("Learning-rate sweep: 3e-3 is the sweet spot")
save(fig, "05_learning_rate_sweep.png")

# 6. Validation macro-F1 per epoch, both final models ---------------------------------
hr = read_csv(RESNET / "history.csv")
hb = read_csv(BASE / "history.csv")
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot([int(r["epoch"]) for r in hb], [float(r["val_macro_f1"]) for r in hb], color=C_BASE, lw=2,
        marker="o", ms=5, label="Baseline CNN (30 epochs)")
ax.plot([int(r["epoch"]) for r in hr], [float(r["val_macro_f1"]) for r in hr], color=C_RES, lw=2,
        marker="o", ms=5, label="ResNet-50 (12 epochs)")
ax.set_ylim(0, 0.8)
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation macro-F1")
ax.set_title("ResNet-50 beats the baseline's best score by epoch 5")
ax.legend(loc="lower right", frameon=False)
save(fig, "06_val_macro_f1_curves.png")

# 7. Top off-diagonal confusions on the test set (ResNet-50) ---------------------------
cm, names = res_test["confusion_matrix"], res_test["class_names"]
pairs = sorted(((cm[i][j], f"{names[i]} → {names[j]}") for i in range(len(names))
                for j in range(len(names)) if i != j), reverse=True)[:10][::-1]
fig, ax = plt.subplots(figsize=(8, 5.2))
ax.barh(range(len(pairs)), [p[0] for p in pairs], height=0.68, color=C_RES)
for y, (n, _) in enumerate(pairs):
    ax.text(n + 2, y, str(n), va="center", fontsize=10.5, color=INK2)
ax.set_yticks(range(len(pairs)), [p[1] for p in pairs])
ax.set_xlabel("Test images (true → predicted)")
ax.grid(axis="y", visible=False)
ax.set_title("Top 10 test mistakes: neighbouring cell stages")
save(fig, "07_top_confusions.png")

# Copy the plots training already produced ------------------------------------------
for src, dst in [
    (ROOT / "class_distribution.png", "08_class_distribution.png"),
    (RESNET / "eval_test/confusion_matrix.png", "09_confusion_matrix_resnet50_test.png"),
    (BASE / "eval_test/confusion_matrix.png", "10_confusion_matrix_baseline_test.png"),
    (RESNET / "curves.png", "11_training_curves_resnet50.png"),
    (BASE / "curves.png", "12_training_curves_baseline.png"),
]:
    shutil.copyfile(src, OUT / dst)
    print("copied", dst)
