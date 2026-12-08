#!/usr/bin/env python3
"""
Compare QDA, LDA and SVM for predicting aircraft CATEGORY (or type) from KCOS flights.
ONE ROW PER FLIGHT: every flight is summarised into a single feature vector
(flight_features.py) and labelled with its aircraft category.

    pip install -r requirements.txt
    python compare_models.py                       # train.csv / test.csv next to this script
    python compare_models.py --target type         # predict ICAO type instead of category
    python compare_models.py --cv-folds 0          # hold-out only (skip cross-validation)
    python compare_models.py --train a.csv --test b.csv --out-dir results

Two evaluations use the SAME partitions for all three models:
  1. Hold-out  - fit on train.csv, score on test.csv (split by aircraft by cos_departures.py).
  2. Grouped cross-validation - train + test pooled, split into --cv-folds folds BY
     AIRCRAFT (never the same aircraft on both sides), stratified by class. Every flight is
     scored once as a test flight, which gives far more test flights than the hold-out.

Reported per model: accuracy, balanced accuracy (mean per-class recall), macro-F1, and a
bootstrap 95% confidence interval for accuracy over flights. Since one row is one flight,
the number of rows IS the effective sample size - check the "flights" column and the CI.
Per-class recall goes to per_class_results.csv; the pooled flight table to flights.csv.

Model notes: missing feature values are filled with the training median; features are
standardised (both fitted on training data only). QDA = one shrunk covariance per class
(see qda_aircraft.ShrunkQDA); LDA = one covariance shared by all classes; SVM = RBF kernel.
"""
import argparse
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from flight_features import select_classes
from qda_aircraft import FEATURES, ShrunkQDA, load

MODEL_NAMES = ["QDA", "LDA", "SVM"]


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def make_models(reg=0.5, svm_c=1.0):
    """name -> unfitted estimator (imputer + scaler + classifier)."""
    def pipe(clf):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)
    return {"QDA": pipe(ShrunkQDA(reg)),
            "LDA": pipe(LinearDiscriminantAnalysis()),
            "SVM": pipe(SVC(kernel="rbf", C=svm_c, gamma="scale"))}


def fit_predict(est, X_tr, y_tr, X_te):
    model = clone(est)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_tr, y_tr)
        return model.predict(X_te)


# --------------------------------------------------------------------------- #
# Metrics (one row = one flight)
# --------------------------------------------------------------------------- #
def bootstrap_ci(correct, n_boot=2000, seed=0):
    """95% CI of the mean of a 0/1 vector, resampling flights with replacement."""
    rng = np.random.RandomState(seed)
    means = [rng.choice(correct, len(correct)).mean() for _ in range(n_boot)]
    return np.percentile(means, [2.5, 97.5])


def score(y_true, y_pred):
    correct = (y_true == y_pred).astype(float)
    lo, hi = bootstrap_ci(correct)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {"flights": len(y_true),
                "acc": float(correct.mean()),
                "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
                "macro_f1": float(f1_score(y_true, y_pred, labels=sorted(set(y_true)),
                                           average="macro", zero_division=0)),
                "acc_ci_lo": float(lo), "acc_ci_hi": float(hi)}


def per_class_table(classes, y_true, preds):
    rows = []
    for k in sorted(set(y_true)):
        mask = y_true == k
        row = {"class": classes[k], "flights": int(mask.sum())}
        for m in preds:
            row[f"{m}_recall"] = float((preds[m][mask] == k).mean())
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Evaluations
# --------------------------------------------------------------------------- #
def run_holdout(train, test, enc, args, models):
    X_tr, y_tr = train[args.features].to_numpy(), enc.transform(train[args.target])
    X_te, y_te = test[args.features].to_numpy(), enc.transform(test[args.target])
    out, preds = {}, {}
    for name, est in models.items():
        t0 = time.time()
        preds[name] = fit_predict(est, X_tr, y_tr, X_te)
        out[name] = score(y_te, preds[name])
        out[name]["seconds"] = round(time.time() - t0, 2)
    return y_te, preds, out


def run_cv(df, enc, args, models):
    X, y = df[args.features].to_numpy(), enc.transform(df[args.target])
    folds = StratifiedGroupKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # warns when a class has < n_splits aircraft
        splits = list(folds.split(X, y, df["icao"].to_numpy()))
    preds = {m: np.full(len(y), -1) for m in models}
    secs = {m: 0.0 for m in models}
    for f, (tr, te) in enumerate(splits, 1):
        print(f"  fold {f}/{len(splits)}: {len(tr)} train / {len(te)} test flights", flush=True)
        for name, est in models.items():
            s = time.time()
            preds[name][te] = fit_predict(est, X[tr], y[tr], X[te])
            secs[name] += time.time() - s
    out = {}
    for name in models:
        out[name] = score(y, preds[name])
        out[name]["seconds"] = round(secs[name], 2)
    return y, preds, out


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def print_summary(title, out):
    n = next(iter(out.values()))["flights"]
    print(f"\n{title}: {n} test flights")
    print(f"  {'model':<5} {'accuracy':>9} {'balanced acc':>13} {'macro F1':>9}  "
          f"{'95% CI (flights)':<17} {'time':>6}")
    for m, r in out.items():
        print(f"  {m:<5} {r['acc']:>9.1%} {r['balanced_acc']:>13.1%} {r['macro_f1']:>9.2f}  "
              f"[{r['acc_ci_lo']:.0%}, {r['acc_ci_hi']:.0%}]{'':<6} {r['seconds']:>5.1f}s")


def print_per_class(table):
    names = [c[:-len("_recall")] for c in table.columns if c.endswith("_recall")]
    print("  per-class recall (correct flights / flights of that class):")
    print(f"  {'class':<16} {'flights':>7} | " + " ".join(f"{m:>5}" for m in names))
    for _, r in table.iterrows():
        print(f"  {r['class']:<16} {int(r['flights']):>7} | "
              + " ".join(f"{r[f'{m}_recall']:>5.0%}" for m in names))


def draw_cm(ax, classes, y_true, y_pred, title, target):
    rows = sorted(set(y_true))
    cols = sorted(set(y_true) | set(y_pred))
    cm = np.zeros((len(rows), len(cols)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[rows.index(t), cols.index(p)] += 1
    norm = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), [classes[c] for c in cols], rotation=60, ha="right")
    ax.set_yticks(range(len(rows)), [f"{classes[r]} (n={cm[i].sum()})" for i, r in enumerate(rows)])
    for i in range(len(rows)):
        for j in range(len(cols)):
            if cm[i, j]:
                ax.text(j, i, f"{norm[i, j]:.0%}\n({cm[i, j]})", ha="center", va="center",
                        fontsize=8, color="white" if norm[i, j] > 0.5 else "black")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(f"Predicted {target}")
    ax.set_ylabel(f"True {target} (flights)")


def make_figures(results, class_lists, target, out_dir, show):
    modes = list(results)
    names = list(next(iter(results.values()))[2])
    n = len(names)
    fig, axes = plt.subplots(len(modes), n, figsize=(6.3 * n, 5.8 * len(modes)), squeeze=False)
    for i, mode in enumerate(modes):
        y, preds, out = results[mode]
        for j, m in enumerate(names):
            draw_cm(axes[i, j], class_lists[mode], y, preds[m],
                    f"{mode} - {m}\naccuracy {out[m]['acc']:.0%} ({out[m]['flights']} flights)", target)
    fig.tight_layout()
    fig.savefig(out_dir / "compare_confusion.png", dpi=120)

    fig2, axes2 = plt.subplots(len(modes), 2, figsize=(15, 5.4 * len(modes)), squeeze=False)
    metrics = [("acc", "accuracy"), ("balanced_acc", "balanced acc"), ("macro_f1", "macro F1")]
    for i, mode in enumerate(modes):
        y, preds, out = results[mode]
        ax, w = axes2[i, 0], 0.75 / n
        for k, m in enumerate(names):
            off = (k - (n - 1) / 2) * w
            ax.bar(np.arange(len(metrics)) + off, [out[m][key] for key, _ in metrics], w, label=m)
            ax.plot([off, off], [out[m]["acc_ci_lo"], out[m]["acc_ci_hi"]], color="k", lw=1.5)
        ax.set_xticks(range(len(metrics)), [name for _, name in metrics])
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{mode}: {out[names[0]]['flights']} test flights "
                     f"(black line = 95% CI of accuracy)", fontsize=10)
        ax.legend()

        ax = axes2[i, 1]
        table = per_class_table(class_lists[mode], y, preds)
        mat = table[[f"{m}_recall" for m in names]].to_numpy()
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(n), names)
        ax.set_yticks(range(len(table)), [f"{r['class']} ({int(r['flights'])} fl)"
                                          for _, r in table.iterrows()])
        for a in range(mat.shape[0]):
            for b in range(mat.shape[1]):
                ax.text(b, a, f"{mat[a, b]:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if mat[a, b] > 0.5 else "black")
        ax.set_title(f"{mode}: per-class recall; fl = test flights of that class", fontsize=10)
    fig2.tight_layout()
    fig2.savefig(out_dir / "compare_metrics.png", dpi=120)
    if show:
        plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="train.csv")
    ap.add_argument("--test", default="test.csv")
    ap.add_argument("--target", default="category", choices=["category", "type"],
                    help="what to predict: aircraft category (default) or ICAO type code")
    ap.add_argument("--features", nargs="+", default=FEATURES, choices=FEATURES)
    ap.add_argument("--min-flights", type=int, default=3,
                    help="drop classes with fewer flights than this (in the data being fitted)")
    ap.add_argument("--reg", type=float, default=0.5, help="QDA covariance shrinkage (0-1)")
    ap.add_argument("--svm-c", type=float, default=1.0)
    ap.add_argument("--cv-folds", type=int, default=5, help="0 disables cross-validation")
    ap.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    ap.add_argument("--days", nargs="+", metavar="YYYY-MM-DD",
                    help="use only these days (needs the 'day' column cos_departures.py writes)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="compare_out")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train, test = load(args.train), load(args.test)
    if args.days:
        have = sorted(set(train["day"]) | set(test["day"]))
        missing = sorted(set(args.days) - set(have))
        if missing:
            avail = have if have != [""] else "none - this CSV has no 'day' column"
            raise SystemExit(f"Day(s) not found in the data: {missing}\nDays available: {avail}")
        train, test = train[train["day"].isin(args.days)], test[test["day"].isin(args.days)]
    print(f"Flights: {len(train)} train, {len(test)} test  (target = {args.target})")

    models = {k: v for k, v in make_models(args.reg, args.svm_c).items() if k in args.models}
    overlap = set(train["icao"]) & set(test["icao"])
    if overlap:
        print(f"WARNING: {len(overlap)} aircraft appear in both train and test "
              f"(results will be optimistic): {sorted(overlap)[:5]} ...")

    results, tables, class_lists = {}, {}, {}

    # ---- 1. hold-out ---------------------------------------------------- #
    keep = select_classes(train, args.target, args.min_flights)
    test_k = test[test[args.target].isin(keep)]
    print(f"Hold-out classes ({len(keep)}): {', '.join(keep)}")
    print(f"Test flights dropped (class not modelled): {len(test) - len(test_k)} "
          f"({', '.join(sorted(set(test[args.target]) - set(keep))) or 'none'})")
    enc = LabelEncoder().fit(keep)
    y, preds, out = run_holdout(train[train[args.target].isin(keep)], test_k, enc, args, models)
    results["Hold-out"], class_lists["Hold-out"] = (y, preds, out), enc.classes_
    print_summary("Hold-out (train.csv -> test.csv)", out)
    tables["Hold-out"] = per_class_table(enc.classes_, y, preds)
    print_per_class(tables["Hold-out"])

    # ---- 2. grouped cross-validation over train + test pooled ---------- #
    pooled = pd.concat([train, test], ignore_index=True)
    pooled.to_csv(out_dir / "flights.csv", index=False)
    if args.cv_folds >= 2:
        keep_cv = select_classes(pooled, args.target, args.min_flights)
        enc_cv = LabelEncoder().fit(keep_cv)
        pooled = pooled[pooled[args.target].isin(keep_cv)].reset_index(drop=True)
        print(f"\nCV classes ({len(keep_cv)}): {', '.join(keep_cv)}")
        y, preds, out = run_cv(pooled, enc_cv, args, models)
        label = f"{args.cv_folds}-fold grouped CV"
        results[label], class_lists[label] = (y, preds, out), enc_cv.classes_
        print_summary(f"{label} (train + test pooled, split by aircraft)", out)
        tables[label] = per_class_table(enc_cv.classes_, y, preds)
        print_per_class(tables[label])

    # ---- save ----------------------------------------------------------- #
    rows = [{"evaluation": mode, "model": m, **r}
            for mode, (_, _, out) in results.items() for m, r in out.items()]
    pd.DataFrame(rows).to_csv(out_dir / "model_comparison.csv", index=False)
    pd.concat([t.assign(evaluation=k) for k, t in tables.items()]).to_csv(
        out_dir / "per_class_results.csv", index=False)
    make_figures(results, class_lists, args.target, out_dir, not args.no_show)
    print(f"\nSaved to {out_dir}/: flights.csv, model_comparison.csv, per_class_results.csv, "
          f"compare_confusion.png, compare_metrics.png")
    print("Caution: the hold-out has few flights; read accuracy with its CI, "
          "not as a precise estimate.")


if __name__ == "__main__":
    main()
