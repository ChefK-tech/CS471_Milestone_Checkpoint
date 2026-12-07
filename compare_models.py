#!/usr/bin/env python3
"""
Compare QDA, LDA and SVM for predicting aircraft type from KCOS departure tracks.

    pip install -r requirements.txt
    python compare_models.py                       # train.csv / test.csv next to this script
    python compare_models.py --cv-folds 0          # hold-out only (skip cross-validation)
    python compare_models.py --train a.csv --test b.csv --out-dir results

Two evaluations are run with the SAME partitions for all three models:

  1. Hold-out  - fit on train.csv, score on test.csv (the split made by
                 cos_departures.py, by aircraft).
  2. Grouped cross-validation - train.csv + test.csv are pooled and split into
                 --cv-folds folds BY AIRCRAFT (no aircraft is ever in both the
                 training and test side of a fold). Every flight is scored once
                 as a test flight, so this uses far more test flights than the
                 hold-out and gives a steadier estimate.

Reported per model: per-point accuracy, balanced accuracy (mean per-type
recall), macro-F1, and per-FLIGHT accuracy (majority vote of a flight's point
predictions) with a bootstrap 95% confidence interval over flights. Per-type
results are written to per_type_results.csv.

How to read the numbers
-----------------------
Accuracy over points looks impressive because a flight contributes thousands of
nearly identical points, but the effective sample size is the number of FLIGHTS.
Always check the "flights" column and the confidence interval; with ~10 test
flights the interval is very wide and results are preliminary.

Model notes
-----------
* All models are fitted on standardised features (scaler fitted on training data only).
* QDA: one covariance matrix per class (reg_param shrinks toward identity).
* LDA: one covariance matrix shared by all classes (linear boundaries).
* SVM: RBF kernel. Kernel SVMs scale poorly with rows (this is almost always why a
  run on lots of data is slow: prediction cost grows with the number of test points;
  use --quick, --thin 5 or --models QDA LDA to speed things up), so the SVM is trained on
  at most --svm-per-class randomly chosen points per type (QDA and LDA use all
  training points). This also partly balances the classes for the SVM.
"""
import argparse
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from qda_aircraft import FEATURES, FLIGHT, load

MODEL_NAMES = ["QDA", "LDA", "SVM"]


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def make_models(reg=0.1, svm_c=1.0, svm_per_class=2000):
    """name -> (unfitted estimator, max training rows per class or None)."""
    return {
        "QDA": (make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis(reg_param=reg)), None),
        "LDA": (make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()), None),
        "SVM": (make_pipeline(StandardScaler(), SVC(kernel="rbf", C=svm_c, gamma="scale")),
                svm_per_class),
    }


def cap_per_class(y, cap, rng):
    """Row indices keeping at most `cap` randomly chosen rows of each class."""
    if cap is None:
        return np.arange(len(y))
    keep = []
    for k in np.unique(y):
        idx = np.flatnonzero(y == k)
        keep.append(idx if len(idx) <= cap else rng.choice(idx, cap, replace=False))
    return np.sort(np.concatenate(keep))


def fit_predict(est, cap, X_tr, y_tr, X_te, rng, label=""):
    idx = cap_per_class(y_tr, cap, rng)
    if label:
        print(f"    {label}: fitting on {len(idx):,} rows, predicting {len(X_te):,} points ...",
              flush=True)
    model = clone(est)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # QDA "variables are collinear" etc.
        model.fit(X_tr[idx], y_tr[idx])
        return model.predict(X_te)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def flight_votes(flights, y_true, y_pred):
    """Majority vote of point predictions within each flight."""
    df = pd.DataFrame({"flight": flights, "true": y_true, "pred": y_pred})
    voted = df.groupby("flight")["pred"].agg(lambda s: np.bincount(s).argmax())
    truth = df.groupby("flight")["true"].first()
    return pd.DataFrame({"true": truth, "pred": voted})


def bootstrap_ci(correct, n_boot=2000, seed=0):
    """95% CI of the mean of a 0/1 vector, resampling FLIGHTS with replacement."""
    rng = np.random.RandomState(seed)
    means = [rng.choice(correct, len(correct)).mean() for _ in range(n_boot)]
    return np.percentile(means, [2.5, 97.5])


def score(y_true, y_pred, flights):
    labels = sorted(set(y_true))
    fv = flight_votes(flights, y_true, y_pred)
    correct = (fv["true"] == fv["pred"]).to_numpy().astype(float)
    lo, hi = bootstrap_ci(correct)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = {
            "points": len(y_true),
            "flights": len(fv),
            "point_acc": float((y_true == y_pred).mean()),
            "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                       zero_division=0)),
            "flight_acc": float(correct.mean()),
            "flight_ci_lo": float(lo),
            "flight_ci_hi": float(hi),
        }
    return res, fv


def per_type_table(types, y_true, preds, fvs):
    """One row per aircraft type present in the evaluation."""
    rows = []
    for k in sorted(set(y_true)):
        mask = y_true == k
        row = {"type": types[k], "points": int(mask.sum()),
               "flights": int((next(iter(fvs.values()))["true"] == k).sum())}
        for m in preds:
            row[f"{m}_point_recall"] = float((preds[m][mask] == k).mean())
            sel = fvs[m]["true"] == k
            row[f"{m}_flight_recall"] = float((fvs[m]["pred"][sel] == k).mean())
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Evaluations
# --------------------------------------------------------------------------- #
def thin_mask(df, n):
    """True for every n-th point within each flight (n=1 keeps everything)."""
    return (df.groupby(FLIGHT, sort=False).cumcount() % n == 0).to_numpy()


def make_flight_id(df):
    return df[FLIGHT].astype(str).agg("|".join, axis=1).to_numpy()


def select_types(df, min_points, min_flights):
    counts = df["type"].value_counts()
    flights = df.drop_duplicates(FLIGHT)["type"].value_counts()
    ok = counts[(counts >= min_points) & (flights.reindex(counts.index).fillna(0) >= min_flights)]
    return sorted(ok.index)


def run_holdout(train, test, enc, args, models):
    X_tr, y_tr = train[args.features].to_numpy(), enc.transform(train["type"])
    test = test[thin_mask(test, args.thin)]
    X_te, y_te = test[args.features].to_numpy(), enc.transform(test["type"])
    flights = make_flight_id(test)
    out, preds, fvs = {}, {}, {}
    for name, (est, cap) in models.items():
        t0 = time.time()
        preds[name] = fit_predict(est, cap, X_tr, y_tr, X_te, np.random.RandomState(args.seed),
                                  label=name)
        out[name], fvs[name] = score(y_te, preds[name], flights)
        out[name]["seconds"] = round(time.time() - t0, 1)
    return y_te, preds, out, fvs


def run_cv(df, enc, args, models):
    X, y = df[args.features].to_numpy(), enc.transform(df["type"])
    groups, flights = df["icao"].to_numpy(), make_flight_id(df)
    keep_pt = thin_mask(df, args.thin)           # only these test points are predicted/scored
    folds = StratifiedGroupKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
    preds = {m: np.full(len(y), -1) for m in models}
    scored = np.zeros(len(y), dtype=bool)
    t0 = {m: 0.0 for m in models}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # warns when a type has < n_splits aircraft
        splits = list(folds.split(X, y, groups))
    start = time.time()
    for f, (tr, te) in enumerate(splits, 1):
        te = te[keep_pt[te]]
        scored[te] = True
        print(f"  fold {f}/{len(splits)}  ({(time.time() - start) / 60:.1f} min elapsed)", flush=True)
        for name, (est, cap) in models.items():
            s = time.time()
            preds[name][te] = fit_predict(est, cap, X[tr], y[tr], X[te],
                                          np.random.RandomState(args.seed + f), label=name)
            t0[name] += time.time() - s
    out, fvs, preds_s = {}, {}, {}
    for name in models:
        preds_s[name] = preds[name][scored]
        out[name], fvs[name] = score(y[scored], preds_s[name], flights[scored])
        out[name]["seconds"] = round(t0[name], 1)
    return y[scored], preds_s, out, fvs


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def print_summary(title, out):
    first = next(iter(out.values()))
    print(f"\n{title}: {first['points']:,} test points, {first['flights']} flights")
    print(f"  {'model':<5} {'point acc':>10} {'balanced acc':>13} {'macro F1':>9} "
          f"{'flight acc':>11}  {'95% CI (flights)':<17} {'time':>6}")
    for m, r in out.items():
        print(f"  {m:<5} {r['point_acc']:>10.1%} {r['balanced_acc']:>13.1%} {r['macro_f1']:>9.2f} "
              f"{r['flight_acc']:>11.1%}  [{r['flight_ci_lo']:.0%}, {r['flight_ci_hi']:.0%}]"
              f"{'':<6} {r['seconds']:>5.1f}s")


def print_per_type(table):
    names = [c[:-len("_flight_recall")] for c in table.columns if c.endswith("_flight_recall")]
    print("  per-type recall by flight (correct flights / flights) and by point:")
    print(f"  {'type':<6} {'flights':>7} {'points':>7} | "
          + " | ".join(f"{m} flight  point" for m in names))
    for _, r in table.iterrows():
        cells = " | ".join(f"{r[f'{m}_flight_recall']:>10.0%} {r[f'{m}_point_recall']:>6.0%}"
                           for m in names)
        print(f"  {r['type']:<6} {int(r['flights']):>7} {int(r['points']):>7} | {cells}")


def draw_cm(ax, types, y_true, y_pred, title):
    rows = sorted(set(y_true))
    cols = sorted(set(y_true) | set(y_pred))
    cm = np.zeros((len(rows), len(cols)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[rows.index(t), cols.index(p)] += 1
    norm = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), [types[c] for c in cols], rotation=60)
    ax.set_yticks(range(len(rows)), [f"{types[r]} (n={cm[i].sum():,})" for i, r in enumerate(rows)])
    for i in range(len(rows)):
        for j in range(len(cols)):
            if cm[i, j]:
                ax.text(j, i, f"{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Predicted type")
    ax.set_ylabel("True type (test points)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="train.csv")
    ap.add_argument("--test", default="test.csv")
    ap.add_argument("--features", nargs="+", default=FEATURES, choices=FEATURES)
    ap.add_argument("--min-points", type=int, default=300)
    ap.add_argument("--min-flights", type=int, default=3,
                    help="drop types with fewer flights than this (in the data being fitted)")
    ap.add_argument("--reg", type=float, default=0.1, help="QDA reg_param")
    ap.add_argument("--svm-c", type=float, default=1.0)
    ap.add_argument("--svm-per-class", type=int, default=2000,
                    help="max training points per type for the SVM (speed)")
    ap.add_argument("--cv-folds", type=int, default=5, help="0 disables cross-validation")
    ap.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES,
                    help="which models to run (e.g. --models QDA LDA skips the slow SVM)")
    ap.add_argument("--thin", type=int, default=1,
                    help="score only every Nth test point of each flight (same points for every "
                         "model). Speeds up SVM prediction ~Nx; flight accuracy barely changes")
    ap.add_argument("--days", nargs="+", metavar="YYYY-MM-DD",
                    help="use only these days from the CSVs (needs the 'day' column that "
                         "cos_departures.py writes); aircraft stay on the same side of the split")
    ap.add_argument("--quick", action="store_true",
                    help="fast preset for testing: --thin 10, --svm-per-class 500, at most 3 CV folds")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="compare_out")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.thin = max(args.thin, 10)
        args.svm_per_class = min(args.svm_per_class, 500)
        if args.cv_folds > 3:
            args.cv_folds = 3
        print(f"Quick mode: scoring every {args.thin}th test point, SVM limited to "
              f"{args.svm_per_class} points/type, {args.cv_folds}-fold CV")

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
        print(f"Using days {', '.join(args.days)}: "
              f"{train.drop_duplicates(FLIGHT).shape[0]} train flights, "
              f"{test.drop_duplicates(FLIGHT).shape[0]} test flights")

    models = {k: v for k, v in make_models(args.reg, args.svm_c, args.svm_per_class).items()
              if k in args.models}

    # leakage guard: no aircraft may appear in both files
    overlap = set(train["icao"]) & set(test["icao"])
    if overlap:
        print(f"WARNING: {len(overlap)} aircraft appear in both train and test "
              f"(results will be optimistic): {sorted(overlap)[:5]} ...")

    results, tables, rows = {}, {}, []

    # ---- 1. hold-out ---------------------------------------------------- #
    keep = select_types(train, args.min_points, args.min_flights)
    test_k = test[test["type"].isin(keep)]
    print(f"Hold-out types ({len(keep)}): {', '.join(keep)}")
    print(f"Test points dropped (type not modelled): {len(test) - len(test_k):,} "
          f"({', '.join(sorted(set(test['type']) - set(keep))) or 'none'})")
    enc = LabelEncoder().fit(keep)
    y, preds, out, fvs = run_holdout(train[train["type"].isin(keep)], test_k, enc, args, models)
    results["Hold-out"] = (y, preds, out, fvs)
    print_summary("Hold-out (train.csv -> test.csv)", out)
    tables["Hold-out"] = per_type_table(enc.classes_, y, preds, fvs)
    print_per_type(tables["Hold-out"])

    # ---- 2. grouped cross-validation over train + test pooled ---------- #
    if args.cv_folds >= 2:
        pooled = pd.concat([train, test], ignore_index=True)
        keep_cv = select_types(pooled, args.min_points, args.min_flights)
        enc_cv = LabelEncoder().fit(keep_cv)
        pooled = pooled[pooled["type"].isin(keep_cv)].reset_index(drop=True)
        print(f"\nCV types ({len(keep_cv)}): {', '.join(keep_cv)}")
        y, preds, out, fvs = run_cv(pooled, enc_cv, args, models)
        results[f"{args.cv_folds}-fold grouped CV"] = (y, preds, out, fvs)
        print_summary(f"{args.cv_folds}-fold grouped CV (train + test pooled, split by aircraft)", out)
        tables["CV"] = per_type_table(enc_cv.classes_, y, preds, fvs)
        print_per_type(tables["CV"])
        types_cv = enc_cv.classes_
    else:
        types_cv = None

    # ---- save ----------------------------------------------------------- #
    for mode, (_, _, out, _) in results.items():
        for m, r in out.items():
            rows.append({"evaluation": mode, "model": m, **r})
    pd.DataFrame(rows).to_csv(out_dir / "model_comparison.csv", index=False)
    pd.concat([t.assign(evaluation=k) for k, t in tables.items()]).to_csv(
        out_dir / "per_type_results.csv", index=False)

    # each evaluation mode has its own list of modelled types
    type_lists = {"Hold-out": enc.classes_}
    if types_cv is not None:
        type_lists[list(results)[-1]] = types_cv
    make_figures(results, type_lists, out_dir, not args.no_show)
    print(f"\nSaved to {out_dir}/: model_comparison.csv, per_type_results.csv, "
          f"compare_confusion.png, compare_metrics.png")
    print("Caution: the hold-out has few flights; read flight accuracy with its CI, "
          "not as a precise estimate.")


def make_figures(results, type_lists, out_dir, show):
    """Confusion matrices (rows = evaluation, cols = model) and metric/per-type panels."""
    modes = list(results)
    names = list(next(iter(results.values()))[2])          # models actually run
    n = len(names)
    fig, axes = plt.subplots(len(modes), n, figsize=(6.3 * n, 5.6 * len(modes)), squeeze=False)
    for i, mode in enumerate(modes):
        y, preds, out, _ = results[mode]
        for j, m in enumerate(names):
            draw_cm(axes[i, j], type_lists[mode], y, preds[m],
                    f"{mode} - {m}\npoint acc {out[m]['point_acc']:.1%}, "
                    f"flight acc {out[m]['flight_acc']:.0%} ({out[m]['flights']} flights)")
    fig.tight_layout()
    fig.savefig(out_dir / "compare_confusion.png", dpi=120)

    fig2, axes2 = plt.subplots(len(modes), 2, figsize=(15, 5.4 * len(modes)), squeeze=False)
    metrics = [("point_acc", "point acc"), ("balanced_acc", "balanced acc"),
               ("macro_f1", "macro F1"), ("flight_acc", "flight acc")]
    for i, mode in enumerate(modes):
        y, preds, out, fvs = results[mode]
        ax = axes2[i, 0]
        w = 0.75 / n
        for k, m in enumerate(names):
            off = (k - (n - 1) / 2) * w
            ax.bar(np.arange(len(metrics)) + off, [out[m][key] for key, _ in metrics], w, label=m)
            x = len(metrics) - 1 + off
            ax.plot([x, x], [out[m]["flight_ci_lo"], out[m]["flight_ci_hi"]], color="k", lw=1.5)
        ax.set_xticks(range(len(metrics)), [name for _, name in metrics])
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{mode}: {out[names[0]]['flights']} test flights "
                     f"(black line = 95% CI over flights)", fontsize=10)
        ax.legend()

        ax = axes2[i, 1]
        table = per_type_table(type_lists[mode], y, preds, fvs)
        mat = table[[f"{m}_point_recall" for m in names]].to_numpy()
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(n), names)
        ax.set_yticks(range(len(table)), [f"{r['type']} ({int(r['flights'])} fl)"
                                          for _, r in table.iterrows()])
        for a_ in range(mat.shape[0]):
            for b_ in range(mat.shape[1]):
                ax.text(b_, a_, f"{mat[a_, b_]:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if mat[a_, b_] > 0.5 else "black")
        ax.set_title(f"{mode}: per-type recall (points); fl = test flights of that type",
                     fontsize=10)
    fig2.tight_layout()
    fig2.savefig(out_dir / "compare_metrics.png", dpi=120)
    if show:
        plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="train.csv")
    ap.add_argument("--test", default="test.csv")
    ap.add_argument("--features", nargs="+", default=FEATURES, choices=FEATURES)
    ap.add_argument("--min-points", type=int, default=300)
    ap.add_argument("--min-flights", type=int, default=3,
                    help="drop types with fewer flights than this (in the data being fitted)")
    ap.add_argument("--reg", type=float, default=0.1, help="QDA reg_param")
    ap.add_argument("--svm-c", type=float, default=1.0)
    ap.add_argument("--svm-per-class", type=int, default=2000,
                    help="max training points per type for the SVM (speed)")
    ap.add_argument("--cv-folds", type=int, default=5, help="0 disables cross-validation")
    ap.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES,
                    help="which models to run (e.g. --models QDA LDA skips the slow SVM)")
    ap.add_argument("--thin", type=int, default=1,
                    help="score only every Nth test point of each flight (same points for every "
                         "model). Speeds up SVM prediction ~Nx; flight accuracy barely changes")
    ap.add_argument("--days", nargs="+", metavar="YYYY-MM-DD",
                    help="use only these days from the CSVs (needs the 'day' column that "
                         "cos_departures.py writes); aircraft stay on the same side of the split")
    ap.add_argument("--quick", action="store_true",
                    help="fast preset for testing: --thin 10, --svm-per-class 500, at most 3 CV folds")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="compare_out")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.thin = max(args.thin, 10)
        args.svm_per_class = min(args.svm_per_class, 500)
        if args.cv_folds > 3:
            args.cv_folds = 3
        print(f"Quick mode: scoring every {args.thin}th test point, SVM limited to "
              f"{args.svm_per_class} points/type, {args.cv_folds}-fold CV")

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
        print(f"Using days {', '.join(args.days)}: "
              f"{train.drop_duplicates(FLIGHT).shape[0]} train flights, "
              f"{test.drop_duplicates(FLIGHT).shape[0]} test flights")

    models = {k: v for k, v in make_models(args.reg, args.svm_c, args.svm_per_class).items()
              if k in args.models}

    # leakage guard: no aircraft may appear in both files
    overlap = set(train["icao"]) & set(test["icao"])
    if overlap:
        print(f"WARNING: {len(overlap)} aircraft appear in both train and test "
              f"(results will be optimistic): {sorted(overlap)[:5]} ...")

    results, tables, rows = {}, {}, []

    # ---- 1. hold-out ---------------------------------------------------- #
    keep = select_types(train, args.min_points, args.min_flights)
    test_k = test[test["type"].isin(keep)]
    print(f"Hold-out types ({len(keep)}): {', '.join(keep)}")
    print(f"Test points dropped (type not modelled): {len(test) - len(test_k):,} "
          f"({', '.join(sorted(set(test['type']) - set(keep))) or 'none'})")
    enc = LabelEncoder().fit(keep)
    y, preds, out, fvs = run_holdout(train[train["type"].isin(keep)], test_k, enc, args, models)
    results["Hold-out"] = (y, preds, out, fvs)
    print_summary("Hold-out (train.csv -> test.csv)", out)
    tables["Hold-out"] = per_type_table(enc.classes_, y, preds, fvs)
    print_per_type(tables["Hold-out"])

    # ---- 2. grouped cross-validation over train + test pooled ---------- #
    if args.cv_folds >= 2:
        pooled = pd.concat([train, test], ignore_index=True)
        keep_cv = select_types(pooled, args.min_points, args.min_flights)
        enc_cv = LabelEncoder().fit(keep_cv)
        pooled = pooled[pooled["type"].isin(keep_cv)].reset_index(drop=True)
        print(f"\nCV types ({len(keep_cv)}): {', '.join(keep_cv)}")
        y, preds, out, fvs = run_cv(pooled, enc_cv, args, models)
        results[f"{args.cv_folds}-fold grouped CV"] = (y, preds, out, fvs)
        print_summary(f"{args.cv_folds}-fold grouped CV (train + test pooled, split by aircraft)", out)
        tables["CV"] = per_type_table(enc_cv.classes_, y, preds, fvs)
        print_per_type(tables["CV"])
        types_cv = enc_cv.classes_
    else:
        types_cv = None

    # ---- save ----------------------------------------------------------- #
    for mode, (_, _, out, _) in results.items():
        for m, r in out.items():
            rows.append({"evaluation": mode, "model": m, **r})
    pd.DataFrame(rows).to_csv(out_dir / "model_comparison.csv", index=False)
    pd.concat([t.assign(evaluation=k) for k, t in tables.items()]).to_csv(
        out_dir / "per_type_results.csv", index=False)

    # each evaluation mode has its own list of modelled types
    type_lists = {"Hold-out": enc.classes_}
    if types_cv is not None:
        type_lists[list(results)[-1]] = types_cv
    make_figures(results, type_lists, out_dir, not args.no_show)
    print(f"\nSaved to {out_dir}/: model_comparison.csv, per_type_results.csv, "
          f"compare_confusion.png, compare_metrics.png")
    print("Caution: the hold-out has few flights; read flight accuracy with its CI, "
          "not as a precise estimate.")


def make_figures(results, type_lists, out_dir, show):
    """Confusion matrices (rows = evaluation, cols = model) and metric/per-type panels."""
    modes = list(results)
    fig, axes = plt.subplots(len(modes), 3, figsize=(19, 5.6 * len(modes)), squeeze=False)
    for i, mode in enumerate(modes):
        y, preds, out, _ = results[mode]
        for j, m in enumerate(MODEL_NAMES):
            draw_cm(axes[i, j], type_lists[mode], y, preds[m],
                    f"{mode} - {m}\npoint acc {out[m]['point_acc']:.1%}, "
                    f"flight acc {out[m]['flight_acc']:.0%} ({out[m]['flights']} flights)")
    fig.tight_layout()
    fig.savefig(out_dir / "compare_confusion.png", dpi=120)

    fig2, axes2 = plt.subplots(len(modes), 2, figsize=(15, 5.4 * len(modes)), squeeze=False)
    metrics = [("point_acc", "point acc"), ("balanced_acc", "balanced acc"),
               ("macro_f1", "macro F1"), ("flight_acc", "flight acc")]
    for i, mode in enumerate(modes):
        y, preds, out, fvs = results[mode]
        ax = axes2[i, 0]
        w = 0.25
        for k, m in enumerate(MODEL_NAMES):
            ax.bar(np.arange(len(metrics)) + (k - 1) * w, [out[m][key] for key, _ in metrics],
                   w, label=m)
            x = len(metrics) - 1 + (k - 1) * w
            ax.plot([x, x], [out[m]["flight_ci_lo"], out[m]["flight_ci_hi"]], color="k", lw=1.5)
        ax.set_xticks(range(len(metrics)), [n for _, n in metrics])
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{mode}: {out['QDA']['flights']} test flights "
                     f"(black line = 95% CI over flights)", fontsize=10)
        ax.legend()

        ax = axes2[i, 1]
        table = per_type_table(type_lists[mode], y, preds, fvs)
        mat = table[[f"{m}_point_recall" for m in MODEL_NAMES]].to_numpy()
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(3), MODEL_NAMES)
        ax.set_yticks(range(len(table)), [f"{r['type']} ({int(r['flights'])} fl)"
                                          for _, r in table.iterrows()])
        for a in range(mat.shape[0]):
            for b in range(mat.shape[1]):
                ax.text(b, a, f"{mat[a, b]:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if mat[a, b] > 0.5 else "black")
        ax.set_title(f"{mode}: per-type recall (points); fl = test flights of that type",
                     fontsize=10)
    fig2.tight_layout()
    fig2.savefig(out_dir / "compare_metrics.png", dpi=120)
    if show:
        plt.show()


if __name__ == "__main__":
    main()
