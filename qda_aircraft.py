#!/usr/bin/env python3
"""
QDA aircraft classifier for the KCOS departure data - ONE ROW PER FLIGHT.

    pip install pandas numpy scikit-learn matplotlib
    python qda_aircraft.py                          # train.csv / test.csv in this folder
    python qda_aircraft.py --target type            # predict the ICAO type instead of the category
    python qda_aircraft.py --plot-x gs_max_kt --plot-y max_agl_ft

Each flight (icao, day, leg) is collapsed into a single feature vector (see
flight_features.py) and labelled with its aircraft CATEGORY (Airliner, Regional Jet,
Business Jet, Turboprop, Piston, ...). Produces one window / qda_results.png:
  1. The model: a 2-feature QDA's decision regions over the training flights.
  2. Accuracy: confusion matrix of the full-feature QDA on the TEST flights
     (rows = true class, columns = predicted class; cells show % of the row and count).

Notes
-----
* Train and test were split by aircraft, so no aircraft appears in both.
* A class needs several flights before QDA can estimate its covariance; classes with
  fewer than --min-flights training flights are dropped (and so are their test flights).
* Missing feature values (e.g. liftoff speed when a track starts airborne) are filled
  with the training median. reg_param shrinks each class covariance toward identity;
  with only a handful of flights per class it needs to be large (default 0.5).
"""
import argparse
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from flight_features import (FLIGHT, FLIGHT_FEATURES, add_features, flight_table,  # noqa: F401
                             haversine_km, select_classes)

KCOS = (38.80581, -104.70076)
FEATURES = FLIGHT_FEATURES


def find_csv(path):
    """Look in the current folder, then in the folder this script lives in."""
    p = Path(path)
    for cand in ([p] if p.is_absolute() else [Path.cwd() / p, Path(__file__).resolve().parent / p]):
        if cand.is_file():
            return cand
    sys.exit(f"Could not find '{path}'.\n"
             f"  Looked in: {Path.cwd()}\n"
             f"             {Path(__file__).resolve().parent}\n"
             "Put train.csv and test.csv next to this script, or pass full paths, e.g.\n"
             '  python qda_aircraft.py --train "C:\\path\\to\\train.csv" --test "C:\\path\\to\\test.csv"')


def load(path):
    """Read a per-point CSV and return the per-flight table (one row per flight)."""
    return flight_table(pd.read_csv(find_csv(path)))


class ShrunkQDA(ClassifierMixin, BaseEstimator):
    """QDA that works with FEW flights per class (even fewer than features).

    One Gaussian per class; each class covariance is shrunk toward the identity:
    cov_k = (1 - reg) * sample_cov_k + reg * I   (features are standardised first).
    scikit-learn's own QDA refuses to fit when a class has fewer samples than features;
    shrinkage keeps every covariance invertible, so it fits and predicts anyway.
    """

    def __init__(self, reg=0.5):
        self.reg = reg

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.unique(y)
        d = X.shape[1]
        self.means_, self.prec_, self.logdet_, prior = [], [], [], []
        for k in self.classes_:
            Xk = X[y == k]
            mu = Xk.mean(axis=0)
            cov = np.cov(Xk, rowvar=False) if len(Xk) > 1 else np.zeros((d, d))
            cov = (1 - self.reg) * np.atleast_2d(cov) + self.reg * np.eye(d)
            self.means_.append(mu)
            self.prec_.append(np.linalg.inv(cov))
            self.logdet_.append(np.linalg.slogdet(cov)[1])
            prior.append(len(Xk) / len(X))
        self.log_prior_ = np.log(prior)
        return self

    def decision_function(self, X):
        X = np.asarray(X, float)
        out = []
        for mu, P, ld, lp in zip(self.means_, self.prec_, self.logdet_, self.log_prior_):
            diff = X - mu
            out.append(lp - 0.5 * ld - 0.5 * np.einsum("ij,jk,ik->i", diff, P, diff))
        return np.column_stack(out)

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


def make_qda(reg=0.5):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), ShrunkQDA(reg))


def plot_regions(ax, train, feat_x, feat_y, target, classes, cmap, reg):
    """Fit a 2-feature QDA and draw its decision regions + the training flights."""
    d = train.dropna(subset=[feat_x, feat_y])
    sc = StandardScaler().fit(d[[feat_x, feat_y]])
    X = sc.transform(d[[feat_x, feat_y]])
    y = np.searchsorted(classes, d[target])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qda2 = QuadraticDiscriminantAnalysis(reg_param=reg).fit(X, y)
    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 400),
        np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 400))
    zz = qda2.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=np.arange(-0.5, len(classes) + 0.5), cmap=cmap, alpha=0.35)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap, s=40, edgecolors="k", linewidths=0.4,
               vmin=-0.5, vmax=len(classes) - 0.5)
    ax.set_xlabel(f"{feat_x} (standardised)")
    ax.set_ylabel(f"{feat_y} (standardised)")
    ax.set_title(f"QDA decision regions on {feat_x} vs {feat_y}\n"
                 f"(2-feature model, {len(d)} training flights, train accuracy {qda2.score(X, y):.0%})")
    handles = [plt.Line2D([], [], marker="s", ls="", color=cmap(i), label=c)
               for i, c in enumerate(classes)]
    ax.legend(handles=handles, title=target, fontsize=8, loc="best")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="train.csv")
    ap.add_argument("--test", default="test.csv")
    ap.add_argument("--target", default="category", choices=["category", "type"],
                    help="what to predict: aircraft category (default) or ICAO type code")
    ap.add_argument("--features", nargs="+", default=FEATURES, choices=FEATURES)
    ap.add_argument("--plot-x", default="gs_max_kt", choices=FEATURES)
    ap.add_argument("--plot-y", default="max_agl_ft", choices=FEATURES)
    ap.add_argument("--min-flights", type=int, default=3,
                    help="drop classes with fewer training flights than this")
    ap.add_argument("--reg", type=float, default=0.5, help="QDA reg_param (0-1)")
    ap.add_argument("--out", default="qda_results.png")
    ap.add_argument("--no-show", action="store_true", help="save the PNG but don't open a window")
    args = ap.parse_args()

    train, test = load(args.train), load(args.test)
    tgt = args.target

    keep = select_classes(train, tgt, args.min_flights)
    dropped = sorted(set(train[tgt]) - set(keep))
    unseen = test[~test[tgt].isin(keep)]
    train, test = train[train[tgt].isin(keep)], test[test[tgt].isin(keep)]
    if len(keep) < 2 or test.empty:
        raise SystemExit(f"Only {len(keep)} usable classes / {len(test)} test flights; "
                         "lower --min-flights")
    print(f"Classes kept ({len(keep)}): {', '.join(keep)}")
    print(f"Dropped from training (< {args.min_flights} flights): {', '.join(dropped) or 'none'}")
    print(f"Test flights dropped (class not kept): {len(unseen)} "
          f"({', '.join(sorted(unseen[tgt].unique())) or 'none'})")
    print(f"Training flights: {len(train)}   Test flights: {len(test)}")

    # ---- full-feature model --------------------------------------------- #
    enc = LabelEncoder().fit(keep)
    qda = make_qda(args.reg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # "variables are collinear" with few flights/class
        qda.fit(train[args.features], enc.transform(train[tgt]))
    y_true = enc.transform(test[tgt])
    y_pred = qda.predict(test[args.features])
    acc = accuracy_score(y_true, y_pred)
    print(f"\nTest accuracy (per flight): {acc:.1%}  ({int((y_true == y_pred).sum())} of {len(test)} flights)")

    # ---- figure --------------------------------------------------------- #
    base = plt.get_cmap("tab20")
    cmap = ListedColormap([base(i % 20) for i in range(len(keep))])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    plot_regions(ax1, train, args.plot_x, args.plot_y, tgt, np.array(keep), cmap, args.reg)

    row_ids = sorted(set(y_true))
    labels = range(len(keep))
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")[row_ids]
    cnt = confusion_matrix(y_true, y_pred, labels=labels)[row_ids]
    ax2.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax2.set_xticks(range(len(keep)), keep, rotation=60, ha="right")
    ax2.set_yticks(range(len(row_ids)), [f"{keep[i]} (n={cnt[r].sum()})"
                                         for r, i in enumerate(row_ids)])
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            if cnt[r, c]:
                ax2.text(c, r, f"{cm[r, c]:.0%}\n({cnt[r, c]})", ha="center", va="center",
                         fontsize=9, color="white" if cm[r, c] > 0.5 else "black")
    ax2.set_xlabel(f"Predicted {tgt}")
    ax2.set_ylabel(f"True {tgt} (test flights)")
    ax2.set_title(f"Confusion matrix on test set (each row sums to 100%)\n"
                  f"per-flight accuracy {acc:.1%}, {len(test)} flights")
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"Saved {args.out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
