# Classifying Aircraft Type from ADS-B Departure Tracks (KCOS)

**Course:** CS471 · **Team:** Kwon, Richey, Witte · **Last updated:** 12/6/2026

This project asks whether an aircraft's type (C172, B738, CRJ2, ...) can be
predicted from how it flies.
Flights come from public ADS-B data from [adsb.lol](https://github.com/adsblol/globe_history_2026),
filtered to KCOS (Colorado Springs airport) departures and split into training and test sets **by aircraft**.
Three classifiers (QDA, LDA and SVM) are trained on flight features
and compared on the same train/test partitions, including accuracy per aircraft type.

The below image shows the results of a preliminary run using a QDA model on a sample test and train data.

![QDA decision regions and confusion matrix](qda_results.png)

## Preliminary findings 

- **Small sample.** The data is ~104 flights from one day. Only **11 test flights**
  remain after rare aircraft types are removed, so hold-out numbers are
  preliminary.
- **Hold-out (11 flights):** QDA 63.6% flight accuracy (95% CI 36–91%), LDA 45.5%, SVM 36.4%.
- **5-fold cross-validation (67 flights, every flight tested once):** QDA 49.3%
  (CI 37–61%), SVM 38.8% (28–51%), LDA 32.8% (22–45%). 
- **Different models win on different metrics.** QDA has the best point and flight
  accuracy; the SVM has the best balanced accuracy / macro-F1 in cross-validation
  (31% / 0.28 vs QDA 21% / 0.16) because it does better on less common types.
- Small piston aircraft are easy to tell from jets; **jets are hard to tell from each other**.

## Installation

Install dependencies
pip install -r requirements.txt
```

## Running the project

Put the scripts in one folder. The model scripts read `train.csv` and `test.csv` from that
folder by default; use `--train` / `--test` to point at other paths (for example the
`cos_out\` folder that step 1 creates).

```bash
# 1. Build the dataset: KCOS departures for one day, several days or a date range
#    (≈4 GB downloaded per day, but only a few MB kept). Output goes to cos_out/;
#    finished days are cached, so an interrupted run resumes where it stopped.
python cos_departures.py 2026-09-18
python cos_departures.py 2026-09-18 --end 2026-10-02      # a date range = more flights

# 2. Quick check that everything runs (about 10 s on the sample data)
python compare_models.py --train cos_out/train.csv --test cos_out/test.csv --quick

Takes a shorter time to run so more recommended for examples

# 3. Full comparison of QDA, LDA and SVM: hold-out + 5-fold grouped cross-validation
python compare_models.py --train cos_out/train.csv --test cos_out/test.csv

Takes a very LONG time to run so not recommended

```

### Options for `compare_models.py`

| Option | Default | Meaning |
|---|---|---|
| `--train`, `--test` | `train.csv`, `test.csv` | Input CSVs |
| `--days D1 D2 ...` | all | Use only these days (`YYYY-MM-DD`) |
| `--models M1 M2 ...` | `QDA LDA SVM` | Which models to run |
| `--quick` | off | Fast preset for testing |
| `--thin N` | 1 | Score every Nth test point per flight |
| `--cv-folds K` | 5 | Cross-validation folds (0 = hold-out only) |
| `--svm-per-class N` | 2000 | Max SVM training points per type |
| `--min-flights N`, `--min-points N` | 3, 300 | Smallest number of training flights / points a type needs to be modelled |
| `--reg X`, `--svm-c X` | 0.1, 1.0 | QDA regularisation, SVM penalty C |
| `--seed N` | 42 | Seed for CV folds and the SVM subsample |
| `--out-dir DIR` | `compare_out` | Where results are written |
| `--no-show` | off | Save figures without opening windows |

`python <script> --help` lists the options for any script.

## Data

A **departure** is a flight leg whose first point is within 8 km of KCOS
(38.806, -104.701), on the ground or below ~1,500 ft AGL, and which later climbs at
least 2,000 ft. A flight is identified by (`icao`, `day`, `leg`).

| Column | Meaning |
|---|---|
| `icao`, `day`, `leg` | Aircraft ID, date, and flight number within that aircraft's day |
| `reg`, `type` | Registration and ICAO type code (`type` is the label) |
| `t_unix`, `lat`, `lon` | Time (s) and position (deg) |
| `alt_ft`, `on_ground` | Barometric altitude (ft) and ground flag |
| `gs_kt`, `track`, `vrate_fpm` | Ground speed (kt), track (deg), vertical rate (ft/min) |

## Method

- **Split by aircraft, not by row.** A row-level split would put the same flight on
  both sides and inflate accuracy. Cross-validation is also grouped by aircraft and
  stratified by type (`StratifiedGroupKFold`).
- **Consistent partitions.** QDA, LDA and SVM are trained on the same training aircraft and
  scored on the same test points, fold for fold.
- **Features per point:** altitude, ground speed, vertical rate (estimated from altitude
  where missing, capped at ±10,000 ft/min; points with no usable time step get 0), distance
  from KCOS, turn rate; standardised using training data only. Points with a missing
  altitude or speed are dropped.
- **Models:** QDA (one covariance per type, `reg_param=0.1`), LDA (one shared covariance),
  SVM (RBF kernel, C=1). Kernel SVMs are slow on tens of thousands of rows, so the SVM
  trains on at most 2,000 random points per type; QDA and LDA use all training points.
  This also partly balances the classes for the SVM.
- **Types modelled:** those with at least 3 training flights and 300 training points.
  Rarer types (and their test points) are excluded.
- **Metrics:** point accuracy; balanced accuracy and macro-F1 (treat every type equally,
  so they are not dominated by Cessna 172s); flight accuracy (majority vote of a flight's
  point predictions) with a bootstrap 95% confidence interval over flights.

## Results and per-type analysis (sample day)

Per-type recall by point from the 5-fold cross-validation (67 flights; "fl" = flights of
that type). Per-flight recall is in `compare_out/per_type_results.csv`.

| Type | fl | QDA | LDA | SVM |
|---|---|---|---|---|
| C172 | 21 | 98% | 100% | 60% |
| B738 | 8 | 46% | 29% | 11% |
| CRJ7 | 8 | 0% | 2% | 2% |
| CRJ2 | 6 | 57% | 15% | 89% |
| B38M | 5 | 2% | 14% | 17% |
| E75L | 5 | 5% | 7% | 34% |
| B737 | 4 | 0% | 0% | 9% |
| PC12 | 4 | 3% | 0% | 54% |
| P28A | 3 | 0% | 0% | 37% |
| DA40 | 3 | 0% | 0% | 0% |

- **QDA and LDA lean on the majority class.** Because C172s dominate the data, both label
  every DA40 and P28A point a C172 (100% in the confusion matrices), so their near-perfect
  C172 recall is partly that bias.
- **SVM is more even-handed.** Capping points per type means it spreads its predictions
  across types, which lowers C172 recall but raises recall on CRJ2, PC12, P28A and E75L.
- **Jets blur together.** B737, B38M and CRJ7 are essentially never identified (≤17% with any
  model); only B738 (QDA, 46%) and CRJ2 (SVM, 89%) stand out. Similar speeds and climb
  profiles make most jets hard to separate with these features.
- **Do not over-read single cells.** With 3–8 flights per type, one flight moves a
  type's recall by 12–33 percentage points.

## Limitations

- ~100 flights from one day; a type seen in only a few flights cannot be learned reliably,
  and types unseen in training cannot be predicted. 
- Hold-out results (11 flights) differ from cross-validation (67 flights) and have very wide
  confidence intervals, which shows how noisy small test sets are. 
- Departure profiles also depend on weight, weather, runway and ATC, not just type.
- The classification relies primarily on aircraft type and not cateogires (C172 vs Cargo). This may
  mess up the model's applicable accuracy as it only focuses on aircraft type. 

## Team responsibilities

| Area | Owner | Backup | Due |
|---|---|---|---|
| Collect more days of data (`cos_departures.py`), re-split, record counts | Jeff Kwon | 
| Model comparison: tune QDA / LDA / SVM (regularisation, C, kernel, class weights) | Bradley Richey | 
| Feature design and ablation (new features; which ones help) | William Witte | 
| Evaluation: cross-validation, per-type analysis, confidence intervals | Bradley Richey |
| Verification: maintain and extend `test_pipeline.py` | William Witte |
| Documentation: README, final report, slides, AI-use statement | Jeff Kwon | 

## Next steps

1. Pull more weeks of data
2. Add features that separate jets (e.g. climb rate at set altitudes, time to 5,000 ft AGL)
   and test each one individually.
3. Add categories to separate aircraft beyond their type. (Cargo, Business, Airliner, etc)

Doc Statement: 
Asked Claude for assistance with fixing the model so that it would run on much less data
Also asked Claude to help summarize this Readme.md as it knew the code to fix the model's runtime best.
https://claude.ai/share/9f7e1739-cfb5-42a1-a859-e1cd637c4ca5
