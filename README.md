# Classifying Aircraft Type from ADS-B Departure Tracks (KCOS)

**Course:** CS471 · **Team:** [Names] · **Last updated:** [date]

This project asks whether an aircraft's type (C172, B738, CRJ2, ...) can be
predicted from how it flies after departing Colorado Springs Airport (KCOS).
Flights come from public ADS-B data from [adsb.lol](https://github.com/adsblol/globe_history_2026),
filtered to KCOS departures and split into training and test sets **by aircraft**.
Three classifiers (QDA, LDA and SVM) are trained on per-point flight features
and compared on the same train/test partitions, including accuracy per aircraft type.

![QDA decision regions and confusion matrix](qda_results.png)

## Key findings so far (preliminary)

- **Small sample.** The data is ~104 flights from one day. Only **11 test flights**
  remain after rare aircraft types are removed, so hold-out numbers are
  preliminary. A flight contributes thousands of near-identical points, so the
  large *point* counts do not make the estimates precise; the **flight** count does.
- **Hold-out (11 flights):** QDA 63.6% flight accuracy (95% CI 36–91%), LDA 45.5%, SVM 36.4%.
- **5-fold cross-validation (67 flights, every flight tested once):** QDA 49.3%
  (CI 37–61%), SVM 38.8% (28–51%), LDA 32.8% (22–45%). The hold-out figure for QDA is
  higher than the cross-validated one, though the intervals overlap.
- **Different models win on different metrics.** QDA has the best point and flight
  accuracy; the SVM has the best balanced accuracy / macro-F1 in cross-validation
  (31% / 0.28 vs QDA 21% / 0.16) because it does better on less common types.
- Small piston aircraft are easy to tell from jets; **jets are hard to tell from each other**.

## Installation

Requires Python 3.10 or newer (tested on 3.12 and 3.13).

```bash
# 1. (recommended) create a virtual environment
python -m venv .venv
.venv\Scripts\activate            # Windows      |  source .venv/bin/activate   (macOS/Linux)

# 2. install dependencies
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

# 3. Full comparison of QDA, LDA and SVM: hold-out + 5-fold grouped cross-validation
python compare_models.py --train cos_out/train.csv --test cos_out/test.csv

# 4. QDA only: decision-region plot + confusion matrix
python qda_aircraft.py --train cos_out/train.csv --test cos_out/test.csv

# 5. Run the correctness tests
python test_pipeline.py          # or:  pytest -q test_pipeline.py
```

### Running on less data

| Goal | Command | Effect |
|---|---|---|
| Only some of the days you have | `python compare_models.py --days 2026-09-18 2026-09-19` | Keeps only those days from the CSVs (needs the `day` column written by `cos_departures.py`; each aircraft stays on the same side of the split) |
| Fast sanity check | `--quick` | Scores every 10th test point, SVM limited to 500 points/type, at most 3 CV folds |
| Skip the slow model | `--models QDA LDA` | Leaves out the SVM (the slowest part) |
| Score fewer points | `--thin 5` | Scores every 5th point of each flight, the same points for every model |
| Lighter SVM | `--svm-per-class 1000` | Fewer training points per type for the SVM |
| Skip cross-validation | `--cv-folds 0` | Hold-out test only |
| Download fewer days | `python cos_departures.py 2026-09-18 2026-09-25` | Only the days you list are fetched |

The options can be combined. Use `--quick` to test the code and the full run for numbers you report.
With only a few days the hold-out set has very few flights, so rely on the cross-validation
results and the confidence intervals.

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

### Expected outputs

`compare_models.py` prints the summary below (numbers from the one-day sample data;
timing varies by machine and the SVM dominates it) and writes `compare_out/model_comparison.csv`,
`per_type_results.csv`, `compare_confusion.png` and `compare_metrics.png`:

```
Hold-out types (10): B38M, B737, B738, C172, CRJ2, CRJ7, DA40, E75L, P28A, PC12
Test points dropped (type not modelled): 2,404 (C441, C82S, DHC6)

Hold-out (train.csv -> test.csv): 9,658 test points, 11 flights
  model  point acc  balanced acc  macro F1  flight acc  95% CI (flights)    time
  QDA        62.7%         34.6%      0.33       63.6%  [36%, 91%]         0.1s
  LDA        61.5%         34.3%      0.36       45.5%  [18%, 73%]         0.1s
  SVM        41.4%         35.9%      0.36       36.4%  [9%, 64%]        12.4s

5-fold grouped CV (train + test pooled, split by aircraft): 60,941 test points, 67 flights
  model  point acc  balanced acc  macro F1  flight acc  95% CI (flights)    time
  QDA        48.1%         21.1%      0.16       49.3%  [37%, 61%]         0.1s
  LDA        45.2%         16.7%      0.15       32.8%  [22%, 45%]         0.1s
  SVM        37.8%         31.2%      0.28       38.8%  [28%, 51%]        65.2s
```

(Per-type tables are printed after each summary. You will also see
`Note: dropped 373 points with a missing altitude, speed or other feature value` - that is expected.)

`qda_aircraft.py` prints and saves `qda_results.png`:

```
Classes kept (10): B38M, B737, B738, C172, CRJ2, CRJ7, DA40, E75L, P28A, PC12
Test accuracy (per point): 62.7%  (9,658 points)
Test accuracy (per flight, majority vote): 63.6%  (11 flights)
```

`test_pipeline.py` prints EXPECTED and ACTUAL for every check, ending with:

```
14/14 tests passed (22/22 individual checks)
```

## Verification

`test_pipeline.py` contains 14 tests (22 checks), each with a hand-computable
expected value, and needs no network or real data. Examples:

| Test | Expected | What it protects against |
|---|---|---|
| Distance from KCOS to a point 1° north | 111.19 km | Wrong distance feature |
| Track 350° → 10° in 10 s | +2.0 °/s (not −34) | Turn rate ignoring wrap-around at north |
| Altitude 1,000 → 2,000 ft in 60 s, no reported rate | 1,000 ft/min | Bad vertical-rate fill-in |
| 100 ft altitude change in 0.01 s | capped at 10,000 ft/min | Absurd estimates distorting feature scaling |
| Two points with the same timestamp | all features finite, no crash | Divide-by-zero giving infinity |
| Departure vs arrival vs distant flight | (True, False, False) | Arrivals/other airports sneaking into the data |
| Tar with 3 aircraft (1 KCOS departure, 4 points) | 3 scanned, 1 kept, 4 rows | Filtering and CSV writing |
| ~5,000 aircraft through the split | 80% ± 2% in training; same side every run | Wrong or unstable split |
| Grouped cross-validation folds | 0 aircraft shared between train and test | **Data leakage** |
| QDA, LDA, SVM on perfectly separable classes | 100% accuracy | A broken model pipeline |

In addition, `compare_models.py` warns if any aircraft appears in both `train.csv` and `test.csv`.

## Runtime and troubleshooting

Approximate timings on the one-day sample data (about 104 flights); your machine will differ:

| Command | Time |
|---|---|
| `compare_models.py` (full) | ~1.5 min |
| `compare_models.py --thin 5` | ~50 s |
| `compare_models.py --cv-folds 0` | ~20 s |
| `compare_models.py --quick` | ~10 s |
| `compare_models.py --models QDA LDA` | ~5 s |

- **`cos_departures.py`** downloads ~4 GB per day (about 10-20 minutes each on a typical
  connection), so a week of data takes 1-2+ hours. It prints a progress line every 5,000 aircraft
  with GiB read; finished days are cached, so you can stop it (Ctrl+C) and rerun the same command.
- **`compare_models.py` is slow on lots of data.** The SVM is the slow part: its prediction time
  grows with the number of test points, and more days means more points and more aircraft types.
  The script prints progress (fold by fold, with the rows being fitted and predicted), so you can
  see it is working. Use `--quick`, `--thin 5` or `--models QDA LDA` to speed it up (see
  "Running on less data"). On the sample data `--thin 5` gave the same flight accuracies as the
  full run in about half the time.
- **"Could not find 'train.csv'"** - the file is not in the folder you ran the command from; put it
  next to the script or pass full paths with `--train` / `--test`.
- **"Day(s) not found in the data"** - the date is not in your CSVs (the message lists the days that
  are), or the CSV was made by an older version of `cos_departures.py` and has no `day` column.
- **"Input X contains infinity"** - fixed in the current `qda_aircraft.py` (zero time gaps between
  points); make sure you are using the latest copy.

## Reproducibility

- Train/test assignment is deterministic (a hash of the aircraft ID), so the same
  aircraft always lands on the same side. Cross-validation folds and the SVM
  subsample use `--seed` (default 42).
- Runs on the included sample data reproduce the numbers above (same package versions
  within the `requirements.txt` ranges). A different set of days will give different numbers.
- Data are public; each day is a release named `vYYYY.MM.DD-planes-readsb-prod-0`.
  Check the release's license and credit adsb.lol when sharing results.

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
  confidence intervals, which shows how noisy small test sets are. Prefer the cross-validated
  numbers and the intervals.
- Departure detection is heuristic and has not been checked against a ground-truth list.
- Departure profiles also depend on weight, weather, runway and ATC, not just type.

## Team responsibilities

| Area | Owner | Backup | Due |
|---|---|---|---|
| Collect more days of data (`cos_departures.py`), re-split, record counts | [Name] | [Name] | [date] |
| Model comparison: tune QDA / LDA / SVM (regularisation, C, kernel, class weights) | [Name] | [Name] | [date] |
| Feature design and ablation (new features; which ones help) | [Name] | [Name] | [date] |
| Evaluation: cross-validation, per-type analysis, confidence intervals | [Name] | [Name] | [date] |
| Verification: maintain and extend `test_pipeline.py` | [Name] | [Name] | [date] |
| Documentation: README, final report, slides, AI-use statement | [Name] | [Name] | [date] |

## Next steps

1. Pull 1–2 weeks of data; target 10+ test flights per modelled type.
2. Add features that separate jets (e.g. climb rate at set altitudes, time to 5,000 ft AGL)
   and test each one individually.
3. Tune each model and re-run `compare_models.py` on the same partitions.
4. Try per-flight feature vectors (one row per flight) as an alternative to per-point models.

## Repository layout

| File | Purpose |
|---|---|
| `cos_departures.py` | Stream adsb.lol days, keep KCOS departures, write combined + train/test CSVs |
| `compare_models.py` | QDA vs LDA vs SVM: hold-out + grouped CV, per-type analysis, figures, CSVs; options to run on fewer days or less data |
| `qda_aircraft.py` | QDA-only decision-region plot and confusion matrix; shared feature code |
| `test_pipeline.py` | Correctness tests with expected vs actual output |
| `requirements.txt` | Python dependencies |
| `fetch_and_split_day.py`, `merge_and_split.py` | *(optional)* earlier full-day download / parquet utilities |
| `compare_out/` | Latest comparison figures and result tables |
| `qda_results.png` | Latest QDA figure |

## AI assistance

[Describe your use of Claude, e.g.: "Claude (Anthropic) helped write the data-download,
modelling and testing code. We ran the code, checked the results, and made the design and
interpretation decisions: <your contributions>."] Check your course's policy on how AI help
should be documented.
