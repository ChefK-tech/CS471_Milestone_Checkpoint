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
- **Hold-out (11 flights):** QDA 72.7% flight accuracy (95% CI 45–100%), LDA 45.5%, SVM 36.4%.
- **5-fold cross-validation (67 flights, every flight tested once):** QDA 47.8%
  (CI 36–60%), SVM 35.8%, LDA 31.3%. The hold-out result for QDA was optimistic.
- **Different models win on different metrics.** QDA has the best point and flight
  accuracy; the SVM has the best balanced accuracy / macro-F1 because it does better
  on rarer types (see per-type analysis below).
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

Put the scripts and `train.csv` / `test.csv` in one folder (or pass `--train` / `--test` paths).

```bash
# 1. Build the dataset: KCOS departures, one or many days (≈4 GB downloaded per day,
#    but only a few MB kept). Results go to cos_out/ ; finished days are cached.
python cos_departures.py 2026-09-18
python cos_departures.py 2026-09-18 --end 2026-10-02      # a date range = more flights
#    then copy cos_out/train.csv and cos_out/test.csv next to the scripts.

# 2. Compare QDA, LDA and SVM (hold-out + 5-fold grouped cross-validation, ≈1.5 min)
python compare_models.py

# 3. QDA only: decision-region plot + confusion matrix
python qda_aircraft.py

# 4. Run the correctness tests
python test_pipeline.py          # or:  pytest -q test_pipeline.py
```

Useful options: `compare_models.py --cv-folds 0` (hold-out only, ~15 s),
`--svm-per-class N` (SVM training rows per type), `--min-flights N` (smallest number of
training flights a type needs to be modelled), `--no-show` (save figures without opening
windows), `--out-dir DIR`. `python <script> --help` lists everything.

### Expected outputs

`compare_models.py` prints the summary below (numbers from the included sample data;
timing varies by machine, the SVM dominates it) and writes `compare_out/model_comparison.csv`,
`per_type_results.csv`, `compare_confusion.png` and `compare_metrics.png`:

```
Hold-out types (10): B38M, B737, B738, C172, CRJ2, CRJ7, DA40, E75L, P28A, PC12
Test points dropped (type not modelled): 2,404 (C441, C82S, DHC6)

Hold-out (train.csv -> test.csv): 9,658 test points, 11 flights
  model  point acc  balanced acc  macro F1  flight acc  95% CI (flights)    time
  QDA        66.4%         44.5%      0.38       72.7%  [45%, 100%]         0.1s
  LDA        59.6%         32.5%      0.31       45.5%  [18%, 73%]         0.2s
  SVM        38.4%         32.7%      0.31       36.4%  [9%, 64%]        12.5s

5-fold grouped CV (train + test pooled, split by aircraft): 60,941 test points, 67 flights
  model  point acc  balanced acc  macro F1  flight acc  95% CI (flights)    time
  QDA        46.4%         22.7%      0.20       47.8%  [36%, 60%]         0.1s
  LDA        43.8%         15.2%      0.13       31.3%  [21%, 43%]         0.1s
  SVM        36.2%         29.5%      0.26       35.8%  [24%, 48%]        67.8s
```

`qda_aircraft.py` prints and saves `qda_results.png`:

```
Classes kept (10): B38M, B737, B738, C172, CRJ2, CRJ7, DA40, E75L, P28A, PC12
Test accuracy (per point): 66.4%  (9,658 points)
Test accuracy (per flight, majority vote): 72.7%  (11 flights)
```

`test_pipeline.py` prints EXPECTED and ACTUAL for every check, ending with:

```
12/12 tests passed (18/18 individual checks)
```

## Verification

`test_pipeline.py` contains 12 tests (18 checks), each with a hand-computable
expected value, and needs no network or real data. Examples:

| Test | Expected | What it protects against |
|---|---|---|
| Distance from KCOS to a point 1° north | 111.19 km | Wrong distance feature |
| Track 350° → 10° in 10 s | +2.0 °/s (not −34) | Turn rate ignoring wrap-around at north |
| Altitude 1,000 → 2,000 ft in 60 s, no reported rate | 1,000 ft/min | Bad vertical-rate fill-in |
| Departure vs arrival vs distant flight | (True, False, False) | Arrivals/other airports sneaking into the data |
| Tar with 3 aircraft (1 KCOS departure, 4 points) | 3 scanned, 1 kept, 4 rows | Filtering and CSV writing |
| ~5,000 aircraft through the split | 80% ± 2% in training; same side every run | Wrong or unstable split |
| Grouped cross-validation folds | 0 aircraft shared between train and test | **Data leakage** |
| QDA, LDA, SVM on perfectly separable classes | 100% accuracy | A broken model pipeline |

In addition, `compare_models.py` warns if any aircraft appears in both `train.csv` and `test.csv`.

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
  where missing), distance from KCOS, turn rate; standardised using training data only.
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

Per-type recall from the 5-fold cross-validation (67 flights; "fl" = flights of that type):

| Type | fl | QDA | LDA | SVM |
|---|---|---|---|---|
| C172 | 21 | 99% | 100% | 59% |
| B738 | 8 | 14% | 21% | 6% |
| CRJ7 | 8 | 0% | 3% | 1% |
| CRJ2 | 6 | 62% | 7% | 92% |
| B38M | 5 | 16% | 15% | 13% |
| E75L | 5 | 0% | 7% | 29% |
| B737 | 4 | 3% | 0% | 10% |
| PC12 | 4 | 34% | 0% | 49% |
| P28A | 3 | 0% | 0% | 37% |
| DA40 | 3 | 0% | 0% | 0% |

(Per-point recall; per-flight recall is in `compare_out/per_type_results.csv`.)

- **QDA and LDA lean on the majority class.** Because C172s dominate the data, they label
  nearly every slow aircraft a C172, including all DA40 and P28A points. C172 recall
  looks perfect only because of that bias.
- **SVM is more even-handed.** Capping points per type means it spreads predictions
  across types, which lowers C172 recall but raises recall on CRJ2, PC12, P28A and E75L.
- **Jets blur together.** B738, B737, B38M and CRJ7 all score below ~21% with every model;
  similar speeds and climb profiles make them hard to separate with these features.
- **Do not over-read single cells.** With 3–8 flights per type, one flight moves a
  type's recall by 12–33 percentage points.

## Limitations

- ~100 flights from one day; a type seen in only a few flights cannot be learned reliably,
  and types unseen in training cannot be predicted.
- Hold-out results (11 flights) disagree with cross-validation (67 flights), which shows how
  noisy small test sets are. Prefer the cross-validated numbers and the confidence intervals.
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
| `compare_models.py` | QDA vs LDA vs SVM: hold-out + grouped CV, per-type analysis, figures, CSVs |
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
