#!/usr/bin/env python3
"""
Correctness tests for the ADS-B aircraft-type pipeline.

    python test_pipeline.py          # prints EXPECTED vs ACTUAL for every check
    pytest -q test_pipeline.py       # also works with pytest

Each test builds a tiny input whose correct answer is known by hand (or from a
well-known constant), runs the real project code on it, and compares.
No network access and none of the real data files are needed.
"""
import gzip
import io
import json
import sys
import tarfile
import traceback

import numpy as np
import pandas as pd

import compare_models as cm
import cos_departures as cd
import qda_aircraft as qa

LAT0, LON0 = cd.KCOS
_checks = []


def check(label, expected, actual, tol=None):
    """Compare and record. tol=None -> exact equality, otherwise |expected-actual| <= tol."""
    ok = (expected == actual) if tol is None else abs(expected - actual) <= tol
    if isinstance(actual, np.generic):
        actual = actual.item()
    _checks.append((label, expected, actual, ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {label}\n        expected: {expected!r}\n"
          f"        actual:   {actual!r}")
    assert ok, f"{label}: expected {expected!r}, got {actual!r}"


# ---- geometry and features ------------------------------------------------ #
def test_distance_one_degree_of_latitude():
    """1 degree of latitude is 111.19 km on a 6371 km sphere (2*pi*6371/360)."""
    d = qa.haversine_km(np.array([LAT0 + 1.0]), np.array([LON0]), LAT0, LON0)[0]
    check("haversine: KCOS to a point 1 deg north (km)", 111.19, d, tol=0.3)


def _frame(rows):
    cols = ["icao", "day", "leg", "t_unix", "lat", "lon", "alt_ft", "gs_kt",
            "track", "vrate_fpm", "type"]
    return pd.DataFrame(rows, columns=cols)


def test_turn_rate_wraps_around_north():
    """Track 350 -> 10 degrees in 10 s is a +20 degree turn = +2.0 deg/s (not -34)."""
    df = _frame([["a", "d", 0, 0, LAT0, LON0, 7000, 100, 350, 0, "B738"],
                 ["a", "d", 0, 10, LAT0, LON0, 7000, 100, 10, 0, "B738"]])
    out = qa.add_features(df)
    check("turn_rate for 350 -> 10 deg over 10 s (deg/s)", 2.0, out["turn_rate"].iloc[1], tol=1e-9)
    check("turn_rate of the first point of a flight", 0.0, out["turn_rate"].iloc[0])


def test_missing_vertical_rate_estimated_from_altitude():
    """Climbing 1,000 ft in 60 s with no reported rate is 1,000 ft/min."""
    df = _frame([["a", "d", 0, 0, LAT0, LON0, 1000, 100, 90, np.nan, "C172"],
                 ["a", "d", 0, 60, LAT0, LON0, 2000, 100, 90, np.nan, "C172"]])
    out = qa.add_features(df)
    check("estimated vrate (ft/min)", 1000.0, out["vrate_fpm"].iloc[1], tol=1e-9)


def test_vertical_rate_estimate_is_capped():
    """100 ft of altitude change in 0.01 s is 600,000 ft/min on paper; it must be capped at 10,000.
    (Uncapped outliers like this ruined the feature's scaling in an earlier version.)"""
    df = _frame([["a", "d", 0, 0.00, LAT0, LON0, 5000, 100, 90, np.nan, "C172"],
                 ["a", "d", 0, 0.01, LAT0, LON0, 5100, 100, 90, np.nan, "C172"]])
    out = qa.add_features(df)
    check("capped vertical-rate estimate (ft/min)", 10000.0, out["vrate_fpm"].iloc[1], tol=1e-9)


def test_duplicate_timestamps_do_not_create_infinite_features():
    """Two points with the same timestamp (dt = 0) used to give infinite vrate -> sklearn crash."""
    df = _frame([["a", "d", 0, 0, LAT0, LON0, 1000, 100, 90, np.nan, "C172"],
                 ["a", "d", 0, 0, LAT0, LON0, 1500, 100, 95, np.nan, "C172"],     # same time
                 ["a", "d", 0, 60, LAT0, LON0, 2500, 100, 95, np.nan, "C172"]])
    out = qa.add_features(df)
    check("all feature values finite", True, bool(np.isfinite(out[qa.FEATURES].to_numpy()).all()))
    check("rows kept", 3, len(out))
    check("vrate at the duplicate-time point (no usable dt -> 0)", 0.0, out["vrate_fpm"].iloc[1])


# ---- departure detection and parsing -------------------------------------- #
def _departure():
    return [[0, LAT0, LON0, "ground", 0, 90, 2, 0], [60, LAT0, LON0 + .02, "ground", 120, 90, 0, 0],
            [120, LAT0, LON0 + .05, 7500, 150, 90, 0, 2000],
            [300, LAT0, LON0 + .3, 12000, 250, 90, 0, 1500]]


def _arrival():
    return [[0, LAT0 + 1, LON0, 15000, 300, 180, 2, -1000], [300, LAT0, LON0, 8000, 150, 180, 0, -800],
            [360, LAT0, LON0, "ground", 0, 180, 0, 0]]


def _far_away():
    return [[0, 40.0, -100.0, "ground", 0, 0, 2, 0], [60, 40.0, -100.0, 9000, 100, 0, 0, 500]]


def test_departure_detection():
    got = tuple(cd.is_cos_departure(cd.split_legs(t)[0], 8.0)
                for t in (_departure(), _arrival(), _far_away()))
    check("is KCOS departure? (departure, arrival, distant airport)", (True, False, False), got)


def test_flights_split_on_new_leg_flag():
    """Flag bit 2 marks a new leg: two flights in one trace -> 2 legs of 2 points each."""
    trace = [[0, 0, 0, 0, 0, 0, 2, 0], [1, 0, 0, 0, 0, 0, 0, 0],
             [2, 0, 0, 0, 0, 0, 2, 0], [3, 0, 0, 0, 0, 0, 0, 0]]
    legs = cd.split_legs(trace)
    check("number of legs / points per leg", (2, [2, 2]), (len(legs), [len(l) for l in legs]))


def _tar_with(docs):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for doc in docs:
            data = gzip.compress(json.dumps(doc).encode())
            info = tarfile.TarInfo(f"traces/xx/trace_full_{doc['icao']}.json")
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return io.BytesIO(buf.getvalue())


def test_scan_tar_keeps_only_departures():
    """3 aircraft in a tar (one departs KCOS, one arrives, one is elsewhere): keep 1 aircraft, 4 rows."""
    docs = [{"icao": "dep001", "t": "B738", "r": "N1", "timestamp": 0.0, "trace": _departure()},
            {"icao": "arr001", "t": "A320", "r": "N2", "timestamp": 0.0, "trace": _arrival()},
            {"icao": "far001", "t": "C172", "r": "N3", "timestamp": 0.0, "trace": _far_away()}]
    rows = []

    class W:                                  # minimal csv-writer stand-in
        writerow = staticmethod(rows.append)

    with tarfile.open(fileobj=_tar_with(docs), mode="r|*") as tar:
        seen, kept = cd.scan_tar(tar, "2026-09-18", W(), 8.0)
    check("(aircraft scanned, aircraft kept, rows written)", (3, 1, 4), (seen, kept, len(rows)))
    check("kept aircraft / day / type", ("dep001", "2026-09-18", "B738"),
          (rows[0][0], rows[0][1], rows[0][3]))


# ---- train/test partitioning ---------------------------------------------- #
def test_split_is_80_20_and_by_aircraft():
    """Training share is ~80%, the assignment is stable, and matches hand-computed values."""
    icaos = [f"{i:06x}" for i in range(5000)]
    side = {i: cd.is_train(i) for i in icaos}
    check("fraction of aircraft in training set", 0.80, sum(side.values()) / len(icaos), tol=0.02)
    mismatches = sum(side[i] != cd.is_train(i) for i in icaos)
    check("aircraft whose side changes on a second call", 0, mismatches)
    # crc32('abc123') % 10 = 8 (>= 8 -> test);  crc32('def456') % 10 = 0 (< 8 -> train)
    check("is_train('abc123'), is_train('def456') (hand-computed)", (False, True),
          (cd.is_train("abc123"), cd.is_train("def456")))


def test_cross_validation_never_shares_an_aircraft():
    """In every grouped-CV fold the train and test aircraft sets must be disjoint."""
    rng = np.random.RandomState(0)
    icao = np.repeat(np.arange(60), 20)            # 60 aircraft x 20 points
    y = np.repeat(rng.randint(0, 3, 60), 20)        # one type per aircraft
    from sklearn.model_selection import StratifiedGroupKFold
    overlaps = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=1).split(icao, y, icao):
        overlaps.append(len(set(icao[tr]) & set(icao[te])))
    check("aircraft shared between train and test, per fold", [0] * 5, overlaps)


# ---- model comparison helpers --------------------------------------------- #
def test_cap_per_class():
    y = np.array([0] * 100 + [1] * 5)
    idx = cm.cap_per_class(y, 10, np.random.RandomState(0))
    check("rows kept per class with cap=10 (class 0, class 1)", (10, 5),
          (int((y[idx] == 0).sum()), int((y[idx] == 1).sum())))


def test_flight_majority_vote():
    """Point predictions 1,1,0,1,1 within one flight of true type 1 vote for type 1."""
    fv = cm.flight_votes(["f"] * 5, np.array([1] * 5), np.array([1, 1, 0, 1, 1]))
    check("flight-level predicted type", 1, int(fv["pred"].iloc[0]))


def test_select_types_needs_enough_flights():
    rows = ([["a", "d", 0, "B738"]] * 50 + [["b", "d", 0, "B738"]] * 50 +
            [["c", "d", 0, "B738"]] * 50 + [["e", "d", 0, "RARE"]] * 500)
    df = pd.DataFrame(rows, columns=["icao", "day", "leg", "type"])
    check("types kept with min_flights=3 (RARE has 500 points but 1 flight)",
          ["B738"], cm.select_types(df, min_points=100, min_flights=3))


def test_all_three_models_solve_a_separable_problem():
    """Two classes 10 standard deviations apart: any working classifier scores 100%."""
    rng = np.random.RandomState(0)
    X = np.vstack([rng.normal(0, 1, (300, 5)), rng.normal(10, 1, (300, 5))])
    y = np.array([0] * 300 + [1] * 300)
    for name, (est, cap) in cm.make_models().items():
        pred = cm.fit_predict(est, cap, X, y, X, np.random.RandomState(0))
        check(f"{name} accuracy on perfectly separable data", 1.0, float((pred == y).mean()), tol=0.0)


# ---- runner ---------------------------------------------------------------- #
if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = []
    for name, fn in tests:
        print(f"\n{name}\n  {fn.__doc__.strip() if fn.__doc__ else ''}")
        try:
            fn()
        except Exception:
            failed.append(name)
            if not isinstance(sys.exc_info()[1], AssertionError):
                traceback.print_exc()
    n_ok = sum(c[3] for c in _checks)
    print(f"\n{len(tests) - len(failed)}/{len(tests)} tests passed "
          f"({n_ok}/{len(_checks)} individual checks)")
    sys.exit(1 if failed else 0)
