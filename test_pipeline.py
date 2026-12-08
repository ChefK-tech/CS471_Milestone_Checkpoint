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
import flight_features as ff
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
    d = ff.haversine_km(np.array([LAT0 + 1.0]), np.array([LON0]), LAT0, LON0)[0]
    check("haversine: KCOS to a point 1 deg north (km)", 111.19, d, tol=0.3)


def _frame(rows):
    cols = ["icao", "day", "leg", "t_unix", "lat", "lon", "alt_ft", "gs_kt",
            "track", "vrate_fpm", "type"]
    return pd.DataFrame(rows, columns=cols)


def test_turn_rate_wraps_around_north():
    """Track 350 -> 10 degrees in 10 s is a +20 degree turn = +2.0 deg/s (not -34)."""
    df = _frame([["a", "d", 0, 0, LAT0, LON0, 7000, 100, 350, 0, "B738"],
                 ["a", "d", 0, 10, LAT0, LON0, 7000, 100, 10, 0, "B738"]])
    out = ff.add_features(df)
    check("turn_rate for 350 -> 10 deg over 10 s (deg/s)", 2.0, out["turn_rate"].iloc[1], tol=1e-9)
    check("turn_rate of the first point of a flight", 0.0, out["turn_rate"].iloc[0])


def test_missing_vertical_rate_estimated_from_altitude():
    """Climbing 1,000 ft in 60 s with no reported rate is 1,000 ft/min."""
    df = _frame([["a", "d", 0, 0, LAT0, LON0, 1000, 100, 90, np.nan, "C172"],
                 ["a", "d", 0, 60, LAT0, LON0, 2000, 100, 90, np.nan, "C172"]])
    out = ff.add_features(df)
    check("estimated vrate (ft/min)", 1000.0, out["vrate_fpm"].iloc[1], tol=1e-9)


def test_vertical_rate_estimate_is_capped():
    """100 ft of altitude change in 0.01 s is 600,000 ft/min on paper; it must be capped at 10,000.
    (Uncapped outliers like this ruined the feature's scaling in an earlier version.)"""
    df = _frame([["a", "d", 0, 0.00, LAT0, LON0, 5000, 100, 90, np.nan, "C172"],
                 ["a", "d", 0, 0.01, LAT0, LON0, 5100, 100, 90, np.nan, "C172"]])
    out = ff.add_features(df)
    check("capped vertical-rate estimate (ft/min)", 10000.0, out["vrate_fpm"].iloc[1], tol=1e-9)


def test_duplicate_timestamps_do_not_create_infinite_features():
    """Two points with the same timestamp (dt = 0) used to give infinite vrate -> sklearn crash."""
    df = _frame([["a", "d", 0, 0, LAT0, LON0, 1000, 100, 90, np.nan, "C172"],
                 ["a", "d", 0, 0, LAT0, LON0, 1500, 100, 95, np.nan, "C172"],     # same time
                 ["a", "d", 0, 60, LAT0, LON0, 2500, 100, 95, np.nan, "C172"]])
    out = ff.add_features(df)
    check("all feature values finite", True, bool(np.isfinite(out[ff.POINT_FEATURES].to_numpy()).all()))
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


# ---- flight-level table ---------------------------------------------------- #
def _points(icao, leg, typ, rows):
    """rows: (t, alt_ft, on_ground, gs_kt, track, lat_offset_deg)."""
    return [[icao, "d", leg, 1.0 * t, LAT0 + dlat, LON0, alt, og, gs, trk, 0.0, typ, "N1"]
            for t, alt, og, gs, trk, dlat in rows]


def _flight_df():
    cols = ["icao", "day", "leg", "t_unix", "lat", "lon", "alt_ft", "on_ground", "gs_kt",
            "track", "vrate_fpm", "type", "reg"]
    # flight 0 (B738): on the ground until t=60, liftoff at 6,500 ft / 140 kt, tops out at 10,500 ft
    f0 = _points("a", 0, "B738", [(0, 0, 1, 0, 90, 0), (30, 0, 1, 80, 90, 0),
                                  (60, 6500, 0, 140, 90, 0), (120, 7500, 0, 150, 100, 0),
                                  (180, 8500, 0, 160, 130, 0), (240, 10500, 0, 200, 130, 0.1)])
    # flight 1 (C172, same aircraft, next leg): starts airborne, so no liftoff speed
    f1 = _points("a", 1, "C172", [(0, 6500, 0, 90, 0, 0), (60, 7000, 0, 95, 0, 0),
                                  (120, 7500, 0, 100, 0, 0)])
    return pd.DataFrame(f0 + f1, columns=cols)


def test_category_mapping():
    got = (ff.categorize("B738"), ff.categorize("C172"), ff.categorize("CRJ2"),
           ff.categorize("c17"), ff.categorize("ZZZZ"))
    check("category of B738, C172, CRJ2, c17, unknown code",
          ("Airliner", "Piston", "Regional Jet", "Cargo", "Other"), got)


def test_one_row_per_flight():
    """2 legs of one aircraft -> 2 rows, each with its own type and category."""
    t = ff.flight_table(_flight_df())
    check("rows (one per flight)", 2, len(t))
    check("(type, category) of each flight", [("B738", "Airliner"), ("C172", "Piston")],
          list(zip(t["type"], t["category"])))


def test_flight_features_hand_computed():
    """Flight 0 by hand: liftoff 140 kt; top speed 200; max 10,500 ft = 4,313 ft above the
    6,187 ft field; 6,500 -> 8,500 ft takes 120 s (t=60 -> 180); average climb
    (10,500-6,500) ft / 180 s = 1,333.3 ft/min; heading changes 10 + 30 = 40 deg;
    farthest point 0.1 deg of latitude = 11.12 km."""
    r = ff.flight_table(_flight_df()).iloc[0]
    check("liftoff_gs_kt", 140.0, r["liftoff_gs_kt"], tol=1e-9)
    check("gs_max_kt", 200.0, r["gs_max_kt"], tol=1e-9)
    check("max_agl_ft", 4313.0, r["max_agl_ft"], tol=1e-9)
    check("climb_2000_s", 120.0, r["climb_2000_s"], tol=1e-9)
    check("avg_climb_fpm", 4000 / 180 * 60, r["avg_climb_fpm"], tol=1e-6)
    check("total_turn_deg", 40.0, r["total_turn_deg"], tol=1e-9)
    check("dist_max_km", 11.12, r["dist_max_km"], tol=0.05)


def test_flight_starting_airborne_has_no_liftoff_speed():
    r = ff.flight_table(_flight_df()).iloc[1]
    check("liftoff_gs_kt is missing (NaN) for a track that starts airborne", True,
          bool(np.isnan(r["liftoff_gs_kt"])))
    check("its other features are still computed (gs_max_kt)", 100.0, r["gs_max_kt"], tol=1e-9)


def test_select_classes_needs_enough_flights():
    t = pd.DataFrame({"type": ["B738"] * 3 + ["RARE"], "category": ["Airliner"] * 3 + ["Other"]})
    check("types kept with min_flights=3 (RARE has 1 flight)", ["B738"],
          ff.select_classes(t, "type", 3))


# ---- models ------------------------------------------------------------------ #
def test_all_three_models_solve_a_separable_problem():
    """Two classes 10 standard deviations apart: any working classifier scores 100%."""
    rng = np.random.RandomState(0)
    X = np.vstack([rng.normal(0, 1, (30, 5)), rng.normal(10, 1, (30, 5))])
    y = np.array([0] * 30 + [1] * 30)
    for name, est in cm.make_models().items():
        pred = cm.fit_predict(est, X, y, X)
        check(f"{name} accuracy on perfectly separable flights", 1.0,
              float((pred == y).mean()), tol=0.0)


def test_qda_fits_with_fewer_flights_than_features():
    """A class with 4 flights and 12 features: scikit-learn's QDA refuses, ShrunkQDA must fit."""
    rng = np.random.RandomState(1)
    X = np.vstack([rng.normal(0, 1, (4, 12)), rng.normal(8, 1, (30, 12))])
    y = np.array([0] * 4 + [1] * 30)
    pred = cm.fit_predict(cm.make_models()["QDA"], X, y, X)
    check("QDA accuracy with 4 flights of one class, 12 features", 1.0,
          float((pred == y).mean()), tol=0.0)


def test_missing_features_are_filled_not_crashing():
    X = np.array([[1.0, np.nan], [1.1, 5.0], [9.0, 5.1], [9.2, np.nan]] * 5)
    y = np.array([0, 0, 1, 1] * 5)
    pred = cm.fit_predict(cm.make_models()["LDA"], X, y, X)
    check("predictions made despite NaN inputs", len(y), len(pred))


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
