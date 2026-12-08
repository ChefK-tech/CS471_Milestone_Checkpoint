#!/usr/bin/env python3
"""
Flight-level features for the KCOS departure data: ONE ROW PER FLIGHT.

    cos_departures.py  ->  train.csv / test.csv   (one row per ADS-B point)
    flight_features.py ->  flight_table(points)   (one row per flight)

A flight is (icao, day, leg). Each flight row holds
  * identifiers : icao, day, leg, reg, type, n_points
  * label       : category (Airliner, Regional Jet, Business Jet, Turboprop, Piston,
                  Helicopter, Vintage/Warbird, Cargo, Other), derived from the ICAO
                  type code with TYPE_CATEGORY below
  * features    : the FLIGHT_FEATURES columns, calculated from the flight's points

Per-point quantities (vertical rate filled in from altitude changes, turn rate,
distance from KCOS) are computed first (add_features), then summarised per flight.

Caveats
-------
* ADS-B coverage fades with distance/altitude, so max_agl_ft and dist_max_km partly
  measure how long the aircraft was tracked, not only how it flew.
* Features that cannot be computed for a flight (e.g. liftoff speed when the track
  starts in the air) are NaN. The models fill them with the training-set median.
* Cargo is an operation, not an airframe, so a type code can't identify freighters.
  C17 is the only type mapped to it; extend TYPE_CATEGORY (or key on `reg`) as needed.
"""
import math

import numpy as np
import pandas as pd

from cos_departures import FIELD_ELEV_FT, KCOS

FLIGHT = ["icao", "day", "leg"]          # a flight = one aircraft, one day, one leg
POINT_FEATURES = ["alt_ft", "gs_kt", "vrate_fpm", "dist_km", "turn_rate"]

FLIGHT_FEATURES = [
    "liftoff_gs_kt",      # ground speed at the first airborne point (NaN if track starts airborne)
    "gs_mean_kt",         # mean ground speed while airborne
    "gs_max_kt",          # top ground speed
    "max_agl_ft",         # highest altitude above the field (6,187 ft)
    "climb_2000_s",       # seconds to climb 2,000 ft above the first airborne altitude
    "avg_climb_fpm",      # (max alt - first airborne alt) / time between them
    "vrate_mean_fpm",     # mean vertical rate while airborne
    "vrate_p90_fpm",      # 90th-percentile vertical rate (typical strong climb)
    "dist_max_km",        # farthest distance from KCOS
    "turn_abs_mean_dps",  # mean |turn rate|
    "turn_abs_p95_dps",   # 95th-percentile |turn rate|
    "total_turn_deg",     # sum of |heading changes|
]

TYPE_CATEGORY = {
    # airliners (mainline narrow/wide-body)
    "A320": "Airliner", "B737": "Airliner", "B738": "Airliner", "B739": "Airliner",
    "B38M": "Airliner", "B752": "Airliner",
    # regional jets
    "CRJ1": "Regional Jet", "CRJ2": "Regional Jet", "CRJ7": "Regional Jet",
    "E75L": "Regional Jet",
    # business jets
    "C25A": "Business Jet", "C25B": "Business Jet", "C25C": "Business Jet",
    "C56X": "Business Jet", "C560": "Business Jet", "CL35": "Business Jet",
    "E550": "Business Jet", "E55P": "Business Jet", "EA50": "Business Jet",
    "GLF5": "Business Jet",
    # turboprops
    "PC12": "Turboprop", "B350": "Turboprop", "BE9L": "Turboprop",
    "C441": "Turboprop", "DHC6": "Turboprop",
    # piston
    "C172": "Piston", "C82S": "Piston", "P28A": "Piston", "DA40": "Piston",
    "BE36": "Piston", "BL8": "Piston", "MX2": "Piston",
    # helicopters
    "R44": "Helicopter",
    # vintage / warbirds
    "DC3": "Vintage/Warbird", "B25": "Vintage/Warbird", "T28": "Vintage/Warbird",
    "SB2C": "Vintage/Warbird", "CORS": "Vintage/Warbird", "WCAT": "Vintage/Warbird",
    # cargo
    "C17": "Cargo",
}


def categorize(type_code):
    return TYPE_CATEGORY.get(str(type_code).upper(), "Other")


# --------------------------------------------------------------------------- #
# Per-point features (unchanged from the point-level model)
# --------------------------------------------------------------------------- #
def haversine_km(lat, lon, lat0, lon0):
    p1, p2 = np.radians(lat), math.radians(lat0)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * math.cos(p2) * np.sin(np.radians(lon0 - lon) / 2) ** 2)
    return 12742 * np.arcsin(np.sqrt(a))


def add_features(df):
    """Add vrate_fpm (filled), turn_rate and dist_km to every point; drop unusable points."""
    if "day" not in df.columns:          # single-day files from older versions
        df["day"] = ""
    df = df.sort_values(FLIGHT + ["t_unix"]).copy()
    g = df.groupby(FLIGHT, sort=False)
    # duplicate/out-of-order timestamps (dt <= 0) would divide by zero -> "no estimate"
    dt = g["t_unix"].diff()
    dt = dt.where(dt > 0)

    est_vr = (g["alt_ft"].diff() / dt * 60).clip(-10000, 10000)
    df["vrate_fpm"] = df["vrate_fpm"].fillna(est_vr)

    dtrack = (g["track"].diff() + 180) % 360 - 180
    df["turn_rate"] = (dtrack / dt).clip(-20, 20)

    df["dist_km"] = haversine_km(df["lat"].values, df["lon"].values, *KCOS)

    df["vrate_fpm"] = df["vrate_fpm"].fillna(0)
    df["turn_rate"] = df["turn_rate"].fillna(0)

    df[POINT_FEATURES] = df[POINT_FEATURES].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["type"])
    bad = df[POINT_FEATURES].isna().any(axis=1)
    if bad.any():
        print(f"Note: dropped {int(bad.sum()):,} points with a missing altitude, speed or other feature value")
    return df[~bad]


# --------------------------------------------------------------------------- #
# One row per flight
# --------------------------------------------------------------------------- #
def _flight_row(g):
    """Summarise one flight's points (already sorted by time) into FLIGHT_FEATURES."""
    air = g[g["on_ground"] == 0]
    if air.empty:
        return None
    started_on_ground = bool(g["on_ground"].iloc[0] == 1)
    t_up, alt_up = air["t_unix"].iloc[0], air["alt_ft"].iloc[0]
    alt = air["alt_ft"].to_numpy()
    i_max = int(np.argmax(alt))
    dt_climb = air["t_unix"].iloc[i_max] - t_up
    reached = air[air["alt_ft"] >= alt_up + 2000]
    track = air["track"].to_numpy(dtype=float)
    dtrack = np.abs((np.diff(track) + 180) % 360 - 180)
    turn = air["turn_rate"].abs()
    return {
        "liftoff_gs_kt": air["gs_kt"].iloc[0] if started_on_ground else np.nan,
        "gs_mean_kt": air["gs_kt"].mean(),
        "gs_max_kt": air["gs_kt"].max(),
        "max_agl_ft": alt.max() - FIELD_ELEV_FT,
        "climb_2000_s": reached["t_unix"].iloc[0] - t_up if len(reached) else np.nan,
        "avg_climb_fpm": (alt[i_max] - alt_up) / dt_climb * 60 if dt_climb > 0 else np.nan,
        "vrate_mean_fpm": air["vrate_fpm"].mean(),
        "vrate_p90_fpm": air["vrate_fpm"].quantile(0.9),
        "dist_max_km": g["dist_km"].max(),
        "turn_abs_mean_dps": turn.mean(),
        "turn_abs_p95_dps": turn.quantile(0.95),
        "total_turn_deg": float(np.nansum(dtrack)),
    }


def flight_table(points):
    """Per-point DataFrame (as in train.csv) -> one row per flight with features + category."""
    pts = add_features(points)
    rows = []
    for (icao, day, leg), g in pts.groupby(FLIGHT, sort=False):
        feats = _flight_row(g)
        if feats is None:
            continue
        first = g.iloc[0]
        rows.append({"icao": icao, "day": day, "leg": leg, "reg": first.get("reg"),
                     "type": first["type"], "category": categorize(first["type"]),
                     "n_points": len(g), **feats})
    return pd.DataFrame(rows)


def select_classes(table, target, min_flights):
    """Sorted classes of `target` ('category' or 'type') with at least min_flights flights."""
    n = table[target].value_counts()
    return sorted(n[n >= min_flights].index)
