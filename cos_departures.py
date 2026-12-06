#!/usr/bin/env python3
"""
Stream one or more days of adsb.lol globe_history data and keep ONLY flights
that departed from Colorado Springs (KCOS). Each ~4 GB day is read straight off
the network and never stored; only matching flights are kept (a few MB/day).
All days are then combined and split 80/20 by aircraft.

    python cos_departures.py 2026-09-18                           # one day
    python cos_departures.py 2026-09-18 2026-09-20 2026-09-25     # specific days
    python cos_departures.py 2026-09-18 --end 2026-10-02          # a date range
    python cos_departures.py 2026-09-18 --end 2026-10-02 --radius-km 6

Outputs in ./cos_out/ :
    days/<day>.csv      one cached file per day (finished days are skipped on rerun,
                        so an interrupted run resumes where it stopped)
    departures.csv      all requested days combined
    train.csv/test.csv  80/20 split BY AIRCRAFT across all days (an aircraft that
                        flies on several days stays entirely in train or test)

More days = more flights: expect roughly the same number of KCOS departures per
day, so 14 days is ~14x the data. Each day is ~4 GB of download traffic; days
with no release are skipped with a warning.

Trace point layout (readsb): [secs_after_timestamp, lat, lon, alt_baro_ft|"ground",
gs_kt, track, flags, vrate_fpm, ...]. flags bit 1 (value 2) marks the start of a
new leg (flight) within the aircraft's day.

A "departure" = a leg whose first point is within --radius-km of KCOS, on the
ground or below ~1,500 ft AGL, and which later climbs at least 2,000 ft.
Flights are identified by (icao, day, leg).
"""
import argparse
import csv
import gzip
import io
import json
import math
import os
import tarfile
import urllib.error
import urllib.request
import zlib
from datetime import date, timedelta
from pathlib import Path

REPO = "adsblol/globe_history_2026"
KCOS = (38.80581, -104.70076)
FIELD_ELEV_FT = 6187
FIELDS = ["icao", "day", "reg", "type", "leg", "t_unix", "lat", "lon", "alt_ft",
          "on_ground", "gs_kt", "track", "vrate_fpm"]


def tag_for(day):
    return f"v{day.replace('-', '.')}-planes-readsb-prod-0"


def req(url, accept="application/vnd.github+json"):
    h = {"Accept": accept, "User-Agent": "cos-departures"}
    if os.environ.get("GITHUB_TOKEN"):
        h["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    return urllib.request.Request(url, headers=h)


def list_parts(tag):
    url = f"https://api.github.com/repos/{REPO}/releases/tags/{tag}"
    with urllib.request.urlopen(req(url)) as r:
        rel = json.load(r)
    parts = sorted((a["name"], a["browser_download_url"]) for a in rel["assets"] if ".tar" in a["name"])
    if not parts:
        raise SystemExit(f"No .tar assets in {tag}: {[a['name'] for a in rel['assets']]}")
    return parts


class ChainedHTTP(io.RawIOBase):
    """Read several HTTP downloads back-to-back as one byte stream."""

    def __init__(self, urls):
        self.urls, self.i, self.r, self.total = list(urls), 0, None, 0

    def readable(self):
        return True

    def readinto(self, b):
        while True:
            if self.r is None:
                if self.i >= len(self.urls):
                    return 0
                self.r = urllib.request.urlopen(req(self.urls[self.i], "application/octet-stream"))
                self.i += 1
            n = self.r.readinto(b)
            if n:
                self.total += n
                return n
            self.r.close()
            self.r = None


def km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 12742 * math.asin(math.sqrt(a))


def alt_of(p):
    a = p[3]
    return None if a is None else (0 if a == "ground" else a)


def split_legs(trace):
    legs, cur = [], []
    for p in trace:
        if cur and (p[6] & 2):
            legs.append(cur)
            cur = []
        cur.append(p)
    if cur:
        legs.append(cur)
    return legs


def is_cos_departure(leg, radius_km):
    first = leg[0]
    if first[1] is None or km(first[1], first[2], *KCOS) > radius_km:
        return False
    a0 = alt_of(first)
    if a0 is None:
        return False
    ref = FIELD_ELEV_FT if first[3] == "ground" else a0
    if first[3] != "ground" and a0 > FIELD_ELEV_FT + 1500:
        return False
    alts = [alt_of(p) for p in leg if alt_of(p) is not None]
    return bool(alts) and max(alts) >= ref + 2000


def rows_for(doc, radius_km, day=""):
    icao, reg, typ = doc.get("icao"), doc.get("r"), doc.get("t")
    base = doc.get("timestamp", 0)
    for n, leg in enumerate(split_legs(doc.get("trace", []))):
        if not is_cos_departure(leg, radius_km):
            continue
        for p in leg:
            a = alt_of(p)
            yield [icao, day, reg, typ, n, round(base + p[0], 1), p[1], p[2],
                   a, int(p[3] == "ground"), p[4], p[5], p[7]]


def read_doc(data):
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return json.loads(data)


def scan_tar(tar, day, writer, radius_km, stream=None):
    """Scan an open (streaming) tarfile; write KCOS departure rows. Returns (seen, kept)."""
    seen = kept = 0
    for m in tar:
        if not (m.isfile() and os.path.basename(m.name).startswith("trace_full_")):
            continue
        seen += 1
        try:
            doc = read_doc(tar.extractfile(m).read())
        except Exception:
            continue
        n = 0
        for row in rows_for(doc, radius_km, day):
            writer.writerow(row)
            n += 1
        kept += bool(n)
        if seen % 5000 == 0:
            gib = f", {stream.total / 2**30:.2f} GiB read" if stream else ""
            print(f"    {seen} aircraft scanned, {kept} with KCOS departures{gib}", flush=True)
    return seen, kept


def process_day(day, radius_km, out_csv):
    """Download+filter one day into out_csv. Returns False if the day has no release."""
    try:
        parts = list_parts(tag_for(day))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            print(f"  {day}: no release found, skipping")
            return False
        raise
    print(f"  {day}: streaming {len(parts)} part(s)")
    stream = ChainedHTTP([u for _, u in parts])
    tmp = out_csv.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f, \
            tarfile.open(fileobj=io.BufferedReader(stream, 1 << 20), mode="r|*") as tar:
        w = csv.writer(f)
        w.writerow(FIELDS)
        seen, kept = scan_tar(tar, day, w, radius_km, stream)
    tmp.replace(out_csv)          # only a finished day gets its final name
    print(f"  {day}: {seen} aircraft scanned, {kept} with KCOS departures")
    return True


def is_train(icao):
    """Deterministic 80/20 split by aircraft (same aircraft -> same side on every day)."""
    return zlib.crc32(icao.encode()) % 10 < 8


def combine_and_split(day_files, out):
    flights = {"train": set(), "test": set()}
    with open(out / "departures.csv", "w", newline="") as fa, \
            open(out / "train.csv", "w", newline="") as ft, \
            open(out / "test.csv", "w", newline="") as fe:
        wa, wt, we = csv.writer(fa), csv.writer(ft), csv.writer(fe)
        for w in (wa, wt, we):
            w.writerow(FIELDS)
        for path in day_files:
            with open(path, newline="") as f:
                r = csv.reader(f)
                next(r)
                for row in r:
                    wa.writerow(row)
                    side = "train" if is_train(row[0]) else "test"
                    (wt if side == "train" else we).writerow(row)
                    flights[side].add((row[0], row[1], row[4]))   # icao, day, leg
    return flights


def date_range(start, end):
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    if d1 < d0:
        raise SystemExit("--end must not be before the first day")
    return [(d0 + timedelta(n)).isoformat() for n in range((d1 - d0).days + 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("days", nargs="+", help="one or more days, YYYY-MM-DD")
    ap.add_argument("--end", help="with a single start day: fetch every day from it to this one")
    ap.add_argument("--radius-km", type=float, default=8.0)
    ap.add_argument("--out", default="cos_out")
    ap.add_argument("--refresh", action="store_true",
                    help="re-download days that are already cached")
    args = ap.parse_args()

    days = date_range(args.days[0], args.end) if args.end else sorted(set(args.days))
    out = Path(args.out)
    (out / "days").mkdir(parents=True, exist_ok=True)

    done = []
    for day in days:
        f = out / "days" / f"{day}.csv"
        if f.exists() and not args.refresh:
            print(f"  {day}: cached, skipping download")
            done.append(f)
        elif process_day(day, args.radius_km, f):
            done.append(f)
    if not done:
        raise SystemExit("No days were available.")

    flights = combine_and_split(done, out)
    n_tr, n_te = len(flights["train"]), len(flights["test"])
    print(f"\n{len(done)} day(s) combined")
    print(f"Train: {n_tr} flights from {len({k[0] for k in flights['train']})} aircraft -> {out / 'train.csv'}")
    print(f"Test:  {n_te} flights from {len({k[0] for k in flights['test']})} aircraft -> {out / 'test.csv'}")
    print(f"All:   {out / 'departures.csv'}")


if __name__ == "__main__":
    main()
