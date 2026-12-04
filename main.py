#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (games with 14 daily visit counts) and writes a ranked
list of at most 10 eligible game ids (< 25,000 visits) most likely to pass
100,000 visits within the 30 days after the snapshot.

Usage (grader / local grade):  python3 -P -s main.py <input.in> <output.out>
Usage (server):                python3 -P -s main.py
    (reads every /input/<id>.in, writes /output/<id>.out)

Method, in brief:
  * Week kind first: a week where nothing breaks out is recognised from the
    platform's own drift (platform growth + the median established game's
    growth). Both below their cuts -> answer the empty list (an empty list
    scores 1 on a no-breakout week and any pick scores 0).
  * One-day spikes and their fading tails are cleaned first (a value over
    3x the series median is dropped, up to three drops), so a flat game
    with one huge day is judged by its true base level, not the spike.
  * Otherwise each eligible game is scored by a strength key that combines
    its daily growth slope (log-linear fit on the cleaned series, capped),
    its recent level, and its staying power (favorites share, session
    length), the last two kept small so they break ties instead of
    outranking growth. Games with too little history for a reliable slope
    are scored by level plus a youth bonus (a new launch already at a
    high daily level reached it fast); an old game with too little
    history is penalised instead. All games compete on one strength
    scale, so a young launch can outrank a flat old game.
  * Only confident picks go out (strength threshold), at most 10, in a
    deterministic order (-strength, id) so two runs write the same bytes.

Standard library only: json, math, os, sys.
"""
import json
import math
import os
import sys

# Week-kind gate cuts, calibrated on the practice gap midpoints: none
# weeks show est <= 0.806 / plat <= 1.061, breakout weeks est >= 0.896 /
# plat >= 1.088. EST_CUT sits at the est gap midpoint (0.85); PLAT_CUT
# stays permissive at 1.10 because the plat gap is narrow (0.027) and
# plat is only a corroborating vote — est carries the discrimination.
SLOPE_WEIGHT = 10.0
EST_CUT = 0.85
PLAT_CUT = 1.10
NZ_MIN = 5
MAX_PICKS = 10
ELIGIBLE_MAX = 25000
FAV_WEIGHT = 5.0
SESSION_WEIGHT = 0.03
SLOPE_CAP = 0.2
STRENGTH_CUT = 8.25
YOUNG_AGE = 14
YOUNG_BONUS = 0.5


def clamp(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def load_snapshot(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def clean_daily(raw):
    out = []
    for v in raw or []:
        try:
            iv = int(v)
        except (TypeError, ValueError):
            iv = 0
        out.append(iv if iv > 0 else 0)
    return out


def mean(xs):
    return (sum(xs) / len(xs)) if xs else 0.0


def log_slope(days, vals):
    """Least-squares slope of log(value+1) against day index, over the
    nonzero points. Returns (slope, n_points) or (None, 0)."""
    pts = [(d, math.log(v + 1.0)) for d, v in zip(days, vals) if v > 0]
    n = len(pts)
    if n < 2:
        return None, 0
    md = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    num = 0.0
    den = 0.0
    for d, y in pts:
        num += (d - md) * (y - my)
        den += (d - md) * (d - md)
    if den <= 0:
        return None, 0
    return num / den, n


def median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def clean_spikes(days, vals):
    """Drop one-day spikes and their decaying tails: a value is a spike
    when it is more than 3x the median of the series that remains. Drop
    at most three such values, and never leave fewer than three points,
    so a steady grower (whose max is ~2x its median) is untouched while
    a flat game with one huge day plus a fading tail is reduced to its
    true base level."""
    nd = list(days)
    nv = list(vals)
    for _ in range(3):
        if len(nv) <= 3:
            break
        med = median(nv)
        if med <= 0:
            break
        top = max(nv)
        if top <= 3.0 * med:
            break
        nd2 = []
        nv2 = []
        for d, v in zip(nd, nv):
            if v == top:
                continue
            nd2.append(d)
            nv2.append(v)
        nd, nv = nd2, nv2
    return nd, nv


def game_signal(g):
    """Return (reliable, strength, level, slope) for one eligible game."""
    d = clean_daily(g.get("daily_visits"))
    nz = sum(1 for v in d if v > 0)
    days = list(range(len(d)))
    kd, kv = clean_spikes(days, d)
    slope, _n = log_slope(kd, kv)
    if slope is not None:
        slope = clamp(slope, -SLOPE_CAP, SLOPE_CAP)
    # Recent level: mean of the last three days of the cleaned series.
    tail = kv[-3:] if kv else []
    level = mean(tail)
    visits = g.get("visits") or 0
    try:
        visits = int(visits)
    except (TypeError, ValueError):
        visits = 0
    favs = g.get("favorites") or 0
    try:
        favs = int(favs)
    except (TypeError, ValueError):
        favs = 0
    fav_ratio = (favs / visits) if visits > 0 else 0.0
    # Winsorize the retention signals: a few games carry extreme
    # favorites shares or session lengths, and an uncapped linear term
    # lets those outliers outrank growth. Cap both so they break ties
    # instead of dominating the strength key.
    fav_ratio = min(fav_ratio, 0.08)
    try:
        sess = float(g.get("avg_session_min") or 0.0)
    except (TypeError, ValueError):
        sess = 0.0
    sess = min(sess, 25.0)
    try:
        age = int(g.get("days_since_release") or 0)
    except (TypeError, ValueError):
        age = 0
    reliable = (nz >= NZ_MIN) and (slope is not None)
    if reliable:
        strength = (SLOPE_WEIGHT * slope + math.log(level + 1.0)
                    + FAV_WEIGHT * fav_ratio + SESSION_WEIGHT * sess)
    else:
        # Too little history for a slope: level only, plus a youth bonus.
        # A new launch already at a high daily level reached it fast, so
        # its level counts for more than an old game's same level; an old
        # game with too little history is penalised instead. A young game
        # whose few days are already declining gets no youth bonus: a
        # fading launch is not a breakout, however high its level.
        # A single day of history gets no youth bonus either: one day
        # cannot tell a launch from a spike, and in the practice data
        # every one-day game sits below the pick cut with or without it.
        if slope is not None and slope < 0:
            youth = 0.0
        elif nz < 2:
            youth = 0.0
        else:
            youth = YOUNG_BONUS * math.log(YOUNG_AGE / age) if age > 0 else 0.0
        strength = math.log(level + 1.0) + youth
    return reliable, strength, level, slope


def platform_growth(games):
    """Ratio of the platform's total daily visits in the last half of the
    window to the first half, over all games. Each game is split on its
    own length, so a snapshot mixing series lengths still splits every
    game at its own midpoint (on uniform 14-day data this is identical
    to splitting on the shared length)."""
    if not games:
        return 1.0
    first = 0
    last = 0
    for g in games:
        d = clean_daily(g.get("daily_visits"))
        if len(d) < 2:
            continue
        half = len(d) // 2
        first += sum(d[:half])
        last += sum(d[half:])
    return (last / first) if first > 0 else 1.0


def established_growth(games):
    """Median growth of established games (released >= 14 days ago):
    mean of the last three daily counts over mean of the first three.
    Falls back to the platform growth when no established game qualifies."""
    grows = []
    for g in games:
        try:
            age = int(g.get("days_since_release") or 0)
        except (TypeError, ValueError):
            age = 0
        if age < 14:
            continue
        d = clean_daily(g.get("daily_visits"))
        if len(d) < 3:
            continue
        f3 = mean(d[:3])
        l3 = mean(d[-3:])
        if f3 > 0:
            grows.append(l3 / f3)
    if not grows:
        return platform_growth(games)
    grows.sort()
    return grows[len(grows) // 2]


def rank_games(games):
    """Return the ranked list of game ids for one snapshot."""
    seen = set()
    eligible = []
    for g in games or []:
        gid = g.get("id")
        if not isinstance(gid, str) or gid in seen:
            continue
        seen.add(gid)
        try:
            visits = int(g.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        if visits < 0 or visits >= ELIGIBLE_MAX:
            continue
        eligible.append(g)
    if not eligible:
        return []
    est = established_growth(games)
    plat = platform_growth(games)
    if est < EST_CUT and plat < PLAT_CUT:
        return []
    strong = []
    for g in eligible:
        _reliable, strength, _level, _slope = game_signal(g)
        if strength >= STRENGTH_CUT:
            strong.append((-strength, g["id"]))
    strong.sort()
    return [gid for _k, gid in strong[:MAX_PICKS]]


def run_one(in_path, out_path):
    snap = load_snapshot(in_path)
    games = snap.get("games") if isinstance(snap, dict) else None
    if games is None and isinstance(snap, list):
        games = snap
    ranked = rank_games(games or [])
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    if len(argv) >= 3:
        run_one(argv[1], argv[2])
        return 0
    in_dir = "/input"
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(os.listdir(in_dir)) if os.path.isdir(in_dir) else []
    for name in names:
        if not name.endswith(".in"):
            continue
        cid = name[:-3]
        run_one(os.path.join(in_dir, name),
                os.path.join(out_dir, cid + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
