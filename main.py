#!/usr/bin/env python3
"""Undervisited Radar: Rank the Next Roblox Breakout (make.fun program/v1).

Reads one snapshot of Roblox game records from /input/<id>.in and writes a
ranked shortlist of game ids to /output/<id>.out ({"ranked": [...]}), at most
10 ids, each an eligible game (under 25,000 total visits) expected to pass
100,000 visits within the 30 days after the snapshot, likeliest first.

Method (calibrated on the kit's 12 public practice snapshots):
  1. Fit a log-linear trend to each game's 14 daily visit counts, dropping
     isolated one-day spikes (a huge day that fades within days is the
     dominant false signal). The fit gives a growth slope and a current
     level; the residual scatter around the fit measures how clean the
     trend is.
  2. Score each eligible game by projected breakout strength:
         level * exp(10 * slope)
           * (1 + 10 * min(favorites/visits, 0.08))
           * (min(avg_session_min, 25) / 15) ** 0.5
     Growth is the main signal; favorites share and session length are
     capped staying-power multipliers (a game's staying power shows,
     noisily, in both). Games with a noisy fit (residual SD > 0.35),
     no positive growth, or fewer than 5 nonzero days are left out.
  3. Read the week's kind from the established games (>= 25,000 visits):
     their median daily-visits growth (last 7 days vs first 7) separates
     viral (>= 1.15), normal (>= 0.99) and quiet weeks from weeks where
     nothing breaks out (< 0.89 with flat platform growth). The list
     length follows the expected number of breakouts (viral 10, normal 6,
     quiet 3); on a no-breakout week the answer is the empty list, which
     is the only passing answer there.
  4. If the filters leave fewer candidates than the list length, relax
     them (first the scatter cap, then the positive-growth requirement)
     so a breakout week always names its best candidates.

Pure Python standard library. No randomness, no network, no clock use:
the same input always produces the same bytes. Runs in well under the
2-second per-case cap (a few hundred games, 14 numbers each).
"""

import json
import math
import os
import sys

ELIGIBLE_VISITS = 25000

# Calibrated constants (see the build notes; fitted on the 12 practice
# snapshots, 3 each of quiet / normal / viral / no-breakout weeks).
SLOPE_WEIGHT = 10.0        # exp() weight on the daily log-growth slope
FAV_WEIGHT = 10.0          # multiplier weight on the favorites share
FAV_CAP = 0.08             # favorites share above this counts no more
SESS_REF = 15.0            # session-length reference (minutes)
SESS_CAP = 25.0            # session length above this counts no more
SESS_POWER = 0.5
MAX_RESID_SD = 0.35        # log-fit scatter cap: above it the trend is a spike
MIN_NONZERO_DAYS = 5       # games with fewer nonzero days are launch noise
OUTLIER_LOG = 0.8          # a day this far above its fit is a spike, drop it
OUTLIER_SD = 2.5           # ... or this many residual SDs above the fit
MAX_OUTLIER_DROPS = 4

# Week-kind cutoffs on the established games' median growth (last 7 days
# over first 7). Practice ranges: viral 1.20-1.25, normal 1.00-1.03,
# quiet 0.92-0.97, no-breakout 0.84-0.87.
VIRAL_CUT = 1.15
NORMAL_CUT = 0.99
NONE_CUT = 0.89
NONE_PLAT_CUT = 1.10       # platform growth must also be flat for "none"

K_VIRAL = 10
K_NORMAL = 6
K_QUIET = 3


def robust_fit(daily):
    """Log-linear fit of daily visits, dropping isolated spike days.

    Returns (slope, level, resid_sd, n_nonzero): slope is the per-day
    log-growth rate, level the fitted visits on the last day, resid_sd
    the scatter of log-counts around the fitted line.
    """
    pts = [(i, math.log(x)) for i, x in enumerate(daily) if x > 0]
    n_nonzero = len(pts)
    if n_nonzero == 0:
        return 0.0, 0.0, 0.0, 0
    if n_nonzero == 1:
        return 0.0, float(daily[pts[0][0]]), 0.0, 1

    work = list(pts)
    for _ in range(MAX_OUTLIER_DROPS):
        if len(work) < 3:
            break
        slope, intercept = _fit_line(work)
        resid = [(y - (intercept + slope * x), x) for x, y in work]
        sd = _resid_sd(resid)
        worst, worst_x = max(resid)
        if worst > max(OUTLIER_LOG, OUTLIER_SD * sd) and len(work) > 3:
            work = [(x, y) for x, y in work if x != worst_x]
            continue
        break

    slope, intercept = _fit_line(work)
    level = math.exp(intercept + slope * (len(daily) - 1))
    resid = [y - (intercept + slope * x) for x, y in work]
    return slope, level, _resid_sd([(r, 0) for r in resid]), n_nonzero


def _fit_line(pts):
    n = len(pts)
    mx = sum(x for x, _ in pts) / n
    my = sum(y for _, y in pts) / n
    den = sum((x - mx) ** 2 for x, _ in pts)
    if den == 0:
        return 0.0, my
    slope = sum((x - mx) * (y - my) for x, y in pts) / den
    return slope, my - slope * mx


def _resid_sd(resid):
    vals = [r for r, _ in resid]
    if len(vals) <= 2:
        return 0.0
    return (sum(r * r for r in vals) / (len(vals) - 2)) ** 0.5


def week_kind(games):
    """Infer the week's kind from established games' growth.

    Returns (k, is_none): k is the list length to aim for.
    """
    ratios = []
    total_first = 0.0
    total_last = 0.0
    for g in games:
        daily = g.get("daily_visits") or []
        if len(daily) < 7:
            continue
        first = sum(daily[:7]) / 7.0
        last = sum(daily[-7:]) / 7.0
        total_first += first
        total_last += last
        if (g.get("visits") or 0) >= ELIGIBLE_VISITS and first > 0:
            ratios.append(last / first)
    if not ratios:
        # No established games at all: fall back to platform growth
        # alone (a flat platform with no big games is a no-breakout week).
        plat = (total_last / total_first) if total_first > 0 else 1.0
        if plat < NONE_PLAT_CUT:
            return 0, True
        return K_QUIET, False
    ratios.sort()
    est = ratios[len(ratios) // 2]
    plat = (total_last / total_first) if total_first > 0 else 1.0
    if est < NONE_CUT and plat < NONE_PLAT_CUT:
        return 0, True
    if est >= VIRAL_CUT:
        return K_VIRAL, False
    if est >= NORMAL_CUT:
        return K_NORMAL, False
    return K_QUIET, False


def strength_key(g, slope, level):
    """Breakout-strength key from a fitted trend (slope may be 0, in which
    case the growth term drops out)."""
    visits = max(0, g.get("visits") or 0)
    fav = (g.get("favorites") or 0) / visits if visits > 0 else 0.0
    sess = g.get("avg_session_min") or 0.0
    return (
        level
        * math.exp(SLOPE_WEIGHT * slope)
        * (1.0 + FAV_WEIGHT * min(fav, FAV_CAP))
        * (min(sess, SESS_CAP) / SESS_REF) ** SESS_POWER
    )


def score_game(g):
    """Breakout-strength key for one eligible game, or None to skip it.

    Returns (key, slope, level, resid_sd, n_nonzero) or None.
    """
    daily = g.get("daily_visits") or []
    visits = g.get("visits") or 0
    if visits >= ELIGIBLE_VISITS or not daily:
        return None
    slope, level, sd, nz = robust_fit(daily)
    if nz < MIN_NONZERO_DAYS or sd > MAX_RESID_SD or slope <= 0 or level <= 0:
        return None
    return (strength_key(g, slope, level), slope, level, sd, nz)


def rank_games(games, k):
    """Top-k eligible game ids by breakout strength, with relaxations."""
    seen_ids = set()
    eligible = []
    for g in games:
        gid = g.get("id")
        if gid is None or gid in seen_ids:
            continue
        seen_ids.add(gid)
        visits = g.get("visits") or 0
        if visits < 0:
            continue  # invalid record: negative total visits
        if visits < ELIGIBLE_VISITS:
            eligible.append(g)
    if k <= 0 or not eligible:
        return []

    # Pass 1: strict filters (clean trend, positive growth, enough history).
    scored = []
    for g in eligible:
        s = score_game(g)
        if s is not None:
            scored.append((s[0], g["id"]))
    if len(scored) >= k:
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [gid for _, gid in scored[:k]]

    # Pass 2: relax the scatter cap (a real trend buried in noise).
    keep = {gid for _, gid in scored}
    for g in eligible:
        if g["id"] in keep:
            continue
        daily = g.get("daily_visits") or []
        slope, level, _sd, nz = robust_fit(daily)
        if nz < MIN_NONZERO_DAYS or slope <= 0 or level <= 0:
            continue
        scored.append((strength_key(g, slope, level), g["id"]))
    if len(scored) >= k:
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [gid for _, gid in scored[:k]]

    # Pass 3: any game with a level at all, ranked by level and staying
    # power (a flat week still has a best guess; an empty list would
    # score 0 on a breakout week).
    have = {gid for _, gid in scored}
    for g in eligible:
        if g["id"] in have:
            continue
        daily = g.get("daily_visits") or []
        _slope, level, _sd, _nz = robust_fit(daily)
        if level <= 0:
            continue
        scored.append((strength_key(g, 0.0, level), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:k]]


def find_case():
    """Locate the case input under /input (the grader mounts exactly one
    <id>.in there) or from the command line for local runs.

    Returns (case_id, input_path, output_path).
    """
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
        case_id = os.path.splitext(os.path.basename(in_path))[0]
        return case_id, in_path, out_path
    input_dir = "/input"
    names = sorted(os.listdir(input_dir)) if os.path.isdir(input_dir) else []
    ins = [n for n in names if n.endswith(".in")]
    if not ins:
        raise SystemExit("no .in file under /input")
    case_id = ins[0][:-3]
    return case_id, os.path.join(input_dir, ins[0]), os.path.join(
        "/output", case_id + ".out"
    )


def main():
    case_id, in_path, out_path = find_case()
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    if isinstance(snapshot, list):
        games = snapshot
    elif isinstance(snapshot, dict):
        games = snapshot.get("games") or []
    else:
        games = []
    if not isinstance(games, list):
        games = []
    k, _is_none = week_kind(games)
    picks = rank_games(games, k)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}, separators=(",", ":")))
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
