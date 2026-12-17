"""Measure the kanban fleet's rate-limit herd — READ-ONLY, never writes a board.

The card that asked for the per-card jitter (t_b92fdd59) states its
counter-test as a MEASUREMENT, so this script is that measurement: it reads
the ``task_events`` / ``task_runs`` of every board under the deployment root
and reports

  * the REFUSAL rate per hour, split into calm hours (1-19 spawns/h) and
    burst hours (>=20 spawns/h) — the card's baseline was 37% calm / 98%
    burst;
  * the HERD metric that the jitter is supposed to break: the STANDARD
    DEVIATION of the gap between a quota-wall run's end and the card's next
    attempt, and how many respawns land in the same second. Before the
    jitter every gap was exactly the cooldown (stddev 0) and the respawns
    collided at 1.70 cards/second;
  * the QUOTA-STATE separation that says whether the burst is the cause: the
    refusal rate inside hours whose quota had room versus hours whose quota
    was exhausted, bucketed by the spawns-per-minute inside each hour.

Usage:
    python scripts/kanban_rate_limit_spread.py
    python scripts/kanban_rate_limit_spread.py --root /opt/data/kanban/boards
    python scripts/kanban_rate_limit_spread.py --since-hours 24

The boards are opened ``mode=ro``: this script has no write path at all.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sqlite3
import statistics
import sys
import time

DEFAULT_ROOT = "/opt/data/kanban/boards"

# The hour buckets the card used: a "burst" hour is one where the fleet
# started 20 or more workers.
BURST_SPAWNS_PER_HOUR = 20

# An hour whose refusal density is at or below this is treated as "the quota
# had room"; at or above the upper bound it is "the quota was exhausted".
HEALTHY_HOUR_REFUSAL = 0.05
EXHAUSTED_HOUR_REFUSAL = 0.50


def _boards(root: str) -> list[str]:
    return sorted(glob.glob(os.path.join(root, "*", "kanban.db")))


def _read_board(path: str) -> tuple[collections.Counter[tuple[int, str]], list[tuple[str, str, int, int]]]:
    """``(events per (minute, kind), runs)`` for one board — opened read-only."""
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        conn.row_factory = sqlite3.Row
        per_minute: collections.Counter[tuple[int, str]] = collections.Counter()
        for row in conn.execute(
            "SELECT kind, created_at FROM task_events "
            "WHERE kind IN ('spawned', 'rate_limited') AND created_at IS NOT NULL"
        ):
            per_minute[(row["created_at"] // 60, row["kind"])] += 1
        runs = [
            (r["task_id"], r["outcome"], r["started_at"], r["ended_at"])
            for r in conn.execute(
                "SELECT task_id, outcome, started_at, ended_at FROM task_runs "
                "WHERE ended_at IS NOT NULL AND started_at IS NOT NULL"
            )
        ]
        return per_minute, runs
    finally:
        conn.close()


def _collect(root: str, since: int | None):
    spawns: collections.Counter[int] = collections.Counter()
    refusals: collections.Counter[int] = collections.Counter()
    gaps: list[int] = []
    respawn_seconds: collections.Counter[int] = collections.Counter()
    for path in _boards(root):
        try:
            per_minute, runs = _read_board(path)
        except sqlite3.Error as exc:
            print(f"  ! {path}: {exc}", file=sys.stderr)
            continue
        for (minute, kind), count in per_minute.items():
            if since is not None and minute * 60 < since:
                continue
            if kind == "spawned":
                spawns[minute] += count
            else:
                refusals[minute] += count
        by_task: dict[str, list] = collections.defaultdict(list)
        for task_id, outcome, started_at, ended_at in runs:
            by_task[task_id].append((outcome, started_at, ended_at))
        for task_id, seq in by_task.items():
            for index, (outcome, _started, ended_at) in enumerate(seq):
                if outcome != "rate_limited":
                    continue
                if since is not None and ended_at < since:
                    continue
                for _outcome2, started2, _ended2 in seq[index + 1:]:
                    if started2 >= ended_at:
                        gaps.append(started2 - ended_at)
                        respawn_seconds[started2] += 1
                        break
    return spawns, refusals, gaps, respawn_seconds


def _report(root: str, since: int | None) -> None:
    spawns, refusals, gaps, respawn_seconds = _collect(root, since)

    minutes = set(spawns) | set(refusals)
    hours: dict[int, list[int]] = collections.defaultdict(lambda: [0, 0])
    per_minute: dict[int, list[int]] = collections.defaultdict(lambda: [0, 0])
    for minute in minutes:
        hour = minute // 60
        s = spawns.get(minute, 0)
        r = refusals.get(minute, 0)
        hours[hour][0] += s
        hours[hour][1] += r
        per_minute[minute][0] += s
        per_minute[minute][1] += r

    calm_s = calm_r = burst_s = burst_r = 0
    for hour, (s, r) in hours.items():
        if s >= BURST_SPAWNS_PER_HOUR:
            burst_s += s
            burst_r += r
        elif s:
            calm_s += s
            calm_r += r

    print("== refusal rate ==")
    print(f"  calm hours (1-{BURST_SPAWNS_PER_HOUR - 1} spawns/h): "
          f"{calm_s} spawns | {calm_r} refusals -> {calm_r / max(calm_s, 1):.0%}")
    print(f"  burst hours (>={BURST_SPAWNS_PER_HOUR} spawns/h): "
          f"{burst_s} spawns | {burst_r} refusals -> {burst_r / max(burst_s, 1):.0%}")
    total_s = calm_s + burst_s
    total_r = calm_r + burst_r
    print(f"  total: {total_s} spawns | {total_r} refusals -> {total_r / max(total_s, 1):.0%}")

    print("\n== the herd ==")
    if gaps:
        # The COOLDOWN CLUSTER: the gaps that belong to the retry schedule.
        # The tail (a card that waited for a free slot) is excluded — it would
        # swamp the spread and hide the thing the jitter changes.
        shortest = min(gaps)
        cluster = [g for g in gaps if g < shortest + 600]
        print(f"  respawn gaps: n={len(gaps)}  min={shortest}s  max={max(gaps)}s")
        if cluster:
            print(f"  cooldown cluster: n={len(cluster)}  mean={statistics.mean(cluster):.1f}s  "
                  f"stdev={statistics.pstdev(cluster):.1f}s")
            print("  (the jitter's counter-test: stdev > 0 means the cards no longer")
            print("   come back in the same second; stdev == 0 means the herd is intact)")
        buckets: collections.Counter[int] = collections.Counter()
        for gap in gaps:
            buckets[gap // 60 * 60] += 1
        for bucket in sorted(buckets)[:12]:
            print(f"    gap {bucket:>5}s+ : {buckets[bucket]:6d}")
    else:
        print("  no rate-limited run was followed by a respawn in this window")
    if respawn_seconds:
        collided = sum(n for n in respawn_seconds.values() if n > 1)
        total = sum(respawn_seconds.values())
        print(f"  respawns landing in the same second: {collided} of {total} "
              f"({collided / max(total, 1):.0%})")

    print("\n== quota state vs spawn rate (the burst is NOT the cause) ==")
    for label, low, high in (
        ("hours where the quota had room", 0.0, HEALTHY_HOUR_REFUSAL),
        ("hours where the quota was exhausted", EXHAUSTED_HOUR_REFUSAL, 1.01),
    ):
        agg: dict[int, list[int]] = collections.defaultdict(lambda: [0, 0, 0])
        for hour, (hs, hr) in hours.items():
            if hs < 20:
                continue
            density = hr / max(hs, 1)
            if not (low <= density < high):
                continue
            for minute in range(hour * 60, hour * 60 + 60):
                s, r = per_minute.get(minute, [0, 0])
                if not s:
                    continue
                bucket = min(s, 8)
                agg[bucket][0] += 1
                agg[bucket][1] += s
                agg[bucket][2] += r
        print(f"  {label}:")
        for bucket in sorted(agg):
            n, s, r = agg[bucket]
            print(f"    {bucket if bucket < 8 else '8+':>3} spawns/min: {n:>5} minutes, "
                  f"{s:>6} spawns, {r:>5} refusals -> {r / max(s, 1):>6.1%}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=DEFAULT_ROOT, help="directory holding <board>/kanban.db")
    parser.add_argument("--since-hours", type=float, default=None,
                        help="only measure the last N hours")
    args = parser.parse_args(argv)

    since = None
    if args.since_hours:
        since = int(time.time() - args.since_hours * 3600)
    boards = _boards(args.root)
    if not boards:
        print(f"no board databases under {args.root}", file=sys.stderr)
        return 1
    print(f"boards: {len(boards)}  root: {args.root}"
          + (f"  window: last {args.since_hours}h" if args.since_hours else "  window: all"))
    _report(args.root, since)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
