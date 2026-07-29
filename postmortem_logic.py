"""
postmortem_logic.py
===================
Full postmortem: ARM thresholds × TRIGGER thresholds × OC/2 modes.
Tests whether 20/80 + OC/2 is optimal or better combos exist.

Grid:
  ARM:     15/85, 18/82, 20/80, 22/78, 25/75, 28/72, 30/70
  TRIGGER: 25/75, 30/70, 35/65, 40/60, 45/55
  OC/2:    none, @3%, @5%, @7%
  SL:      fixed 5% (baseline best)
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from multiprocessing import get_context

import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backtest import load_symbol, OVERSOLD, OVERBOUGHT, SL_PCT, PEAK_WIN

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = r"C:/Users/mobil/Downloads/OHCL Downloder/data/futures"
DEFAULT_CATEGORIES = os.path.join(ROOT, "coin_categories.csv")

ARM_GRID = [15.0, 18.0, 20.0, 22.0, 25.0, 28.0, 30.0]
TRIGGER_GRID = [25.0, 30.0, 35.0, 40.0, 45.0]
OC2_GRID = [(False, 0.0), (True, 3.0), (True, 5.0), (True, 7.0)]


def compute_vol_ratio(volume, window=288):
    n = len(volume)
    ratio = np.full(n, np.nan, dtype=np.float64)
    if n <= window:
        return ratio
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(volume, out=csum[1:])
    idx = np.arange(window, n)
    mean_prev = (csum[idx] - csum[idx - window]) / window
    valid = mean_prev > 0
    ratio[idx[valid]] = volume[idx[valid]] / mean_prev[valid]
    return ratio


@njit
def run_backtest_grid(r5, r15, r1h, r4h, O, H, L, C, V, VR, T, ATR,
                      armed_long, armed_short, trigger_long, trigger_short,
                      sl_pct, peak_win, big_candle_pct, use_oc2):
    """Generic backtest with configurable ARM + TRIGGER thresholds + OC/2."""
    N = r5.shape[0]
    trades = np.zeros((N, 7))
    nt = 0
    ready_long = False
    ready_short = False
    in_trade = False
    direction = 0.0
    entry = 0.0
    stoploss = 0.0
    peak = 0.0
    peak_profit = 0.0
    profit_achieved = False

    for i in range(N):
        if np.isnan(r5[i]):
            continue

        rs = np.empty(4)
        rs[0] = r5[i]; rs[1] = r15[i]; rs[2] = r1h[i]; rs[3] = r4h[i]
        avg_valid = True
        s = 0.0
        for t in range(4):
            if np.isnan(rs[t]):
                avg_valid = False
                break
            s += rs[t]

        if avg_valid:
            avg = s / 4.0

            # ARM
            if avg <= armed_long:
                ready_long = True
                ready_short = False
            if avg >= armed_short:
                ready_short = True
                ready_long = False

            # TRIGGER LONG
            if ready_long:
                all_ge = True
                for t in range(4):
                    if rs[t] < trigger_long:
                        all_ge = False
                        break
                if all_ge:
                    if in_trade:
                        exit_p = C[i]
                        if direction == 1.0:
                            pnl = (exit_p - entry) / entry * 100.0
                            reason = 2.0
                        else:
                            pnl = (entry - exit_p) / entry * 100.0
                            reason = 1.0
                        trades[nt, 0] = entry; trades[nt, 1] = exit_p
                        trades[nt, 2] = pnl
                        trades[nt, 3] = 1.0 if profit_achieved else 0.0
                        trades[nt, 4] = direction; trades[nt, 5] = reason
                        trades[nt, 6] = peak_profit
                        nt += 1
                        in_trade = False

                    trigger_open = O[i]
                    trigger_close = C[i]
                    move_pct = abs(trigger_close - trigger_open) / trigger_open * 100.0
                    if use_oc2 and move_pct >= big_candle_pct:
                        entry = (trigger_open + trigger_close) / 2.0
                    else:
                        entry = trigger_close
                    stoploss = entry * (1.0 - sl_pct)
                    peak = entry
                    peak_profit = 0.0
                    profit_achieved = False
                    direction = 1.0
                    in_trade = True
                    ready_long = False

            # TRIGGER SHORT
            if ready_short:
                all_le = True
                for t in range(4):
                    if rs[t] > trigger_short:
                        all_le = False
                        break
                if all_le:
                    if in_trade:
                        exit_p = C[i]
                        if direction == 1.0:
                            pnl = (exit_p - entry) / entry * 100.0
                            reason = 1.0
                        else:
                            pnl = (entry - exit_p) / entry * 100.0
                            reason = 2.0
                        trades[nt, 0] = entry; trades[nt, 1] = exit_p
                        trades[nt, 2] = pnl
                        trades[nt, 3] = 1.0 if profit_achieved else 0.0
                        trades[nt, 4] = direction; trades[nt, 5] = reason
                        trades[nt, 6] = peak_profit
                        nt += 1
                        in_trade = False

                    trigger_open = O[i]
                    trigger_close = C[i]
                    move_pct = abs(trigger_close - trigger_open) / trigger_open * 100.0
                    if use_oc2 and move_pct >= big_candle_pct:
                        entry = (trigger_open + trigger_close) / 2.0
                    else:
                        entry = trigger_close
                    stoploss = entry * (1.0 + sl_pct)
                    peak = entry
                    peak_profit = 0.0
                    profit_achieved = False
                    direction = -1.0
                    in_trade = True
                    ready_short = False

        # Trade management
        if in_trade:
            fav = H[i] if direction == 1.0 else L[i]
            unfav = L[i] if direction == 1.0 else H[i]
            if direction == 1.0:
                if fav > peak:
                    peak = fav
                profit_pct = (fav - entry) / entry * 100.0
            else:
                if fav < peak:
                    peak = fav
                profit_pct = (entry - fav) / entry * 100.0
            if profit_pct > peak_profit:
                peak_profit = profit_pct
            if (not profit_achieved) and peak_profit >= peak_win:
                profit_achieved = True

            if direction == 1.0 and unfav <= stoploss:
                exit_p = stoploss
                pnl = (exit_p - entry) / entry * 100.0
                trades[nt, 0] = entry; trades[nt, 1] = exit_p
                trades[nt, 2] = pnl
                trades[nt, 3] = 1.0 if profit_achieved else 0.0
                trades[nt, 4] = direction; trades[nt, 5] = 0.0
                trades[nt, 6] = peak_profit
                nt += 1; in_trade = False
            elif direction == -1.0 and unfav >= stoploss:
                exit_p = stoploss
                pnl = (entry - exit_p) / entry * 100.0
                trades[nt, 0] = entry; trades[nt, 1] = exit_p
                trades[nt, 2] = pnl
                trades[nt, 3] = 1.0 if profit_achieved else 0.0
                trades[nt, 4] = direction; trades[nt, 5] = 0.0
                trades[nt, 6] = peak_profit
                nt += 1; in_trade = False

    if in_trade:
        exit_p = C[N - 1]
        if direction == 1.0:
            pnl = (exit_p - entry) / entry * 100.0
        else:
            pnl = (entry - exit_p) / entry * 100.0
        trades[nt, 0] = entry; trades[nt, 1] = exit_p
        trades[nt, 2] = pnl
        trades[nt, 3] = 1.0 if profit_achieved else 0.0
        trades[nt, 4] = direction; trades[nt, 5] = 3.0
        trades[nt, 6] = peak_profit
        nt += 1; in_trade = False

    return trades, nt


def apply_peak_pnl(trades):
    if len(trades) == 0:
        return trades
    t = trades.copy()
    win_mask = t[:, 3] == 1.0
    t[win_mask, 2] = t[win_mask, 6]
    return t


def stats(trades):
    if len(trades) == 0:
        return (0, 0.0, 0.0, 0.0, 0.0)
    t = apply_peak_pnl(trades)
    pnl = t[:, 2]
    is_win = t[:, 3]
    eq = 1.0; peak_eq = 1.0; max_dd = 0.0
    for p in pnl:
        eq *= max(1e-12, 1.0 + p / 100.0)
        if eq > peak_eq: peak_eq = eq
        dd = 1.0 - eq / peak_eq
        if dd > max_dd: max_dd = dd
    return (len(t), float(is_win.mean() * 100), float(pnl.sum()),
            float(pnl.mean()), float(max_dd * 100))


def load_categories(path):
    rows = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows[row["symbol"]] = row["category"]
    return rows


def worker(task):
    symbol, category, data_dir, min_days = task
    try:
        data = load_symbol(symbol, data_dir)
        if data is None:
            return None
        t = data["t5_close"]
        days = (float(t[-1]) - float(t[0])) / 86_400_000_000_000.0
        if days < min_days:
            return None
        vr = compute_vol_ratio(data["V"])
        base = (data["r5"], data["r15"], data["r1h"], data["r4h"],
                data["O"], data["H"], data["L"], data["C"], data["V"], vr,
                data["t5_close"], data["ATR"])
        results = {}
        for arm in ARM_GRID:
            armed_long = arm
            armed_short = 100.0 - arm
            for trig in TRIGGER_GRID:
                trigger_long = trig
                trigger_short = 100.0 - trig
                for use_oc2, big_pct in OC2_GRID:
                    tr, n = run_backtest_grid(
                        *base, armed_long, armed_short,
                        trigger_long, trigger_short,
                        SL_PCT, PEAK_WIN, big_pct, use_oc2)
                    key = (arm, trig, "oc2" if use_oc2 else "none", big_pct)
                    results[key] = tr[:n]
        return {"symbol": symbol, "category": category, "days": days, "results": results}
    except Exception as e:
        return {"symbol": symbol, "error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--categories", default=DEFAULT_CATEGORIES)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-days", type=float, default=90.0)
    args = ap.parse_args()

    cats = load_categories(args.categories)
    symbols = []
    for sym, cat in cats.items():
        if cat == "stable":
            continue
        path = os.path.join(args.data_dir, sym, f"{sym}_1m.parquet")
        if os.path.exists(path):
            symbols.append((sym, cat))

    n_configs = len(ARM_GRID) * len(TRIGGER_GRID) * len(OC2_GRID)
    print(f"Postmortem: {len(symbols)} symbols x {n_configs} configs = {len(symbols)*n_configs} backtests")
    t0 = time.time()
    tasks = [(s, c, args.data_dir, args.min_days) for s, c in symbols]
    if args.workers > 1:
        with get_context("spawn").Pool(args.workers) as pool:
            results = list(pool.imap_unordered(worker, tasks, chunksize=1))
    else:
        results = [worker(t) for t in tasks]
    results = [r for r in results if r and "results" in r]
    print(f"Completed in {time.time()-t0:.1f}s | {len(results)} symbols")

    # Aggregate per config
    config_stats = defaultdict(lambda: {"n": 0, "wins": 0, "pnl_sum": 0.0, "pnls": [], "dds": []})
    for r in results:
        for key, trades in r["results"].items():
            if len(trades) == 0:
                continue
            t = apply_peak_pnl(trades)
            pnl = t[:, 2]
            is_win = t[:, 3]
            # per-symbol equity for DD
            eq = 1.0; peak_eq = 1.0; max_dd = 0.0
            for p in pnl:
                eq *= max(1e-12, 1.0 + p / 100.0)
                if eq > peak_eq: peak_eq = eq
                dd = 1.0 - eq / peak_eq
                if dd > max_dd: max_dd = dd
            cs = config_stats[key]
            cs["n"] += len(t)
            cs["wins"] += int(is_win.sum())
            cs["pnl_sum"] += float(pnl.sum())
            cs["pnls"].extend(pnl.tolist())
            cs["dds"].append(max_dd * 100)

    # Print ranking
    print("\n" + "=" * 110)
    print("FULL GRID SEARCH RESULTS — RANKED BY NET P&L")
    print("=" * 110)
    print(f"{'Rank':<5} {'ARM':<6} {'TRIG':<6} {'OC/2':<8} {'Trades':>7} {'Win%':>6} {'Net P&L':>12} {'Avg P&L':>9} {'Med DD':>7} {'Max DD':>7}")
    print("-" * 110)

    ranked = sorted(config_stats.items(), key=lambda x: x[1]["pnl_sum"], reverse=True)
    for rank, (key, cs) in enumerate(ranked, 1):
        arm, trig, oc2_mode, big_pct = key
        oc2_label = f"{big_pct:.0f}%" if oc2_mode == "oc2" else "none"
        win_pct = cs["wins"] / cs["n"] * 100 if cs["n"] > 0 else 0
        avg_pnl = np.mean(cs["pnls"]) if cs["pnls"] else 0
        med_dd = np.median(cs["dds"]) if cs["dds"] else 0
        max_dd = np.max(cs["dds"]) if cs["dds"] else 0
        print(f"{rank:<5} {arm:<6.0f} {trig:<6.0f} {oc2_label:<8} {cs['n']:>7} {win_pct:>5.1f}% "
              f"{cs['pnl_sum']:>+11.0f}% {avg_pnl:>+8.3f}% {med_dd:>6.1f}% {max_dd:>6.1f}%")
        if rank > 40:
            print(f"... ({len(ranked)-40} more)")
            break

    # Highlight current bot config (20/80 + trigger 30/70)
    print("\n" + "=" * 110)
    print("CURRENT BOT CONFIG CHECK: ARM=20/80, TRIGGER=30/70")
    print("=" * 110)
    for oc2_mode, big_pct in OC2_GRID:
        key = (20.0, 30.0, oc2_mode, big_pct)
        if key in config_stats:
            cs = config_stats[key]
            oc2_label = f"{big_pct:.0f}%" if oc2_mode == "oc2" else "none"
            win_pct = cs["wins"] / cs["n"] * 100 if cs["n"] > 0 else 0
            avg_pnl = np.mean(cs["pnls"]) if cs["pnls"] else 0
            med_dd = np.median(cs["dds"]) if cs["dds"] else 0
            print(f"  OC/2={oc2_label:<6} | Trades={cs['n']:>6} | Win={win_pct:.1f}% | "
                  f"Net={cs['pnl_sum']:+.0f}% | Avg={avg_pnl:+.3f}% | MedDD={med_dd:.1f}%")

    # Best per ARM threshold (fixed trigger=30, oc2=none)
    print("\n" + "=" * 80)
    print("BEST ARM THRESHOLD (trigger=30/70, no OC/2)")
    print("=" * 80)
    print(f"{'ARM':<10} {'Trades':>7} {'Win%':>6} {'Net P&L':>12} {'Avg P&L':>9}")
    for arm in ARM_GRID:
        key = (arm, 30.0, "none", 0.0)
        if key in config_stats:
            cs = config_stats[key]
            win_pct = cs["wins"] / cs["n"] * 100 if cs["n"] > 0 else 0
            avg_pnl = np.mean(cs["pnls"]) if cs["pnls"] else 0
            print(f"{arm:.0f}/{100-arm:.0f}    {cs['n']:>7} {win_pct:>5.1f}% {cs['pnl_sum']:>+11.0f}% {avg_pnl:>+8.3f}%")

    # Best per TRIGGER threshold (fixed arm=20, oc2=none)
    print("\n" + "=" * 80)
    print("BEST TRIGGER THRESHOLD (arm=20/80, no OC/2)")
    print("=" * 80)
    print(f"{'TRIG':<10} {'Trades':>7} {'Win%':>6} {'Net P&L':>12} {'Avg P&L':>9}")
    for trig in TRIGGER_GRID:
        key = (20.0, trig, "none", 0.0)
        if key in config_stats:
            cs = config_stats[key]
            win_pct = cs["wins"] / cs["n"] * 100 if cs["n"] > 0 else 0
            avg_pnl = np.mean(cs["pnls"]) if cs["pnls"] else 0
            print(f"{trig:.0f}/{100-trig:.0f}    {cs['n']:>7} {win_pct:>5.1f}% {cs['pnl_sum']:>+11.0f}% {avg_pnl:>+8.3f}%")

    # OC/2 effect for best arm/trigger
    best_arm_trig = ranked[0][0][:2] if ranked else (20.0, 30.0)
    print(f"\n" + "=" * 80)
    print(f"OC/2 EFFECT FOR BEST ARM/TRIG: {best_arm_trig[0]:.0f}/{100-best_arm_trig[0]:.0f} + {best_arm_trig[1]:.0f}/{100-best_arm_trig[1]:.0f}")
    print("=" * 80)
    print(f"{'OC/2':<8} {'Trades':>7} {'Win%':>6} {'Net P&L':>12} {'Avg P&L':>9}")
    for oc2_mode, big_pct in OC2_GRID:
        key = (best_arm_trig[0], best_arm_trig[1], oc2_mode, big_pct)
        if key in config_stats:
            cs = config_stats[key]
            oc2_label = f"{big_pct:.0f}%" if oc2_mode == "oc2" else "none"
            win_pct = cs["wins"] / cs["n"] * 100 if cs["n"] > 0 else 0
            avg_pnl = np.mean(cs["pnls"]) if cs["pnls"] else 0
            print(f"{oc2_label:<8} {cs['n']:>7} {win_pct:>5.1f}% {cs['pnl_sum']:>+11.0f}% {avg_pnl:>+8.3f}%")

    # Save full results
    out = os.path.join(ROOT, "postmortem_logic.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", "trigger", "oc2_mode", "big_pct", "trades", "win_pct",
                    "net_pnl", "avg_pnl", "median_dd", "max_dd"])
        for key, cs in sorted(config_stats.items(),
                              key=lambda x: x[1]["pnl_sum"], reverse=True):
            arm, trig, oc2_mode, big_pct = key
            win_pct = cs["wins"] / cs["n"] * 100 if cs["n"] > 0 else 0
            avg_pnl = np.mean(cs["pnls"]) if cs["pnls"] else 0
            med_dd = np.median(cs["dds"]) if cs["dds"] else 0
            max_dd = np.max(cs["dds"]) if cs["dds"] else 0
            w.writerow([arm, trig, oc2_mode, big_pct, cs["n"], f"{win_pct:.2f}",
                        f"{cs['pnl_sum']:.2f}", f"{avg_pnl:.4f}", f"{med_dd:.2f}", f"{max_dd:.2f}"])
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
