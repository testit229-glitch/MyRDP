"""
signal_analysis.py
==================
Point 1: Volume-based ARM/TRIGGER analysis — can volume improve the logic?
Point 2: OC/2 entry for trigger candles with 5%+ price change.

Uses the recommended baseline: 20/80 armed thresholds, fixed 5% SL.

Each worker loads a symbol once, then runs:
  - Baseline backtest (entry = close) with signal metadata capture
  - OC/2 backtest (entry = OC/2 when trigger candle |move| >= threshold)
"""
from __future__ import annotations

import argparse
import csv
import math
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

ARMED_LONG = 20.0
ARMED_SHORT = 80.0
BIG_CANDLE_PCT = 5.0
VOL_WINDOW = 288  # 24h of 5m bars


def compute_vol_ratio(volume: np.ndarray, window: int = VOL_WINDOW) -> np.ndarray:
    """Current 5m volume / mean of previous `window` 5m volumes."""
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


# ----------------------------------------------------------------------------
# Extended backtest kernel: captures trigger metadata + supports OC/2 entry.
# trades columns:
#   0:entry 1:exit 2:pnl% 3:is_win 4:direction 5:reason 6:peak_profit%
#   7:close_ns 8:trig_open 9:trig_close 10:trig_move_pct
#   11:arm_vol_ratio 12:trig_vol_ratio
# ----------------------------------------------------------------------------
@njit
def run_backtest_ext(r5, r15, r1h, r4h, O, H, L, C, V, VR, T, ATR,
                     armed_long, armed_short, oversold, overbought,
                     sl_pct, peak_win, big_candle_pct, use_oc2):
    N = r5.shape[0]
    trades = np.zeros((N, 13))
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
    last_arm_vr = 0.0

    cur_trig_open = 0.0
    cur_trig_close = 0.0
    cur_trig_move = 0.0
    cur_arm_vr = 0.0
    cur_trig_vr = 0.0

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
            vr = VR[i] if not np.isnan(VR[i]) else 0.0

            # ARM
            if avg <= armed_long:
                if not ready_long:
                    ready_long = True
                    ready_short = False
                    last_arm_vr = vr
            if avg >= armed_short:
                if not ready_short:
                    ready_short = True
                    ready_long = False
                    last_arm_vr = vr

            # TRIGGER LONG
            if ready_long:
                all_ge = True
                for t in range(4):
                    if rs[t] < oversold:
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
                        trades[nt, 6] = peak_profit; trades[nt, 7] = T[i]
                        trades[nt, 8] = cur_trig_open; trades[nt, 9] = cur_trig_close
                        trades[nt, 10] = cur_trig_move; trades[nt, 11] = cur_arm_vr
                        trades[nt, 12] = cur_trig_vr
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
                    cur_trig_open = trigger_open
                    cur_trig_close = trigger_close
                    cur_trig_move = move_pct
                    cur_arm_vr = last_arm_vr
                    cur_trig_vr = vr

            # TRIGGER SHORT
            if ready_short:
                all_le = True
                for t in range(4):
                    if rs[t] > overbought:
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
                        trades[nt, 6] = peak_profit; trades[nt, 7] = T[i]
                        trades[nt, 8] = cur_trig_open; trades[nt, 9] = cur_trig_close
                        trades[nt, 10] = cur_trig_move; trades[nt, 11] = cur_arm_vr
                        trades[nt, 12] = cur_trig_vr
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
                    cur_trig_open = trigger_open
                    cur_trig_close = trigger_close
                    cur_trig_move = move_pct
                    cur_arm_vr = last_arm_vr
                    cur_trig_vr = vr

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
                trades[nt, 6] = peak_profit; trades[nt, 7] = T[i]
                trades[nt, 8] = cur_trig_open; trades[nt, 9] = cur_trig_close
                trades[nt, 10] = cur_trig_move; trades[nt, 11] = cur_arm_vr
                trades[nt, 12] = cur_trig_vr
                nt += 1; in_trade = False
            elif direction == -1.0 and unfav >= stoploss:
                exit_p = stoploss
                pnl = (entry - exit_p) / entry * 100.0
                trades[nt, 0] = entry; trades[nt, 1] = exit_p
                trades[nt, 2] = pnl
                trades[nt, 3] = 1.0 if profit_achieved else 0.0
                trades[nt, 4] = direction; trades[nt, 5] = 0.0
                trades[nt, 6] = peak_profit; trades[nt, 7] = T[i]
                trades[nt, 8] = cur_trig_open; trades[nt, 9] = cur_trig_close
                trades[nt, 10] = cur_trig_move; trades[nt, 11] = cur_arm_vr
                trades[nt, 12] = cur_trig_vr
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
        trades[nt, 6] = peak_profit; trades[nt, 7] = T[N - 1]
        trades[nt, 8] = cur_trig_open; trades[nt, 9] = cur_trig_close
        trades[nt, 10] = cur_trig_move; trades[nt, 11] = cur_arm_vr
        trades[nt, 12] = cur_trig_vr
        nt += 1; in_trade = False

    return trades, nt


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
        common_args = (data["r5"], data["r15"], data["r1h"], data["r4h"],
                       data["O"], data["H"], data["L"], data["C"], data["V"], vr,
                       data["t5_close"], data["ATR"],
                       ARMED_LONG, ARMED_SHORT, OVERSOLD, OVERBOUGHT,
                       SL_PCT, PEAK_WIN)
        # Baseline (entry = close)
        tb, nb = run_backtest_ext(*common_args, BIG_CANDLE_PCT, False)
        # OC/2 (entry = midpoint when trigger candle >= 5%)
        to5, no5 = run_backtest_ext(*common_args, 5.0, True)
        # OC/2 with 3% threshold
        to3, no3 = run_backtest_ext(*common_args, 3.0, True)
        # OC/2 with 7% threshold
        to7, no7 = run_backtest_ext(*common_args, 7.0, True)
        return {
            "symbol": symbol, "category": category, "days": days,
            "base": tb[:nb], "oc5": to5[:no5], "oc3": to3[:no3], "oc7": to7[:no7],
        }
    except Exception as e:
        return {"symbol": symbol, "error": str(e)}


def apply_peak_pnl(trades):
    """Apply user's peak-P&L rule: win trades record peak_profit."""
    if len(trades) == 0:
        return trades
    t = trades.copy()
    win_mask = t[:, 3] == 1.0
    t[win_mask, 2] = t[win_mask, 6]
    return t


def stats(trades):
    if len(trades) == 0:
        return {"n": 0, "win": 0.0, "net": 0.0, "avg": 0.0, "dd": 0.0}
    t = apply_peak_pnl(trades)
    pnl = t[:, 2]
    is_win = t[:, 3]
    eq = 1.0; peak_eq = 1.0; max_dd = 0.0
    for p in pnl:
        eq *= max(1e-12, 1.0 + p / 100.0)
        if eq > peak_eq: peak_eq = eq
        dd = 1.0 - eq / peak_eq
        if dd > max_dd: max_dd = dd
    return {
        "n": len(t), "win": float(is_win.mean() * 100),
        "net": float(pnl.sum()), "avg": float(pnl.mean()), "dd": float(max_dd * 100),
    }


def analyze_volume(all_trades):
    """Point 1: Volume at ARM and TRIGGER events."""
    t = apply_peak_pnl(all_trades)
    pnl = t[:, 2]
    is_win = t[:, 3]
    arm_vr = t[:, 11]
    trig_vr = t[:, 12]
    move_pct = t[:, 10]
    valid = np.isfinite(arm_vr) & np.isfinite(trig_vr) & (arm_vr > 0) & (trig_vr > 0)

    print("\n" + "=" * 78)
    print("POINT 1: VOLUME ANALYSIS AT ARM / TRIGGER EVENTS")
    print("=" * 78)

    print(f"\nTotal trades analyzed: {int(valid.sum())}")

    # ARM volume ratio
    arm_valid = arm_vr[valid]
    print(f"\n--- ARM event volume ratio (current 5m vol / 24h avg) ---")
    print(f"  Median: {np.median(arm_valid):.2f}x")
    print(f"  Mean:   {np.mean(arm_valid):.2f}x")
    print(f"  P25:    {np.percentile(arm_valid, 25):.2f}x")
    print(f"  P75:    {np.percentile(arm_valid, 75):.2f}x")

    # TRIGGER volume ratio
    trig_valid = trig_vr[valid]
    print(f"\n--- TRIGGER event volume ratio ---")
    print(f"  Median: {np.median(trig_valid):.2f}x")
    print(f"  Mean:   {np.mean(trig_valid):.2f}x")
    print(f"  P25:    {np.percentile(trig_valid, 25):.2f}x")
    print(f"  P75:    {np.percentile(trig_valid, 75):.2f}x")

    # ARM vs TRIGGER
    ratio = arm_valid / trig_valid
    print(f"\n--- ARM/TRIGGER volume ratio (ARM vol / TRIGGER vol) ---")
    print(f"  Median: {np.median(ratio):.2f}")
    print(f"  Mean:   {np.mean(ratio):.2f}")
    print(f"  ARM > TRIGGER (ratio > 1): {int((ratio > 1).sum())}/{len(ratio)} ({(ratio > 1).mean()*100:.1f}%)")

    # Win rate by ARM volume bucket
    print(f"\n--- Win rate by ARM volume ratio bucket ---")
    buckets = [(0, 1, "0-1x (low)"), (1, 2, "1-2x"), (2, 5, "2-5x"),
               (5, 10, "5-10x"), (10, 1e9, "10x+ (extreme)")]
    print(f"  {'Bucket':<16} {'Trades':>7} {'Win%':>6} {'Avg P&L':>9} {'Net P&L':>10}")
    for lo, hi, label in buckets:
        mask = valid & (arm_vr >= lo) & (arm_vr < hi)
        if mask.sum() == 0:
            continue
        w = is_win[mask].mean() * 100
        a = pnl[mask].mean()
        n = pnl[mask].sum()
        print(f"  {label:<16} {int(mask.sum()):>7} {w:>5.1f}% {a:>+8.2f}% {n:>+9.0f}%")

    # Win rate by TRIGGER volume bucket
    print(f"\n--- Win rate by TRIGGER volume ratio bucket ---")
    print(f"  {'Bucket':<16} {'Trades':>7} {'Win%':>6} {'Avg P&L':>9} {'Net P&L':>10}")
    for lo, hi, label in buckets:
        mask = valid & (trig_vr >= lo) & (trig_vr < hi)
        if mask.sum() == 0:
            continue
        w = is_win[mask].mean() * 100
        a = pnl[mask].mean()
        n = pnl[mask].sum()
        print(f"  {label:<16} {int(mask.sum()):>7} {w:>5.1f}% {a:>+8.2f}% {n:>+9.0f}%")

    # ARM/TRIGGER ratio bucket
    print(f"\n--- Win rate by ARM/TRIGGER volume ratio ---")
    print(f"  {'Ratio':<20} {'Trades':>7} {'Win%':>6} {'Avg P&L':>9}")
    rbuckets = [(0, 0.5, "<0.5 (trig>arm)"), (0.5, 1.0, "0.5-1.0"),
                (1.0, 2.0, "1.0-2.0 (arm>trig)"), (2.0, 1e9, "2.0+ (arm>>trig)")]
    for lo, hi, label in rbuckets:
        mask = valid & (ratio >= lo) & (ratio < hi)
        if mask.sum() == 0:
            continue
        w = is_win[mask].mean() * 100
        a = pnl[mask].mean()
        print(f"  {label:<20} {int(mask.sum()):>7} {w:>5.1f}% {a:>+8.2f}%")

    # Volume filter simulation: what if we skip low-volume ARM triggers?
    print(f"\n--- Volume filter simulation (skip trades where ARM vol < threshold) ---")
    print(f"  {'Filter':<25} {'Trades':>7} {'Win%':>6} {'Avg P&L':>9} {'Kept%':>6}")
    for thresh in [0.5, 1.0, 1.5, 2.0, 3.0]:
        mask = valid & (arm_vr >= thresh)
        if mask.sum() == 0:
            continue
        w = is_win[mask].mean() * 100
        a = pnl[mask].mean()
        kept = mask.sum() / valid.sum() * 100
        print(f"  ARM vol >= {thresh:.1f}x        {int(mask.sum()):>7} {w:>5.1f}% {a:>+8.2f}% {kept:>5.1f}%")

    print(f"\n--- Volume filter: skip trades where TRIGGER vol > threshold ---")
    print(f"  {'Filter':<25} {'Trades':>7} {'Win%':>6} {'Avg P&L':>9} {'Kept%':>6}")
    for thresh in [2.0, 3.0, 5.0, 10.0, 20.0]:
        mask = valid & (trig_vr <= thresh)
        if mask.sum() == 0:
            continue
        w = is_win[mask].mean() * 100
        a = pnl[mask].mean()
        kept = mask.sum() / valid.sum() * 100
        print(f"  TRIG vol <= {thresh:.1f}x       {int(mask.sum()):>7} {w:>5.1f}% {a:>+8.2f}% {kept:>5.1f}%")


def analyze_oc2(results):
    """Point 2: OC/2 entry vs baseline."""
    print("\n" + "=" * 78)
    print("POINT 2: OC/2 ENTRY FOR BIG TRIGGER CANDLES")
    print("=" * 78)

    # Collect all baseline trades with trigger move info
    all_base = []
    all_oc3 = []
    all_oc5 = []
    all_oc7 = []
    for r in results:
        if "base" not in r:
            continue
        all_base.append(r["base"])
        all_oc3.append(r["oc3"])
        all_oc5.append(r["oc5"])
        all_oc7.append(r["oc7"])

    if not all_base:
        print("No trades generated.")
        return

    base = np.concatenate(all_base)
    oc3 = np.concatenate(all_oc3)
    oc5 = np.concatenate(all_oc5)
    oc7 = np.concatenate(all_oc7)

    # How many trigger candles are big moves?
    move = base[:, 10]
    print(f"\n--- Trigger candle move distribution ---")
    print(f"  Total triggers: {len(move)}")
    for thresh in [3.0, 4.0, 5.0, 7.0, 10.0]:
        count = int((move >= thresh).sum())
        print(f"  |move| >= {thresh:.0f}%: {count} ({count/len(move)*100:.1f}%)")

    # Overall comparison
    print(f"\n--- Overall comparison (ALL trades) ---")
    print(f"  {'Mode':<18} {'Trades':>7} {'Win%':>6} {'Net P&L':>10} {'Avg P&L':>9} {'MaxDD':>7}")
    for label, trades in [("Baseline (close)", base), ("OC/2 @ 3%", oc3),
                          ("OC/2 @ 5%", oc5), ("OC/2 @ 7%", oc7)]:
        s = stats(trades)
        print(f"  {label:<18} {s['n']:>7} {s['win']:>5.1f}% {s['net']:>+9.0f}% {s['avg']:>+8.3f}% {s['dd']:>6.1f}%")

    # Big-candle trades only (move >= 5%)
    big_mask = move >= 5.0
    if big_mask.sum() > 0:
        print(f"\n--- Big-candle trades only (trigger |move| >= 5%): {int(big_mask.sum())} trades ---")
        print(f"  {'Mode':<18} {'Win%':>6} {'Net P&L':>10} {'Avg P&L':>9}")
        for label, trades in [("Baseline", base[big_mask]), ("OC/2 @ 5%", oc5[big_mask])]:
            s = stats(trades)
            print(f"  {label:<18} {s['win']:>5.1f}% {s['net']:>+9.0f}% {s['avg']:>+8.3f}%")

    # Per-category comparison
    print(f"\n--- Per-category: Baseline vs OC/2 @ 5% ---")
    print(f"  {'Category':<12} {'Trades':>7} {'Base Win%':>9} {'OC/2 Win%':>10} {'Base Avg':>9} {'OC/2 Avg':>9} {'BigCndl%':>8}")
    by_cat = defaultdict(list)
    for r in results:
        if "base" in r:
            by_cat[r["category"]].append(r)
    for cat in sorted(by_cat):
        rs = by_cat[cat]
        b = np.concatenate([r["base"] for r in rs])
        o = np.concatenate([r["oc5"] for r in rs])
        sb = stats(b)
        so = stats(o)
        big_pct = (b[:, 10] >= 5.0).mean() * 100
        print(f"  {cat:<12} {sb['n']:>7} {sb['win']:>8.1f}% {so['win']:>9.1f}% "
              f"{sb['avg']:>+8.3f}% {so['avg']:>+8.3f}% {big_pct:>7.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--categories", default=DEFAULT_CATEGORIES)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-days", type=float, default=90.0)
    ap.add_argument("--limit", type=int, default=0, help="Max symbols per category (0=all)")
    args = ap.parse_args()

    cats = load_categories(args.categories)
    symbols = []
    for sym, cat in cats.items():
        if cat == "stable":
            continue
        path = os.path.join(args.data_dir, sym, f"{sym}_1m.parquet")
        if os.path.exists(path):
            symbols.append((sym, cat))

    if args.limit > 0:
        by_cat = defaultdict(list)
        for s, c in symbols:
            by_cat[c].append(s)
        symbols = []
        for c, syms in sorted(by_cat.items()):
            symbols.extend([(s, c) for s in syms[:args.limit]])

    print(f"Analyzing {len(symbols)} symbols | Strategy: {ARMED_LONG:.0f}/{ARMED_SHORT:.0f} fixed {SL_PCT*100:.0f}% SL")
    t0 = time.time()
    tasks = [(s, c, args.data_dir, args.min_days) for s, c in symbols]
    if args.workers > 1:
        with get_context("spawn").Pool(args.workers) as pool:
            results = list(pool.imap_unordered(worker, tasks, chunksize=1))
    else:
        results = [worker(t) for t in tasks]

    results = [r for r in results if r and "base" in r]
    print(f"Completed in {time.time()-t0:.1f}s | {len(results)} symbols with trades")

    # Collect all baseline trades for volume analysis
    all_base = np.concatenate([r["base"] for r in results])
    analyze_volume(all_base)
    analyze_oc2(results)

    # Save per-symbol summary
    out = os.path.join(ROOT, "signal_analysis_summary.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["symbol", "category", "trades", "base_win%", "base_avg",
                    "oc5_win%", "oc5_avg", "big_candle_pct", "median_arm_vr", "median_trig_vr"])
        for r in results:
            b = apply_peak_pnl(r["base"])
            o = apply_peak_pnl(r["oc5"])
            if len(b) == 0:
                continue
            bw = b[:, 3].mean() * 100 if len(b) else 0
            ow = o[:, 3].mean() * 100 if len(o) else 0
            ba = b[:, 2].mean() if len(b) else 0
            oa = o[:, 2].mean() if len(o) else 0
            big = (b[:, 10] >= 5.0).mean() * 100 if len(b) else 0
            arm_vr = np.median(b[:, 11][b[:, 11] > 0]) if (b[:, 11] > 0).any() else 0
            trig_vr = np.median(b[:, 12][b[:, 12] > 0]) if (b[:, 12] > 0).any() else 0
            w.writerow([r["symbol"], r["category"], len(b), f"{bw:.1f}", f"{ba:.3f}",
                        f"{ow:.1f}", f"{oa:.3f}", f"{big:.1f}", f"{arm_vr:.2f}", f"{trig_vr:.2f}"])
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
