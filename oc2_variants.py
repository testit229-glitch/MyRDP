"""
oc2_variants.py
================
Test different OC/2 entry formulas and thresholds on old data.
Baseline: 20/80 ARM, 25/75 TRIGGER, 5% SL, 1% peak_win.

Entry formulas (when trigger candle |move| >= threshold):
  close     : entry = close                              (baseline, no OC/2)
  oc2       : entry = (open + close) / 2                 (classic OC/2)
  ohlc4     : entry = (open + high + low + close) / 4     (typical price)
  w_oc      : entry = 0.4*open + 0.6*close               (weighted to close)
  co_oc     : entry = 0.6*open + 0.4*close               (weighted to open)
  cl_hl     : entry = (close + low)/2 long, (close + high)/2 short  (safest SL)

Thresholds: 2, 3, 4, 5, 7, 10 percent.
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
from backtest import load_symbol, SL_PCT, PEAK_WIN

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = r"C:/Users/mobil/Downloads/OHCL Downloder/data/futures"
DEFAULT_CATEGORIES = os.path.join(ROOT, "coin_categories.csv")

ARMED_LONG = 20.0
ARMED_SHORT = 80.0
TRIGGER_LONG = 25.0
TRIGGER_SHORT = 75.0

# Entry formula ids
FORMULA_CLOSE = 0
FORMULA_OC2 = 1
FORMULA_OHLC4 = 2
FORMULA_W_OC = 3      # 0.4*open + 0.6*close
FORMULA_CO_OC = 4     # 0.6*open + 0.4*close
FORMULA_CL_HL = 5     # (close+low)/2 long, (close+high)/2 short

FORMULAS = [
    (FORMULA_CLOSE, "close (baseline)"),
    (FORMULA_OC2, "(O+C)/2"),
    (FORMULA_OHLC4, "(O+H+L+C)/4"),
    (FORMULA_W_OC, "0.4O+0.6C"),
    (FORMULA_CO_OC, "0.6O+0.4C"),
    (FORMULA_CL_HL, "(C+L)/2 long, (C+H)/2 short"),
]

THRESHOLDS = [2.0, 3.0, 4.0, 5.0, 7.0, 10.0]


@njit
def _entry_price(formula, o, c, h, l, is_long):
    if formula == FORMULA_CLOSE:
        return c
    if formula == FORMULA_OC2:
        return (o + c) / 2.0
    if formula == FORMULA_OHLC4:
        return (o + h + l + c) / 4.0
    if formula == FORMULA_W_OC:
        return 0.4 * o + 0.6 * c
    if formula == FORMULA_CO_OC:
        return 0.6 * o + 0.4 * c
    if formula == FORMULA_CL_HL:
        if is_long:
            return (c + l) / 2.0
        else:
            return (c + h) / 2.0
    return c


@njit
def run_backtest_oc(r5, r15, r1h, r4h, O, H, L, C, T,
                    armed_long, armed_short, trigger_long, trigger_short,
                    sl_pct, peak_win, big_candle_pct, formula):
    """Backtest with configurable OC/2 formula + threshold."""
    N = r5.shape[0]
    trades = np.zeros((N, 8))  # entry, exit, pnl%, is_win, dir, reason, peak_profit%, move_pct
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
    cur_move = 0.0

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
                        else:
                            pnl = (entry - exit_p) / entry * 100.0
                        trades[nt, 0] = entry; trades[nt, 1] = exit_p
                        trades[nt, 2] = pnl
                        trades[nt, 3] = 1.0 if profit_achieved else 0.0
                        trades[nt, 4] = direction; trades[nt, 5] = 2.0 if direction == 1.0 else 1.0
                        trades[nt, 6] = peak_profit; trades[nt, 7] = cur_move
                        nt += 1
                        in_trade = False

                    trigger_open = O[i]
                    trigger_close = C[i]
                    trigger_high = H[i]
                    trigger_low = L[i]
                    move_pct = abs(trigger_close - trigger_open) / trigger_open * 100.0
                    if formula != FORMULA_CLOSE and move_pct >= big_candle_pct:
                        entry = _entry_price(formula, trigger_open, trigger_close,
                                             trigger_high, trigger_low, True)
                    else:
                        entry = trigger_close
                    stoploss = entry * (1.0 - sl_pct)
                    peak = entry
                    peak_profit = 0.0
                    profit_achieved = False
                    direction = 1.0
                    in_trade = True
                    ready_long = False
                    cur_move = move_pct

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
                        else:
                            pnl = (entry - exit_p) / entry * 100.0
                        trades[nt, 0] = entry; trades[nt, 1] = exit_p
                        trades[nt, 2] = pnl
                        trades[nt, 3] = 1.0 if profit_achieved else 0.0
                        trades[nt, 4] = direction; trades[nt, 5] = 1.0 if direction == 1.0 else 2.0
                        trades[nt, 6] = peak_profit; trades[nt, 7] = cur_move
                        nt += 1
                        in_trade = False

                    trigger_open = O[i]
                    trigger_close = C[i]
                    trigger_high = H[i]
                    trigger_low = L[i]
                    move_pct = abs(trigger_close - trigger_open) / trigger_open * 100.0
                    if formula != FORMULA_CLOSE and move_pct >= big_candle_pct:
                        entry = _entry_price(formula, trigger_open, trigger_close,
                                             trigger_high, trigger_low, False)
                    else:
                        entry = trigger_close
                    stoploss = entry * (1.0 + sl_pct)
                    peak = entry
                    peak_profit = 0.0
                    profit_achieved = False
                    direction = -1.0
                    in_trade = True
                    ready_short = False
                    cur_move = move_pct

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
                trades[nt, 6] = peak_profit; trades[nt, 7] = cur_move
                nt += 1; in_trade = False
            elif direction == -1.0 and unfav >= stoploss:
                exit_p = stoploss
                pnl = (entry - exit_p) / entry * 100.0
                trades[nt, 0] = entry; trades[nt, 1] = exit_p
                trades[nt, 2] = pnl
                trades[nt, 3] = 1.0 if profit_achieved else 0.0
                trades[nt, 4] = direction; trades[nt, 5] = 0.0
                trades[nt, 6] = peak_profit; trades[nt, 7] = cur_move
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
        trades[nt, 6] = peak_profit; trades[nt, 7] = cur_move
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
        base = (data["r5"], data["r15"], data["r1h"], data["r4h"],
                data["O"], data["H"], data["L"], data["C"], data["t5_close"])
        results = {}
        # Baseline (close) — same for all thresholds
        tr, n = run_backtest_oc(*base, ARMED_LONG, ARMED_SHORT,
                                TRIGGER_LONG, TRIGGER_SHORT,
                                SL_PCT, PEAK_WIN, 0.0, FORMULA_CLOSE)
        results[("close", 0.0)] = tr[:n]
        # All formula x threshold combos
        for fid, _ in FORMULAS:
            if fid == FORMULA_CLOSE:
                continue
            for thresh in THRESHOLDS:
                tr, n = run_backtest_oc(*base, ARMED_LONG, ARMED_SHORT,
                                        TRIGGER_LONG, TRIGGER_SHORT,
                                        SL_PCT, PEAK_WIN, thresh, fid)
                key = (FORMULAS[fid][1], thresh)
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

    n_configs = 1 + (len(FORMULAS) - 1) * len(THRESHOLDS)
    print(f"OC/2 variants: {len(symbols)} symbols x {n_configs} configs = {len(symbols)*n_configs} backtests")
    t0 = time.time()
    tasks = [(s, c, args.data_dir, args.min_days) for s, c in symbols]
    if args.workers > 1:
        with get_context("spawn").Pool(args.workers) as pool:
            results = list(pool.imap_unordered(worker, tasks, chunksize=1))
    else:
        results = [worker(t) for t in tasks]
    results = [r for r in results if r and "results" in r]
    print(f"Completed in {time.time()-t0:.1f}s | {len(results)} symbols")

    # Aggregate
    agg = defaultdict(lambda: {"n": 0, "wins": 0, "pnl_sum": 0.0, "pnls": [], "dds": [],
                                "moves": [], "big_moves": 0, "total": 0})
    for r in results:
        for key, trades in r["results"].items():
            if len(trades) == 0:
                continue
            t = apply_peak_pnl(trades)
            pnl = t[:, 2]
            is_win = t[:, 3]
            moves = t[:, 7]
            eq = 1.0; peak_eq = 1.0; max_dd = 0.0
            for p in pnl:
                eq *= max(1e-12, 1.0 + p / 100.0)
                if eq > peak_eq: peak_eq = eq
                dd = 1.0 - eq / peak_eq
                if dd > max_dd: max_dd = dd
            a = agg[key]
            a["n"] += len(t)
            a["wins"] += int(is_win.sum())
            a["pnl_sum"] += float(pnl.sum())
            a["pnls"].extend(pnl.tolist())
            a["dds"].append(max_dd * 100)
            a["moves"].extend(moves.tolist())

    # Print main table
    print("\n" + "=" * 120)
    print("OC/2 VARIANTS — RANKED BY NET P&L")
    print("=" * 120)
    print(f"{'Rank':<5} {'Formula':<32} {'Thresh':>7} {'Trades':>7} {'Win%':>6} {'Net P&L':>12} {'Avg P&L':>9} {'Med DD':>7} {'Max DD':>7}")
    print("-" * 120)

    ranked = sorted(agg.items(), key=lambda x: x[1]["pnl_sum"], reverse=True)
    for rank, (key, a) in enumerate(ranked, 1):
        formula, thresh = key
        win_pct = a["wins"] / a["n"] * 100 if a["n"] > 0 else 0
        avg_pnl = np.mean(a["pnls"]) if a["pnls"] else 0
        med_dd = np.median(a["dds"]) if a["dds"] else 0
        max_dd = np.max(a["dds"]) if a["dds"] else 0
        thresh_str = f"{thresh:.0f}%" if thresh > 0 else "—"
        print(f"{rank:<5} {formula:<32} {thresh_str:>7} {a['n']:>7} {win_pct:>5.1f}% "
              f"{a['pnl_sum']:>+11.0f}% {avg_pnl:>+8.3f}% {med_dd:>6.1f}% {max_dd:>6.1f}%")

    # Baseline reference
    base_key = ("close", 0.0)
    if base_key in agg:
        a = agg[base_key]
        win_pct = a["wins"] / a["n"] * 100 if a["n"] > 0 else 0
        avg_pnl = np.mean(a["pnls"]) if a["pnls"] else 0
        med_dd = np.median(a["dds"]) if a["dds"] else 0
        print(f"\n  BASELINE: close entry | {a['n']} trades | {win_pct:.1f}% win | "
               f"{a['pnl_sum']:+.0f}% net | {avg_pnl:+.3f}% avg | {med_dd:.1f}% med DD")

    # Best per formula
    print("\n" + "=" * 100)
    print("BEST THRESHOLD PER FORMULA")
    print("=" * 100)
    print(f"{'Formula':<32} {'Best Thresh':>11} {'Trades':>7} {'Win%':>6} {'Net P&L':>12} {'Avg P&L':>9}")
    by_formula = defaultdict(list)
    for key, a in agg.items():
        if key == base_key:
            continue
        formula, thresh = key
        by_formula[formula].append((thresh, a))
    for formula in [f[1] for f in FORMULAS if f[0] != FORMULA_CLOSE]:
        if formula not in by_formula:
            continue
        best = max(by_formula[formula], key=lambda x: x[1]["pnl_sum"])
        thresh, a = best
        win_pct = a["wins"] / a["n"] * 100 if a["n"] > 0 else 0
        avg_pnl = np.mean(a["pnls"]) if a["pnls"] else 0
        print(f"{formula:<32} {thresh:>10.0f}% {a['n']:>7} {win_pct:>5.1f}% {a['pnl_sum']:>+11.0f}% {avg_pnl:>+8.3f}%")

    # Per-category: baseline vs best OC/2
    print("\n" + "=" * 110)
    print("PER-CATEGORY: BASELINE vs BEST OC/2 VARIANT")
    print("=" * 110)

    # Find best overall OC/2 config
    oc2_only = {k: v for k, v in agg.items() if k != base_key}
    best_key = max(oc2_only, key=lambda k: agg[k]["pnl_sum"])
    best_formula, best_thresh = best_key
    print(f"Best OC/2 variant: {best_formula} @ {best_thresh:.0f}%\n")
    print(f"{'Category':<12} {'Base Trades':>11} {'Base Win%':>9} {'OC/2 Trades':>11} {'OC/2 Win%':>10} {'Base Avg':>9} {'OC/2 Avg':>9}")
    by_cat = defaultdict(dict)
    for r in results:
        for key, trades in r["results"].items():
            by_cat[r["category"]].setdefault(key, []).append(trades)

    for cat in sorted(by_cat):
        base_trades = by_cat[cat].get(base_key, [])
        oc2_trades = by_cat[cat].get(best_key, [])
        if not base_trades or not oc2_trades:
            continue
        b = np.concatenate(base_trades)
        o = np.concatenate(oc2_trades)
        sb = stats(b)
        so = stats(o)
        print(f"{cat:<12} {sb[0]:>11} {sb[1]:>8.1f}% {so[0]:>11} {so[1]:>9.1f}% {sb[3]:>+8.3f}% {so[3]:>+8.3f}%")

    # Big-candle win rate comparison
    print("\n" + "=" * 100)
    print("BIG-CANDLE TRADES (move >= 5%) — WIN RATE BY FORMULA @ 3% THRESHOLD")
    print("=" * 100)
    print(f"{'Formula':<32} {'Big Trades':>10} {'Win%':>6} {'Avg P&L':>9} {'Net P&L':>10}")
    base_trades_all = np.concatenate([r["results"][base_key] for r in results if base_key in r["results"]])
    big_mask = base_trades_all[:, 7] >= 5.0
    n_big = int(big_mask.sum())
    print(f"\nTotal big-candle trades (move >= 5%): {n_big} ({n_big/len(base_trades_all)*100:.1f}% of all)")
    print()
    for fid, fname in FORMULAS:
        if fid == FORMULA_CLOSE:
            key = base_key
        else:
            key = (fname, 3.0)
        if key not in agg:
            continue
        all_trades = np.concatenate([r["results"][key] for r in results if key in r["results"]])
        # Match big candles by index — since trades are same count per symbol
        # Actually trades differ in entry price but count is same. Filter by move_pct.
        big = all_trades[all_trades[:, 7] >= 5.0]
        if len(big) == 0:
            continue
        t = apply_peak_pnl(big)
        win = t[:, 3].mean() * 100
        avg = t[:, 2].mean()
        net = t[:, 2].sum()
        print(f"{fname:<32} {len(big):>10} {win:>5.1f}% {avg:>+8.3f}% {net:>+9.0f}%")

    # Save
    out = os.path.join(ROOT, "oc2_variants.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["formula", "threshold", "trades", "win_pct", "net_pnl", "avg_pnl", "median_dd", "max_dd"])
        for key, a in sorted(agg.items(), key=lambda x: x[1]["pnl_sum"], reverse=True):
            formula, thresh = key
            win_pct = a["wins"] / a["n"] * 100 if a["n"] > 0 else 0
            avg_pnl = np.mean(a["pnls"]) if a["pnls"] else 0
            med_dd = np.median(a["dds"]) if a["dds"] else 0
            max_dd = np.max(a["dds"]) if a["dds"] else 0
            w.writerow([formula, thresh, a["n"], f"{win_pct:.2f}",
                        f"{a['pnl_sum']:.2f}", f"{avg_pnl:.4f}", f"{med_dd:.2f}", f"{max_dd:.2f}"])
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
