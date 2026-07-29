"""
oc2_examples.py — Show real trade examples comparing entry formulas.
Uses backtest's actual run_backtest() to find trades, then analyzes trigger candles.
"""
import os, sys, csv, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backtest import (load_symbol, run_backtest, SL_PCT, PEAK_WIN,
                      OVERSOLD, OVERBOUGHT)

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = r"C:/Users/mobil/Downloads/OHCL Downloder/data/futures"
CATEGORIES = os.path.join(ROOT, "coin_categories.csv")

ARMED_LONG = 20.0
ARMED_SHORT = 80.0


def analyze_symbol(symbol):
    data = load_symbol(symbol, DATA_DIR)
    if data is None:
        return []

    r5, r15, r1h, r4h = data['r5'], data['r15'], data['r1h'], data['r4h']
    O, H, L, C = data['O'], data['H'], data['L'], data['C']
    T = data['t5_close']
    ATR = data['ATR']
    V = data['V']
    N = len(r5)

    trades_arr, nt = run_backtest(
        r5, r15, r1h, r4h, H, L, C, V, T, ATR,
        ARMED_LONG, ARMED_SHORT, OVERSOLD, OVERBOUGHT,
        SL_PCT, PEAK_WIN, 0, 2.0)

    if nt == 0:
        return []

    trades_arr = trades_arr[:nt]
    results = []

    # Re-run trigger detection to find trigger candle indices (match backtest exactly)
    ready_long = False
    ready_short = False
    trigger_indices = []

    for i in range(N):
        r0, r1, r2, r3 = r5[i], r15[i], r1h[i], r4h[i]
        if np.isnan(r0) or np.isnan(r1) or np.isnan(r2) or np.isnan(r3):
            continue
        avg = (r0 + r1 + r2 + r3) / 4.0

        if avg <= ARMED_LONG:
            if not ready_long:
                ready_long = True
                ready_short = False
        if avg >= ARMED_SHORT:
            if not ready_short:
                ready_short = True
                ready_long = False

        if ready_long:
            if r0 >= OVERSOLD and r1 >= OVERSOLD and r2 >= OVERSOLD and r3 >= OVERSOLD:
                trigger_indices.append((i, 1))
                ready_long = False
        elif ready_short:
            if r0 <= OVERBOUGHT and r1 <= OVERBOUGHT and r2 <= OVERBOUGHT and r3 <= OVERBOUGHT:
                trigger_indices.append((i, -1))
                ready_short = False

    n_match = min(len(trigger_indices), nt)

    from datetime import datetime, timezone

    for k in range(n_match):
        idx, direction = trigger_indices[k]
        o, h, l, c = float(O[idx]), float(H[idx]), float(L[idx]), float(C[idx])
        is_long = direction == 1

        body_pct = abs(c - o) / o * 100.0

        entry_close = c
        entry_oc2 = (o + c) / 2.0
        entry_cl = (c + l) / 2.0 if is_long else (c + h) / 2.0
        entry_weighted = 0.6 * o + 0.4 * c

        sl_pct = SL_PCT
        if is_long:
            sl_close = entry_close * (1 - sl_pct)
            sl_oc2 = entry_oc2 * (1 - sl_pct)
            sl_cl = entry_cl * (1 - sl_pct)
            sl_wt = entry_weighted * (1 - sl_pct)
            margin_close = (l - sl_close) / entry_close * 100
            margin_oc2 = (l - sl_oc2) / entry_oc2 * 100
            margin_cl = (l - sl_cl) / entry_cl * 100
            margin_wt = (l - sl_wt) / entry_weighted * 100
            sl_survives_close = l > sl_close
            sl_survives_oc2 = l > sl_oc2
            sl_survives_cl = l > sl_cl
            sl_survives_wt = l > sl_wt
        else:
            sl_close = entry_close * (1 + sl_pct)
            sl_oc2 = entry_oc2 * (1 + sl_pct)
            sl_cl = entry_cl * (1 + sl_pct)
            sl_wt = entry_weighted * (1 + sl_pct)
            margin_close = (sl_close - h) / entry_close * 100
            margin_oc2 = (sl_oc2 - h) / entry_oc2 * 100
            margin_cl = (sl_cl - h) / entry_cl * 100
            margin_wt = (sl_wt - h) / entry_weighted * 100
            sl_survives_close = h < sl_close
            sl_survives_oc2 = h < sl_oc2
            sl_survives_cl = h < sl_cl
            sl_survives_wt = h < sl_wt

        actual_pnl = trades_arr[k, 2]
        actual_win = trades_arr[k, 3] == 1.0
        peak = trades_arr[k, 6]

        if is_long:
            if actual_win:
                peak_price = entry_close * (1 + peak / 100.0)
                pnl_oc2 = (peak_price - entry_oc2) / entry_oc2 * 100
                pnl_cl = (peak_price - entry_cl) / entry_cl * 100
                pnl_wt = (peak_price - entry_weighted) / entry_weighted * 100
            else:
                pnl_oc2 = -SL_PCT * 100
                pnl_cl = -SL_PCT * 100
                pnl_wt = -SL_PCT * 100
        else:
            if actual_win:
                peak_price = entry_close * (1 - peak / 100.0)
                pnl_oc2 = (entry_oc2 - peak_price) / entry_oc2 * 100
                pnl_cl = (entry_cl - peak_price) / entry_cl * 100
                pnl_wt = (entry_weighted - peak_price) / entry_weighted * 100
            else:
                pnl_oc2 = -SL_PCT * 100
                pnl_cl = -SL_PCT * 100
                pnl_wt = -SL_PCT * 100

        ts = datetime.fromtimestamp(int(T[idx]) // 10**9, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")

        results.append({
            'symbol': symbol, 'date': ts, 'dir': 'LONG' if is_long else 'SHORT',
            'body_pct': body_pct,
            'O': o, 'H': h, 'L': l, 'C': c,
            'entry_close': entry_close, 'entry_oc2': entry_oc2,
            'entry_cl': entry_cl, 'entry_wt': entry_weighted,
            'margin_close': margin_close, 'margin_oc2': margin_oc2,
            'margin_cl': margin_cl, 'margin_wt': margin_wt,
            'sl_survives_close': sl_survives_close,
            'sl_survives_oc2': sl_survives_oc2,
            'sl_survives_cl': sl_survives_cl,
            'sl_survives_wt': sl_survives_wt,
            'actual_pnl': actual_pnl, 'win': actual_win, 'peak': peak,
            'pnl_oc2': pnl_oc2, 'pnl_cl': pnl_cl, 'pnl_wt': pnl_wt,
        })

    return results


def main():
    t0 = time.time()
    cats = {}
    with open(CATEGORIES, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            cats[row['symbol']] = row['category']

    symbols = [s for s, c in cats.items() if c != 'stable']
    print(f"Analyzing {len(symbols)} symbols...")

    from multiprocessing import get_context
    with get_context('spawn').Pool(6) as pool:
        batches = list(pool.imap_unordered(analyze_symbol, symbols, chunksize=4))

    all_trades = [t for batch in batches if batch for t in batch]
    print(f"Done in {time.time()-t0:.1f}s — {len(all_trades)} trades found")

    if not all_trades:
        print("No trades found!")
        return

    n = len(all_trades)
    wins = sum(1 for t in all_trades if t['win'])
    big = [t for t in all_trades if t['body_pct'] >= 2.0]
    huge = [t for t in all_trades if t['body_pct'] >= 3.0]

    print(f"\n{'='*100}")
    print(f"TOTAL: {n} trades | {wins} wins ({wins/n*100:.1f}%) | Big candles (>=2% body): {len(big)} | Huge (>=3%): {len(huge)}")
    print(f"{'='*100}")

    # SL survival
    print(f"\n{'='*100}")
    print("SL SURVIVAL: Does SL avoid getting hit on the trigger candle itself?")
    print(f"{'='*100}")
    for label, key in [('close (baseline)', 'sl_survives_close'),
                       ('(O+C)/2', 'sl_survives_oc2'),
                       ('(C+L)/2 / (C+H)/2', 'sl_survives_cl'),
                       ('0.6O+0.4C', 'sl_survives_wt')]:
        survived = sum(1 for t in all_trades if t[key])
        killed = n - survived
        print(f"  {label:25s}  SL killed on trigger candle: {killed:5d} / {n} ({killed/n*100:.2f}%)")

    if big:
        print(f"\n  --- Among {len(big)} BIG candles (body >= 2%) ---")
        nb = len(big)
        for label, key in [('close (baseline)', 'sl_survives_close'),
                           ('(O+C)/2', 'sl_survives_oc2'),
                           ('(C+L)/2 / (C+H)/2', 'sl_survives_cl'),
                           ('0.6O+0.4C', 'sl_survives_wt')]:
            survived = sum(1 for t in big if t[key])
            killed = nb - survived
            print(f"  {label:25s}  SL killed: {killed:4d} / {nb} ({killed/nb*100:.1f}%)")

    # P&L comparison
    print(f"\n{'='*100}")
    print("P&L COMPARISON (win trades — peak-based)")
    print(f"{'='*100}")
    win_trades = [t for t in all_trades if t['win']]
    if win_trades:
        nw = len(win_trades)
        avg_close = np.mean([t['actual_pnl'] for t in win_trades])
        avg_oc2 = np.mean([t['pnl_oc2'] for t in win_trades])
        avg_cl = np.mean([t['pnl_cl'] for t in win_trades])
        avg_wt = np.mean([t['pnl_wt'] for t in win_trades])
        print(f"  Win trades: {nw}")
        print(f"  {'Formula':<28s} {'Avg Win P&L':>12s} {'Total P&L':>12s} {'vs close':>10s}")
        print(f"  {'close (baseline)':<28s} {avg_close:>+11.3f}% {sum(t['actual_pnl'] for t in win_trades):>+11.1f}% {'—':>10s}")
        print(f"  {'(O+C)/2':<28s} {avg_oc2:>+11.3f}% {sum(t['pnl_oc2'] for t in win_trades):>+11.1f}% {avg_oc2-avg_close:>+9.3f}%")
        print(f"  {'(C+L)/2 / (C+H)/2':<28s} {avg_cl:>+11.3f}% {sum(t['pnl_cl'] for t in win_trades):>+11.1f}% {avg_cl-avg_close:>+9.3f}%")
        print(f"  {'0.6O+0.4C':<28s} {avg_wt:>+11.3f}% {sum(t['pnl_wt'] for t in win_trades):>+11.1f}% {avg_wt-avg_close:>+9.3f}%")

    # Top biggest-body trigger candles
    print(f"\n{'='*100}")
    print("TOP 20 BIGGEST-BODY TRIGGER CANDLES")
    print(f"{'='*100}")
    big_sorted = sorted(all_trades, key=lambda t: -t['body_pct'])[:20]
    print(f"{'Symbol':<14s} {'Date':<17s} {'Dir':<6s} {'Body%':>6s} {'O':>10s} {'C':>10s} {'H':>10s} {'L':>10s} | {'E_close':>10s} {'E_OC2':>10s} {'E_CL':>10s} {'E_Wt':>10s} | {'Win':>4s} {'PnL':>7s}")
    print("-" * 155)
    for t in big_sorted:
        print(f"{t['symbol']:<14s} {t['date']:<17s} {t['dir']:<6s} {t['body_pct']:>5.2f}% "
              f"{t['O']:>10.5f} {t['C']:>10.5f} {t['H']:>10.5f} {t['L']:>10.5f} | "
              f"{t['entry_close']:>10.5f} {t['entry_oc2']:>10.5f} {t['entry_cl']:>10.5f} {t['entry_wt']:>10.5f} | "
              f"{'Y' if t['win'] else 'N':>4s} {t['actual_pnl']:>+6.2f}%")

    # Detailed examples
    print(f"\n{'='*100}")
    print("DETAILED EXAMPLES (SL margins)")
    print(f"{'='*100}")
    examples = big_sorted[:8] if len(big_sorted) >= 8 else all_trades[:8]
    for t in examples:
        print(f"\n  {t['symbol']} | {t['date']} | {t['dir']} | Body: {t['body_pct']:.2f}%")
        print(f"    Candle:  O={t['O']:.6f}  H={t['H']:.6f}  L={t['L']:.6f}  C={t['C']:.6f}")
        print(f"    Entry formulas:")
        print(f"      close:       {t['entry_close']:.6f}  | SL margin: {t['margin_close']:+.3f}%  | Survives: {'YES' if t['sl_survives_close'] else 'NO (killed!)'}")
        print(f"      (O+C)/2:     {t['entry_oc2']:.6f}  | SL margin: {t['margin_oc2']:+.3f}%  | Survives: {'YES' if t['sl_survives_oc2'] else 'NO (killed!)'}")
        print(f"      (C+L)/(C+H): {t['entry_cl']:.6f}  | SL margin: {t['margin_cl']:+.3f}%  | Survives: {'YES' if t['sl_survives_cl'] else 'NO (killed!)'}")
        print(f"      0.6O+0.4C:   {t['entry_wt']:.6f}  | SL margin: {t['margin_wt']:+.3f}%  | Survives: {'YES' if t['sl_survives_wt'] else 'NO (killed!)'}")
        print(f"    Outcome: {'WIN' if t['win'] else 'LOSS'} | P&L(close): {t['actual_pnl']:+.2f}% | P&L(OC2): {t['pnl_oc2']:+.2f}% | P&L(CL): {t['pnl_cl']:+.2f}% | P&L(Wt): {t['pnl_wt']:+.2f}%")

    # Margin stats
    print(f"\n{'='*100}")
    print("SL MARGIN STATS (positive = SL safely beyond candle extreme)")
    print(f"{'='*100}")
    for label, key in [('close', 'margin_close'), ('(O+C)/2', 'margin_oc2'),
                       ('(C+L)/2 / (C+H)/2', 'margin_cl'), ('0.6O+0.4C', 'margin_wt')]:
        vals = [t[key] for t in all_trades]
        neg = sum(1 for v in vals if v < 0)
        print(f"  {label:25s}  mean: {np.mean(vals):+.3f}%  |  median: {np.median(vals):+.3f}%  |  killed: {neg} ({neg/n*100:.2f}%)")

    # Save
    out = os.path.join(ROOT, "oc2_examples.csv")
    keys = list(all_trades[0].keys())
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(all_trades)
    print(f"\nSaved: {out}")


if __name__ == '__main__':
    main()
