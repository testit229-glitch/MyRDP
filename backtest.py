"""
Fast historical backtester for the RSI tracker bot (v2 - ATR + Grid Search).

Faithfully replicates the bot's exact signal + trade logic on Binance Vision 1m parquet data.

Strategy = bot's RSI average-of-4-timeframes model:
  * Wilder's RSI (period 14) per TF (5m/15m/1h/4h).
  * Avg RSI = mean of the 4 TF RSI values (None if any TF uninitialized).
  * ARM long/short when avg RSI <= armed_long / >= armed_short.
  * TRIGGER long/short when armed AND every TF RSI >= oversold(30) / <= overbought(70).
  * Trade opens at the 5m close on trigger; virtual SL = entry +/- sl_pct OR ATR-based.
  * WIN = peak favourable move >= peak_win(1%). On close, win P&L = peak_profit.
  * Trade closes on SL hit, or on a new trigger (direction_change / re_entry).

P&L logic (per user spec):
  - SL hits before 1% achieved -> LOSS = actual SL move (-5% etc.)
  - 1% achieved first -> WIN; on close record P&L = peak_profit (exact peak)

SL modes:
  - fixed: sl_pct = SL_PCT (default 5%)
  - atr:   sl_pct = (atr_value / entry) * atr_mult  (e.g. 2x ATR)

Usage:
  python backtest.py --symbol BTCUSDT --strategies "20/80" --sl-mode fixed
  python backtest.py --all --strategies "20/80,25/75" --sl-mode atr --atr-mult 2.0
  python backtest.py --grid  (full grid search over RSI x SL combos)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import polars as pl
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RSI_CONFIG, TRADE_CONFIG, FETCH_CONFIG, TIMEFRAMES  # noqa: E402

PERIOD = int(RSI_CONFIG['period'])
OVERSOLD = float(RSI_CONFIG['oversold'])
OVERBOUGHT = float(RSI_CONFIG['overbought'])
SL_PCT = float(TRADE_CONFIG['stoploss_pct']) / 100.0
PEAK_WIN = float(TRADE_CONFIG['peak_win_pct'])
WARMUP = int(FETCH_CONFIG['candle_limit'])
TF_MIN = {'5m': 5, '15m': 15, '1h': 60, '4h': 240}
ATR_PERIOD = 14


# ----------------------------------------------------------------------------
# Wilder's RSI (Numba)
# ----------------------------------------------------------------------------
@njit
def wilder_rsi(closes, period):
    n = closes.shape[0]
    rsi = np.full(n, np.nan)
    if n < period + 1:
        return rsi
    gains = np.empty(n - 1)
    losses = np.empty(n - 1)
    for i in range(1, n):
        ch = closes[i] - closes[i - 1]
        gains[i - 1] = ch if ch > 0.0 else 0.0
        losses[i - 1] = -ch if ch < 0.0 else 0.0
    ag = 0.0
    al = 0.0
    for i in range(period):
        ag += gains[i]
        al += losses[i]
    ag /= period
    al /= period
    rsi[period] = np.nan if (ag + al) == 0.0 else 100.0 * ag / (ag + al)
    for k in range(period, n - 1):
        ag = (ag * (period - 1) + gains[k]) / period
        al = (al * (period - 1) + losses[k]) / period
        rsi[k + 1] = np.nan if (ag + al) == 0.0 else 100.0 * ag / (ag + al)
    return rsi


# ----------------------------------------------------------------------------
# Wilder's ATR (Numba)
# ----------------------------------------------------------------------------
@njit
def wilder_atr(highs, lows, closes, period):
    n = closes.shape[0]
    atr = np.full(n, np.nan)
    if n < period + 1:
        return atr
    tr = np.empty(n)
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        hl = highs[i] - lows[i]
        hc = highs[i] - closes[i - 1]
        if hc < 0.0:
            hc = -hc
        lc = lows[i] - closes[i - 1]
        if lc < 0.0:
            lc = -lc
        m = hl
        if hc > m:
            m = hc
        if lc > m:
            m = lc
        tr[i] = m
    a = 0.0
    for i in range(period):
        a += tr[i]
    a /= period
    atr[period] = a
    for k in range(period, n - 1):
        a = (a * (period - 1) + tr[k]) / period
        atr[k + 1] = a
    return atr


# ----------------------------------------------------------------------------
# 1m -> TF resample (Polars)
# ----------------------------------------------------------------------------
def resample_tf(df_1m, tf):
    dur_ns = int(TF_MIN[tf]) * 60_000_000_000
    out = (df_1m.group_by_dynamic('datetime', every=f'{TF_MIN[tf]}m', period=f'{TF_MIN[tf]}m',
                                  closed='left', label='left', start_by='window')
                 .agg(pl.col('close').last().alias('close'),
                      pl.col('open').first().alias('open'),
                      pl.col('high').max().alias('high'),
                      pl.col('low').min().alias('low'),
                      pl.col('volume').sum().alias('volume'),
                      pl.len().alias('n')))
    open_ns = out['datetime'].dt.timestamp('ns').to_numpy().astype(np.int64)
    close_ns = open_ns + dur_ns
    return {
        'open_ns': open_ns,
        'close_ns': close_ns,
        'close': out['close'].to_numpy().astype(np.float64),
        'open': out['open'].to_numpy().astype(np.float64),
        'high': out['high'].to_numpy().astype(np.float64),
        'low': out['low'].to_numpy().astype(np.float64),
        'volume': out['volume'].to_numpy().astype(np.float64),
        'n': np.asarray(out['n'].to_numpy()),
    }


def align_higher(t5_close_ns, h_close_ns, h_rsi):
    idx = np.searchsorted(h_close_ns, t5_close_ns, side='right') - 1
    aligned = np.full(t5_close_ns.shape[0], np.nan)
    valid = idx >= 0
    aligned[valid] = h_rsi[idx[valid]]
    return aligned


def _mask_warmup(rsi):
    if rsi.shape[0] > WARMUP:
        rsi[:WARMUP] = np.nan
    return rsi


def _seed_rsi(rsi):
    if rsi.shape[0] > WARMUP and not np.isnan(rsi[WARMUP - 1]):
        rsi[:WARMUP] = rsi[WARMUP - 1]
    return rsi


# ----------------------------------------------------------------------------
# Full state machine (Numba) with configurable SL mode.
# trades columns: 0 entry, 1 exit, 2 pnl%, 3 is_win, 4 direction,
#                 5 reason(0 SL/1 dir-chg/2 re-entry/3 eod), 6 peak_profit%, 7 close_ns
# sl_mode: 0 = fixed pct, 1 = ATR-based
# ----------------------------------------------------------------------------
@njit
def run_backtest(r5, r15, r1h, r4h, H, L, C, V, T, ATR,
                 armed_long, armed_short, oversold, overbought,
                 sl_pct_fixed, peak_win, sl_mode, atr_mult):
    N = r5.shape[0]
    trades = np.zeros((N, 8))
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
    cur_sl_pct = sl_pct_fixed

    for i in range(N):
        if np.isnan(r5[i]):
            continue

        rs = np.empty(4)
        rs[0] = r5[i]
        rs[1] = r15[i]
        rs[2] = r1h[i]
        rs[3] = r4h[i]

        avg_valid = True
        s = 0.0
        for t in range(4):
            if np.isnan(rs[t]):
                avg_valid = False
                break
            s += rs[t]

        if avg_valid:
            avg = s / 4.0
            if avg <= armed_long:
                if not ready_long:
                    ready_long = True
                    ready_short = False
            if avg >= armed_short:
                if not ready_short:
                    ready_short = True
                    ready_long = False
            if ready_long:
                all_ge = True
                for t in range(4):
                    if rs[t] < oversold:
                        all_ge = False
                        break
                if all_ge:
                    if in_trade:
                        exit_p = C[i]
                        pnl = (exit_p - entry) / entry * 100.0 if direction == 1.0 else (entry - exit_p) / entry * 100.0
                        reason = 2.0 if direction == 1.0 else 1.0
                        trades[nt, 0] = entry
                        trades[nt, 1] = exit_p
                        trades[nt, 2] = pnl
                        trades[nt, 3] = 1.0 if profit_achieved else 0.0
                        trades[nt, 4] = direction
                        trades[nt, 5] = reason
                        trades[nt, 6] = peak_profit
                        trades[nt, 7] = T[i]
                        nt += 1
                        in_trade = False
                    entry = C[i]
                    # SL computation
                    if sl_mode == 1 and (not np.isnan(ATR[i])) and ATR[i] > 0.0:
                        cur_sl_pct = (ATR[i] * atr_mult) / entry
                        if cur_sl_pct <= 0.0:
                            cur_sl_pct = sl_pct_fixed
                    else:
                        cur_sl_pct = sl_pct_fixed
                    stoploss = entry * (1.0 - cur_sl_pct)
                    peak = entry
                    peak_profit = 0.0
                    profit_achieved = False
                    direction = 1.0
                    in_trade = True
                    ready_long = False
            if ready_short:
                all_le = True
                for t in range(4):
                    if rs[t] > overbought:
                        all_le = False
                        break
                if all_le:
                    if in_trade:
                        exit_p = C[i]
                        pnl = (exit_p - entry) / entry * 100.0 if direction == 1.0 else (entry - exit_p) / entry * 100.0
                        reason = 1.0 if direction == 1.0 else 2.0
                        trades[nt, 0] = entry
                        trades[nt, 1] = exit_p
                        trades[nt, 2] = pnl
                        trades[nt, 3] = 1.0 if profit_achieved else 0.0
                        trades[nt, 4] = direction
                        trades[nt, 5] = reason
                        trades[nt, 6] = peak_profit
                        trades[nt, 7] = T[i]
                        nt += 1
                        in_trade = False
                    entry = C[i]
                    if sl_mode == 1 and (not np.isnan(ATR[i])) and ATR[i] > 0.0:
                        cur_sl_pct = (ATR[i] * atr_mult) / entry
                        if cur_sl_pct <= 0.0:
                            cur_sl_pct = sl_pct_fixed
                    else:
                        cur_sl_pct = sl_pct_fixed
                    stoploss = entry * (1.0 + cur_sl_pct)
                    peak = entry
                    peak_profit = 0.0
                    profit_achieved = False
                    direction = -1.0
                    in_trade = True
                    ready_short = False

        # Trade management (SL / peak)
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
                trades[nt, 0] = entry
                trades[nt, 1] = exit_p
                trades[nt, 2] = pnl
                trades[nt, 3] = 1.0 if profit_achieved else 0.0
                trades[nt, 4] = direction
                trades[nt, 5] = 0.0
                trades[nt, 6] = peak_profit
                trades[nt, 7] = T[i]
                nt += 1
                in_trade = False
            elif direction == -1.0 and unfav >= stoploss:
                exit_p = stoploss
                pnl = (entry - exit_p) / entry * 100.0
                trades[nt, 0] = entry
                trades[nt, 1] = exit_p
                trades[nt, 2] = pnl
                trades[nt, 3] = 1.0 if profit_achieved else 0.0
                trades[nt, 4] = direction
                trades[nt, 5] = 0.0
                trades[nt, 6] = peak_profit
                trades[nt, 7] = T[i]
                nt += 1
                in_trade = False

    if in_trade:
        exit_p = C[N - 1]
        pnl = (exit_p - entry) / entry * 100.0 if direction == 1.0 else (entry - exit_p) / entry * 100.0
        trades[nt, 0] = entry
        trades[nt, 1] = exit_p
        trades[nt, 2] = pnl
        trades[nt, 3] = 1.0 if profit_achieved else 0.0
        trades[nt, 4] = direction
        trades[nt, 5] = 3.0
        trades[nt, 6] = peak_profit
        trades[nt, 7] = T[N - 1]
        nt += 1
        in_trade = False

    return trades, nt


# ----------------------------------------------------------------------------
# Per-symbol pipeline
# ----------------------------------------------------------------------------
def load_symbol(symbol, data_dir):
    path = os.path.join(data_dir, symbol, f'{symbol}_1m.parquet')
    if not os.path.exists(path):
        return None
    df = pl.read_parquet(path, columns=['datetime', 'open', 'high', 'low', 'close', 'volume'])
    if df.height < PERIOD + 2:
        return None
    df = df.sort('datetime')

    tf5 = resample_tf(df, '5m')
    r5 = _mask_warmup(wilder_rsi(tf5['close'], PERIOD))
    atr5 = wilder_atr(tf5['high'], tf5['low'], tf5['close'], ATR_PERIOD)
    H = tf5['high']
    L = tf5['low']
    C = tf5['close']
    O = tf5['open']
    V = tf5['volume']
    t5_close = tf5['close_ns']

    higher = {}
    for tf in ('15m', '1h', '4h'):
        t = resample_tf(df, tf)
        r = _seed_rsi(wilder_rsi(t['close'], PERIOD))
        higher[tf] = align_higher(t5_close, t['close_ns'], r)

    return {
        'r5': r5, 'r15': higher['15m'], 'r1h': higher['1h'], 'r4h': higher['4h'],
        'O': O, 'H': H, 'L': L, 'C': C, 'V': V, 't5_close': t5_close, 'ATR': atr5,
    }


def backtest_symbol(symbol, data_dir, armed_long, armed_short,
                    sl_mode=0, atr_mult=2.0):
    data = load_symbol(symbol, data_dir)
    if data is None:
        return None
    sl_mode_int = 1 if sl_mode == 1 else 0
    trades, nt = run_backtest(
        data['r5'], data['r15'], data['r1h'], data['r4h'],
        data['H'], data['L'], data['C'], data['V'], data['t5_close'], data['ATR'],
        armed_long, armed_short, OVERSOLD, OVERBOUGHT,
        SL_PCT, PEAK_WIN, sl_mode_int, atr_mult)
    trades = trades[:nt]
    if nt == 0:
        return None
    pnl = trades[:, 2]
    is_win = trades[:, 3]
    peak_profit_arr = trades[:, 6]
    # P&L override: win trades record peak_profit, not close-based
    win_mask = is_win == 1.0
    trades[win_mask, 2] = peak_profit_arr[win_mask]
    direction = trades[:, 4]
    reason = trades[:, 5]
    # Log-space compounding
    log_eq = 0.0
    log_peak = 0.0
    max_dd = 0.0
    for p in trades[:, 2]:
        x = 1.0 + p / 100.0
        if x <= 0.0:
            log_eq += math.log(1e-12)
        else:
            log_eq += math.log(x)
        if log_eq > log_peak:
            log_peak = log_eq
        dd = 1.0 - math.exp(log_eq - log_peak)
        if dd > max_dd:
            max_dd = dd
    return {
        'symbol': symbol,
        'n_trades': int(nt),
        'n_wins': int(np.sum(is_win)),
        'win_rate': float(np.mean(is_win)) * 100.0,
        'net_pnl': float(np.sum(trades[:, 2])),
        'avg_pnl': float(np.mean(trades[:, 2])),
        'max_dd': float(max_dd) * 100.0,
        'compound_log': float(log_eq),
        'n_long': int(np.sum(direction == 1.0)),
        'n_short': int(np.sum(direction == -1.0)),
        'n_sl': int(np.sum(reason == 0.0)),
        'n_sl_loss': int(np.sum((reason == 0.0) & (is_win == 0.0))),
        'n_dc': int(np.sum(reason == 1.0)),
        'n_re': int(np.sum(reason == 2.0)),
        'n_eod': int(np.sum(reason == 3.0)),
        'curve': trades[:, [7, 2]].copy(),
    }


# ----------------------------------------------------------------------------
# Aggregation + reporting
# ----------------------------------------------------------------------------
def summarize(results, strategy_name):
    results = [r for r in results if r is not None and r['n_trades'] > 0]
    if not results:
        print(f"\n[{strategy_name}] no trades generated across symbols")
        return None
    tot = sum(r['n_trades'] for r in results)
    wins = sum(r['n_wins'] for r in results)
    net = sum(r['net_pnl'] for r in results)
    allpts = np.concatenate([r['curve'] for r in results])
    order = np.argsort(allpts[:, 0])
    all_pnl = allpts[order, 1]
    log_eq = 0.0
    log_peak = 0.0
    max_dd = 0.0
    for p in all_pnl:
        x = 1.0 + p / 100.0
        if x <= 0.0:
            log_eq += math.log(1e-12)
        else:
            log_eq += math.log(x)
        if log_eq > log_peak:
            log_peak = log_eq
        dd = 1.0 - math.exp(log_eq - log_peak)
        if dd > max_dd:
            max_dd = dd
    print("\n" + "=" * 78)
    print(f"STRATEGY {strategy_name}")
    print("=" * 78)
    print(f"Symbols traded      : {len(results)}")
    print(f"Total trades        : {tot}")
    print(f"Win rate (peak>=1%) : {wins/tot*100:.2f}%   ({wins}/{tot})")
    print(f"Net P&L (sum %)     : {net:+.2f}%")
    print(f"Avg trade P&L       : {net/tot:+.3f}%")
    if log_eq < 700:
        print(f"Naive compounded    : {(math.exp(log_eq)-1)*100:+.2f}%")
    else:
        print(f"Naive compounded    : log_return={log_eq:.4f}  [too large for %]")
    print(f"Naive max drawdown  : {max_dd*100:.2f}%")
    print(f"Long / Short trades : {sum(r['n_long'] for r in results)} / {sum(r['n_short'] for r in results)}")
    n_sl = sum(r['n_sl'] for r in results)
    n_sl_loss = sum(r['n_sl_loss'] for r in results)
    print(f"Closed by SL / dir-chg / re-entry / EOD : "
          f"{n_sl} / {sum(r['n_dc'] for r in results)} / "
          f"{sum(r['n_re'] for r in results)} / {sum(r['n_eod'] for r in results)}")
    print(f"SL trades: {n_sl_loss} actual losses | {n_sl - n_sl_loss} wins that peaked then reversed to SL")
    print("-" * 78)
    print("Top 12 symbols by total trades:")
    for r in sorted(results, key=lambda x: -x['n_trades'])[:12]:
        print(f"  {r['symbol']:<16} trades={r['n_trades']:>4}  win={r['win_rate']:5.1f}%  "
              f"net={r['net_pnl']:+8.2f}%  maxDD={r['max_dd']:6.2f}%")
    print("=" * 78)
    return {
        'strategy': strategy_name, 'symbols': len(results), 'trades': tot,
        'win_rate': wins/tot*100, 'net_pnl': net, 'avg_pnl': net/tot,
        'max_dd': max_dd*100, 'log_eq': log_eq, 'n_sl': n_sl, 'n_sl_loss': n_sl_loss,
    }


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def parse_strategy(s):
    a, b = s.split('/')
    return float(a), float(b)


def list_symbols(data_dir):
    return [d for d in os.listdir(data_dir)
            if os.path.isdir(os.path.join(data_dir, d)) and os.path.exists(
                os.path.join(data_dir, d, f'{d}_1m.parquet'))]


def _worker(args):
    symbol, data_dir, al, ash, sl_mode, atr_mult = args
    try:
        return backtest_symbol(symbol, data_dir, al, ash, sl_mode, atr_mult)
    except Exception as e:
        return {'symbol': symbol, 'n_trades': 0, 'error': str(e)}


def run_strategy(symbols, data_dir, al, ash, sl_mode, atr_mult, workers):
    tasks = [(s, data_dir, al, ash, sl_mode, atr_mult) for s in symbols]
    if workers > 1 and len(symbols) > 1:
        with get_context('spawn').Pool(processes=workers) as pool:
            results = pool.map(_worker, tasks)
    else:
        results = [_worker(t) for t in tasks]
    return results


def main():
    ap = argparse.ArgumentParser(description="Fast RSI bot backtester v2 (ATR + Grid)")
    ap.add_argument('--data-dir', default=r'C:/Users/mobil/Downloads/OHCL Downloder/data/futures')
    ap.add_argument('--symbol', default=None)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--topn', type=int, default=0)
    ap.add_argument('--strategies', default='20/80,25/75')
    ap.add_argument('--sl-mode', default='fixed', choices=['fixed', 'atr'])
    ap.add_argument('--atr-mult', type=float, default=2.0)
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 4)
    ap.add_argument('--grid', action='store_true', help='Full grid search')
    args = ap.parse_args()

    if args.symbol:
        symbols = [args.symbol]
    else:
        symbols = list_symbols(args.data_dir)
        if args.topn:
            symbols = symbols[:args.topn]

    sl_mode_int = 1 if args.sl_mode == 'atr' else 0
    print(f"Data dir : {args.data_dir}")
    print(f"Symbols  : {len(symbols)}   Workers: {args.workers}")
    print(f"SL mode  : {args.sl_mode}   ATR mult: {args.atr_mult}")

    t0 = time.time()
    if args.grid:
        run_grid_search(symbols, args.data_dir, args.workers)
    else:
        strategies = [parse_strategy(x) for x in args.strategies.split(',')]
        for (al, ash) in strategies:
            name = f"{al:.0f}/{ash} | SL={args.sl_mode}"
            if args.sl_mode == 'atr':
                name += f" x{args.atr_mult}"
            results = run_strategy(symbols, args.data_dir, al, ash,
                                   sl_mode_int, args.atr_mult, args.workers)
            summarize(results, name)
    print(f"\nTotal wall time: {time.time()-t0:.1f}s")


# ----------------------------------------------------------------------------
# Grid search: RSI thresholds x SL combos, per category
# ----------------------------------------------------------------------------
RSI_GRID = [(15.0, 85.0), (18.0, 82.0), (20.0, 80.0), (22.0, 78.0),
            (25.0, 75.0), (28.0, 72.0), (30.0, 70.0)]
SL_GRID_FIXED = [0.02, 0.03, 0.05, 0.07, 0.10]
SL_GRID_ATR = [1.5, 2.0, 3.0, 4.0, 5.0]

CAT_FILE = r'C:/Users/mobil/Desktop/GitLab/coin_categories.csv'


def load_categories():
    import csv
    cats = {}
    if not os.path.exists(CAT_FILE):
        return cats
    with open(CAT_FILE, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            cats[row['symbol']] = row['category']
    return cats


def run_grid_search(symbols, data_dir, workers):
    cats = load_categories()
    # Group symbols by category
    cat_syms = {}
    for s in symbols:
        c = cats.get(s, 'unknown')
        cat_syms.setdefault(c, []).append(s)
    print(f"\nCategories found: {[(c, len(v)) for c, v in sorted(cat_syms.items())]}")

    all_results = []
    grid = []
    for (al, ash) in RSI_GRID:
        for slp in SL_GRID_FIXED:
            grid.append(('fixed', al, ash, slp, 0.0))
        for am in SL_GRID_ATR:
            grid.append(('atr', al, ash, 0.0, am))
    print(f"Grid combos: {len(grid)} (RSI {len(RSI_GRID)} x SL {len(SL_GRID_FIXED)+len(SL_GRID_ATR)})")

    for cat, syms in sorted(cat_syms.items()):
        if cat in ('stable',):
            continue
        print(f"\n--- Category: {cat} ({len(syms)} symbols) ---")
        for gi, (mode, al, ash, slp, am) in enumerate(grid):
            sl_mode_int = 1 if mode == 'atr' else 0
            results = run_strategy(syms, data_dir, al, ash, sl_mode_int, am, workers)
            results = [r for r in results if r is not None and r['n_trades'] > 0]
            if not results:
                continue
            tot = sum(r['n_trades'] for r in results)
            wins = sum(r['n_wins'] for r in results)
            net = sum(r['net_pnl'] for r in results)
            log_eq = sum(r['compound_log'] for r in results)
            avg_dd = sum(r['max_dd'] for r in results) / len(results)
            label = f"{al:.0f}/{ash:.0f}|{mode}"
            if mode == 'atr':
                label += f"x{am:.1f}"
            else:
                label += f"_{slp*100:.0f}%"
            print(f"  [{cat:<12}] {label:<20} trades={tot:>5} win={wins/tot*100:5.1f}% "
                  f"net={net:+9.1f}% avgDD={avg_dd:5.1f}%")
            all_results.append({
                'category': cat, 'strategy': label, 'mode': mode,
                'armed_long': al, 'armed_short': ash, 'sl_pct': slp, 'atr_mult': am,
                'trades': tot, 'win_rate': wins/tot*100, 'net_pnl': net,
                'log_eq': log_eq, 'avg_dd': avg_dd,
            })

    # save grid results
    import csv as csv_mod
    out = r'C:/Users/mobil/Desktop/GitLab/grid_results.csv'
    with open(out, 'w', newline='', encoding='utf-8') as f:
        if all_results:
            w = csv_mod.DictWriter(f, fieldnames=list(all_results[0].keys()))
            w.writeheader()
            w.writerows(all_results)
    print(f"\nGrid results saved: {out}")
    print(f"Total combos evaluated: {len(all_results)}")

    # best per category
    print("\n" + "=" * 78)
    print("BEST COMBO PER CATEGORY (by log return / drawdown ratio)")
    print("=" * 78)
    by_cat = {}
    for r in all_results:
        by_cat.setdefault(r['category'], []).append(r)
    for cat, rs in sorted(by_cat.items()):
        # score = log_eq / (1 + avg_dd/100)
        best = max(rs, key=lambda r: r['log_eq'] / (1.0 + r['avg_dd'] / 100.0))
        print(f"  {cat:<12} -> {best['strategy']:<20} "
              f"win={best['win_rate']:5.1f}% net={best['net_pnl']:+9.1f}% "
              f"avgDD={best['avg_dd']:5.1f}%")


if __name__ == '__main__':
    main()
