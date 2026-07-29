"""
Gold-standard validation: replay BTCUSDT with the bot's REAL SymbolState +
a faithful copy of main.py's trade lifecycle, and compare the resulting trades
trade-by-trade against backtest.run_backtest (the Numba engine).

If the engine is a faithful replica, every trade (entry/exit/pnl/is_win/direction/
reason/close-time) must match exactly.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import polars as pl
from bot.rsi import SymbolState
from config import RSI_CONFIG, TRADE_CONFIG, FETCH_CONFIG

from backtest import (resample_tf, WARMUP, PERIOD, OVERSOLD, OVERBOUGHT,
                      SL_PCT, PEAK_WIN, load_symbol, run_backtest)

SYMBOL = 'BTCUSDT'
DATA_DIR = r'C:/Users/mobil/Downloads/OHCL Downloder/data/futures'
ARMED_LONG, ARMED_SHORT = 20.0, 80.0


def open_trade(direction, c, t_ns):
    sl = c * (1.0 - SL_PCT) if direction == 'trigger_long' else c * (1.0 + SL_PCT)
    return {'direction': direction, 'entry': c, 'stoploss': sl, 'peak': c,
            'peak_profit_pct': 0.0, 'profit_achieved': False, 'entry_idx': t_ns}


def close_record(active, exit_p, reason, t_ns, out):
    is_long = active['direction'] == 'trigger_long'
    pnl = (exit_p - active['entry']) / active['entry'] * 100.0 if is_long \
        else (active['entry'] - exit_p) / active['entry'] * 100.0
    rc = {'stoploss': 0.0, 'direction_change': 1.0, 're_entry': 2.0, 'eod': 3.0}[reason]
    dc = 1.0 if is_long else -1.0
    out.append([active['entry'], exit_p, pnl,
                1.0 if active['profit_achieved'] else 0.0, dc, rc,
                active['peak_profit_pct'], t_ns])


def manage(active, H, L, t_ns, out):
    is_long = active['direction'] == 'trigger_long'
    fav = H if is_long else L
    unfav = L if is_long else H
    if is_long:
        if fav > active['peak']:
            active['peak'] = fav
        profit_pct = (fav - active['entry']) / active['entry'] * 100.0
    else:
        if fav < active['peak']:
            active['peak'] = fav
        profit_pct = (active['entry'] - fav) / active['entry'] * 100.0
    if profit_pct > active['peak_profit_pct']:
        active['peak_profit_pct'] = profit_pct
    if (not active['profit_achieved']) and active['peak_profit_pct'] >= PEAK_WIN:
        active['profit_achieved'] = True
    if is_long and unfav <= active['stoploss']:
        close_record(active, active['stoploss'], 'stoploss', t_ns, out)
        return None
    if (not is_long) and unfav >= active['stoploss']:
        close_record(active, active['stoploss'], 'stoploss', t_ns, out)
        return None
    return active


def replay():
    df = pl.read_parquet(os.path.join(DATA_DIR, SYMBOL, f'{SYMBOL}_1m.parquet'),
                         columns=['datetime', 'open', 'high', 'low', 'close', 'volume']).sort('datetime')
    tf5 = resample_tf(df, '5m')
    tf15 = resample_tf(df, '15m')
    tf1h = resample_tf(df, '1h')
    tf4h = resample_tf(df, '4h')
    n5 = len(tf5['close'])
    c5 = tf5['close'].astype(np.float64)
    h5 = tf5['high'].astype(np.float64)
    l5 = tf5['low'].astype(np.float64)
    t5ns = tf5['close_ns']

    state = SymbolState(SYMBOL)
    for tf, t in (('15m', tf15), ('1h', tf1h), ('4h', tf4h)):
        closes = t['close'].astype(np.float64)
        state.rsi[tf].initialize_from_candles(closes[:WARMUP].tolist())
    state.rsi['5m'].initialize_from_candles(c5[:WARMUP].tolist())

    # events: 5m index -> list of (tf, higher_close_value)
    # events: 5m index -> list of (tf, higher_close_value). Only LIVE higher candles
    # (index >= WARMUP); the seed candles 0..WARMUP-1 are already in the RSI object
    # from initialize_from_candles and must NOT be re-fed (the bot never re-updates them).
    events = {}
    for tf, t in (('15m', tf15), ('1h', tf1h), ('4h', tf4h)):
        hclose = t['close_ns']
        hval = t['close'].astype(np.float64)
        for j in range(WARMUP, len(hclose)):
            idx = int(np.searchsorted(t5ns, hclose[j], side='left'))
            if idx < n5 and t5ns[idx] == hclose[j]:
                events.setdefault(idx, []).append((tf, float(hval[j])))

    active = None
    out = []
    for i in range(n5):
        if i >= WARMUP:
            state.rsi['5m'].update(float(c5[i]))
        for (tf, hv) in events.get(i, []):
            state.rsi[tf].update(hv)
        if i < WARMUP:
            signals = None
        else:
            signals, _, _ = state.update_logic()
        if signals:
            for sig in signals:
                if sig == 'trigger_long':
                    if active:
                        reason = 're_entry' if active['direction'] == 'trigger_long' else 'direction_change'
                        close_record(active, float(c5[i]), reason, t5ns[i], out)
                    active = open_trade('trigger_long', float(c5[i]), t5ns[i])
                elif sig == 'trigger_short':
                    if active:
                        reason = 'direction_change' if active['direction'] == 'trigger_long' else 're_entry'
                        close_record(active, float(c5[i]), reason, t5ns[i], out)
                    active = open_trade('trigger_short', float(c5[i]), t5ns[i])
        if active is not None:
            active = manage(active, float(h5[i]), float(l5[i]), t5ns[i], out)
    if active is not None:
        close_record(active, float(c5[-1]), 'eod', t5ns[-1], out)
    return np.array(out, dtype=np.float64)


def main():
    # Engine
    data = load_symbol(SYMBOL, DATA_DIR)
    eng, nt = run_backtest(data['r5'], data['r15'], data['r1h'], data['r4h'],
                           data['H'], data['L'], data['C'], data['t5_close'],
                           ARMED_LONG, ARMED_SHORT, OVERSOLD, OVERBOUGHT, SL_PCT, PEAK_WIN)
    eng = eng[:nt]
    # Replay (real bot logic)
    rep = replay()

    print(f"Engine trades : {eng.shape[0]}")
    print(f"Replay trades : {rep.shape[0]}")
    # sort both by close time (col 7)
    e = eng[np.argsort(eng[:, 7])]
    r = rep[np.argsort(rep[:, 7])]
    m = min(e.shape[0], r.shape[0])
    max_pnl_diff = np.max(np.abs(e[:m, 2] - r[:m, 2])) if m else 0.0
    wins_match = np.array_equal(e[:m, 3], r[:m, 3])
    dir_match = np.array_equal(e[:m, 4], r[:m, 4])
    reason_match = np.array_equal(e[:m, 5], r[:m, 5])
    max_entry_diff = np.max(np.abs(e[:m, 0] - r[:m, 0])) if m else 0.0
    max_exit_diff = np.max(np.abs(e[:m, 1] - r[:m, 1])) if m else 0.0
    print(f"overlap m={m}")
    print(f"max |pnl diff|      : {max_pnl_diff:.3e}")
    print(f"max |entry diff|    : {max_entry_diff:.3e}")
    print(f"max |exit diff|     : {max_exit_diff:.3e}")
    print(f"is_win/dir/reason match (overlap): {wins_match}/{dir_match}/{reason_match}")
    if max_pnl_diff < 1e-9 and wins_match and dir_match and reason_match:
        print("*** FIELDS MATCH on overlap; only a tail-trade count diff remains ***")
    else:
        for k in range(m):
            if (abs(e[k, 2] - r[k, 2]) > 1e-9 or e[k, 3] != r[k, 3]
                    or e[k, 4] != r[k, 4] or e[k, 5] != r[k, 5]):
                print(f"First mismatch at trade {k}:")
                print("  engine:", np.round(e[k], 4).tolist())
                print("  replay:", np.round(r[k], 4).tolist())
                break
    if e.shape[0] > m:
        print("Extra engine trades (tail):")
        for row in e[m:]:
            print("  eng:", np.round(row, 4).tolist())
    if r.shape[0] > m:
        print("Extra replay trades (tail):")
        for row in r[m:]:
            print("  rep:", np.round(row, 4).tolist())


if __name__ == '__main__':
    main()
