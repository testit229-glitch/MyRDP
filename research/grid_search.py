"""
Grid search: RSI thresholds x SL types, across coin categories.
Finds best strategy combo per category + overall.

Grid:
  RSI: 15/85, 20/80, 22/78, 25/75, 30/70
  SL : fixed 5% + ATR 1.5x/2x/3x/4x/5x
  => 5 x 6 = 30 combos x 9 categories
"""
from __future__ import annotations
import os, sys, time, csv
from multiprocessing import get_context
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backtest import backtest_symbol, list_symbols, parse_strategy

DATA_DIR = r'C:/Users/mobil/Downloads/OHCL Downloder/data/futures'
CAT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'coin_categories.csv')
OUT_CSV  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'grid_results.csv')
WORKERS  = 8

RSI_GRID = [
    (15.0, 85.0),
    (20.0, 80.0),
    (22.0, 78.0),
    (25.0, 75.0),
    (30.0, 70.0),
]
SL_GRID = [
    ('fixed', 5.0, 'fixed_5'),
    ('atr',   1.5, 'atr_1.5'),
    ('atr',   2.0, 'atr_2'),
    ('atr',   3.0, 'atr_3'),
    ('atr',   4.0, 'atr_4'),
    ('atr',   5.0, 'atr_5'),
]


def load_categories():
    """symbol -> category"""
    cats = {}
    with open(CAT_FILE, newline='', encoding='utf-8') as f:
        r = csv.DictReader(f)
        for row in r:
            cats[row['symbol']] = row['category']
    return cats


def _worker(args):
    symbol, data_dir, al, ash, sl_mode, sl_val = args
    try:
        r = backtest_symbol(symbol, data_dir, al, ash, sl_mode=sl_mode, sl_value=sl_val)
        return r
    except Exception as e:
        return {'symbol': symbol, 'n_trades': 0, 'error': str(e)}


def run_combo(symbols, al, ash, sl_mode, sl_val):
    if WORKERS > 1 and len(symbols) > 1:
        with get_context('spawn').Pool(processes=WORKERS) as pool:
            results = pool.map(_worker, [(s, DATA_DIR, al, ash, sl_mode, sl_val) for s in symbols])
    else:
        results = [_worker((s, DATA_DIR, al, ash, sl_mode, sl_val)) for s in symbols]
    results = [r for r in results if r and r.get('n_trades', 0) > 0]
    if not results:
        return None
    tot = sum(r['n_trades'] for r in results)
    wins = sum(r['n_wins'] for r in results)
    net = sum(r['net_pnl'] for r in results)
    # avg maxDD across symbols (rough portfolio proxy)
    avg_dd = np.mean([r['max_dd'] for r in results])
    # profit factor: sum positive / sum |negative|
    pos = neg = 0.0
    for r in results:
        p = r['net_pnl']
        if p >= 0:
            pos += p
        else:
            neg += -p
    pf = pos / neg if neg > 0 else float('inf')
    return {
        'n_symbols': len(results),
        'n_trades': tot,
        'win_rate': wins / tot * 100.0 if tot else 0.0,
        'net_pnl': net,
        'avg_pnl': net / tot if tot else 0.0,
        'avg_max_dd': float(avg_dd),
        'profit_factor': float(pf),
    }


def main():
    cats = load_categories()
    all_symbols = list_symbols(DATA_DIR)
    # group by category
    by_cat = {}
    for s in all_symbols:
        c = cats.get(s, 'unknown')
        by_cat.setdefault(c, []).append(s)

    print(f"Symbols total: {len(all_symbols)}")
    print("Categories:")
    for c, syms in sorted(by_cat.items()):
        print(f"  {c:<12}: {len(syms)}")

    rows = []
    combos = []
    for (al, ash) in RSI_GRID:
        for (sl_mode, sl_val, sl_name) in SL_GRID:
            combos.append((al, ash, sl_mode, sl_val, sl_name))

    t0 = time.time()
    for idx, (al, ash, sl_mode, sl_val, sl_name) in enumerate(combos, 1):
        tag = f"{al:.0f}/{ash:.0f}|{sl_name}"
        print(f"\n[{idx}/{len(combos)}] {tag} ...", flush=True)
        # run per-category + overall
        for cat, syms in sorted(by_cat.items()):
            if len(syms) == 0:
                continue
            r = run_combo(syms, al, ash, sl_mode, sl_val)
            if r is None:
                continue
            rows.append({
                'strategy': f"{al:.0f}/{ash:.0f}",
                'sl': sl_name,
                'category': cat,
                **r,
            })
        print(f"    elapsed: {time.time()-t0:.1f}s", flush=True)

    # write CSV
    fields = ['strategy', 'sl', 'category', 'n_symbols', 'n_trades',
              'win_rate', 'net_pnl', 'avg_pnl', 'avg_max_dd', 'profit_factor']
    with open(OUT_CSV, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"\nWrote {len(rows)} rows -> {OUT_CSV}")
    print(f"Total time: {time.time()-t0:.1f}s")


if __name__ == '__main__':
    main()
