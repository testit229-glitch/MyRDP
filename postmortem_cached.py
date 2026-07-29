"""Cached RSI/ATR strategy postmortem for Binance Vision parquet data.

Every worker reads a symbol's parquet data exactly once, prepares its RSI/ATR
arrays, then evaluates every RSI x SL configuration against those arrays.

P&L rule follows the requested logic:
- Stop loss before a 1% favourable move: actual stop-loss loss.
- 1% favourable move first: recorded P&L is maximum favourable excursion.

This is an opportunity/strategy-comparison metric. It is not an executable
live-return simulation because the exact peak is only known after the fact.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from collections import defaultdict
from multiprocessing import get_context

import numpy as np

from backtest import (
    OVERSOLD,
    OVERBOUGHT,
    PEAK_WIN,
    SL_PCT,
    load_symbol,
    run_backtest,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = r"C:/Users/mobil/Downloads/OHCL Downloder/data/futures"
DEFAULT_CATEGORIES = os.path.join(ROOT, "coin_categories.csv")

# Requested threshold families and stop-loss choices.
RSI_CONFIGS = [
    (15.0, 85.0),
    (20.0, 80.0),
    (22.0, 78.0),
    (25.0, 75.0),
    (30.0, 70.0),
]
SL_CONFIGS = [
    ("fixed", 0.05, "fixed_5pct"),
    ("atr", 1.5, "atr_1.5x"),
    ("atr", 2.0, "atr_2x"),
    ("atr", 3.0, "atr_3x"),
    ("atr", 4.0, "atr_4x"),
    ("atr", 5.0, "atr_5x"),
]

# Binance's stock-token style pairs present in the downloaded data.
STOCK_SYMBOLS = {
    "TSLAUSDT", "NVDAUSDT", "MSTRUSDT", "SOXLUSDT", "EWYUSDT",
}
# Commodity / metal pairs. Kept distinct from crypto liquidity tiers.
COMMODITY_SYMBOLS = {
    "XAUUSDT", "XAGUSDT", "PAXGUSDT", "XAUTUSDT", "NATGASUSDT",
}


def load_category_rows(path: str):
    rows = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            symbol = row["symbol"]
            category = row["category"]
            if symbol in STOCK_SYMBOLS:
                category = "stocks"
            elif symbol in COMMODITY_SYMBOLS:
                category = "commodities"
            rows[symbol] = {
                "category": category,
                "volume": float(row["avg_daily_usdt_volume"]),
                "is_meme": bool(int(row["is_meme"])),
            }
    return rows


def evenly_spaced(rows, limit):
    """Deterministic volume-spread sample. Keeps high/mid/low liquidity members."""
    rows = sorted(rows, key=lambda r: -r[1]["volume"])
    if len(rows) <= limit:
        return rows
    indexes = np.linspace(0, len(rows) - 1, num=limit, dtype=np.int64)
    return [rows[i] for i in indexes]


def rolling_volume_ratio(volume: np.ndarray, window: int = 288):
    """Current 5m volume / previous 24h average 5m volume."""
    ratio = np.full(volume.shape[0], np.nan, dtype=np.float64)
    if volume.shape[0] <= window:
        return ratio
    csum = np.empty(volume.shape[0] + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(volume, out=csum[1:])
    mean_prev = (csum[window:-1] - csum[:-window - 1]) / window
    valid = mean_prev > 0.0
    pos = np.arange(window, volume.shape[0])
    ratio[pos[valid]] = volume[pos[valid]] / mean_prev[valid]
    return ratio


def volume_rsi_metrics(data):
    """Volume-vs-RSI relationship on 5m bars for a symbol."""
    r5, r15, r1h, r4h = data["r5"], data["r15"], data["r1h"], data["r4h"]
    avg = (r5 + r15 + r1h + r4h) / 4.0
    ratio = rolling_volume_ratio(data["V"])
    valid = np.isfinite(avg) & np.isfinite(ratio) & (ratio > 0.0)
    if int(valid.sum()) < 50:
        return {
            "volume_rsi_corr": float("nan"),
            "extreme_volume_ratio": float("nan"),
            "neutral_volume_ratio": float("nan"),
            "extreme_bars": 0,
        }
    x = np.abs(avg[valid] - 50.0)
    y = np.log(ratio[valid])
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        corr = float("nan")
    else:
        corr = float(np.corrcoef(x, y)[0, 1])
    extreme = valid & ((avg <= 20.0) | (avg >= 80.0))
    neutral = valid & (np.abs(avg - 50.0) <= 5.0)
    return {
        "volume_rsi_corr": corr,
        "extreme_volume_ratio": float(np.mean(ratio[extreme])) if int(extreme.sum()) else float("nan"),
        "neutral_volume_ratio": float(np.mean(ratio[neutral])) if int(neutral.sum()) else float("nan"),
        "extreme_bars": int(extreme.sum()),
    }


def evaluate_prepared(symbol: str, category: str, days: float, data, armed_long, armed_short, sl_mode, sl_value):
    """Run one strategy against already prepared symbol data."""
    mode_int = 1 if sl_mode == "atr" else 0
    fixed_sl = sl_value if sl_mode == "fixed" else SL_PCT
    atr_mult = sl_value if sl_mode == "atr" else 0.0
    trades, nt = run_backtest(
        data["r5"], data["r15"], data["r1h"], data["r4h"],
        data["H"], data["L"], data["C"], data["V"], data["t5_close"], data["ATR"],
        armed_long, armed_short, OVERSOLD, OVERBOUGHT,
        fixed_sl, PEAK_WIN, mode_int, atr_mult,
    )
    if nt == 0:
        return None
    trades = trades[:nt]
    is_win = trades[:, 3] == 1.0
    # Requested peak-profit accounting.
    trades[is_win, 2] = trades[is_win, 6]
    pnl = trades[:, 2]
    reason = trades[:, 5]

    # Per-symbol chronological drawdown.
    equity = 1.0
    equity_peak = 1.0
    max_dd = 0.0
    for p in pnl:
        equity *= max(1e-12, 1.0 + p / 100.0)
        if equity > equity_peak:
            equity_peak = equity
        dd = 1.0 - equity / equity_peak
        if dd > max_dd:
            max_dd = dd

    return {
        "symbol": symbol,
        "category": category,
        "days": round(days, 2),
        "strategy": f"{armed_long:.0f}/{armed_short:.0f}",
        "sl": "fixed_5pct" if sl_mode == "fixed" else f"atr_{sl_value:g}x",
        "trades": int(nt),
        "wins": int(is_win.sum()),
        "win_rate": float(is_win.mean() * 100.0),
        "net_pnl": float(pnl.sum()),
        "avg_pnl": float(pnl.mean()),
        "median_pnl": float(np.median(pnl)),
        "max_dd": float(max_dd * 100.0),
        "sl_closes": int((reason == 0.0).sum()),
        "actual_sl_losses": int(((reason == 0.0) & ~is_win).sum()),
        "peak_wins": int(is_win.sum()),
    }


def worker(task):
    symbol, metadata, data_dir, min_days = task
    try:
        data = load_symbol(symbol, data_dir)
        if data is None:
            return {"symbol": symbol, "skipped": "unreadable"}
        t = data["t5_close"]
        days = (float(t[-1]) - float(t[0])) / 86_400_000_000_000.0
        category = metadata["category"]
        # Core crypto must have history. Tradfi/commodities are reported separately
        # even if their Binance listing history is shorter.
        required_days = 30.0 if category in {"stocks", "commodities"} else min_days
        if days < required_days:
            return {"symbol": symbol, "skipped": f"only_{days:.1f}_days"}
        results = []
        for low, high in RSI_CONFIGS:
            for mode, value, _ in SL_CONFIGS:
                r = evaluate_prepared(symbol, category, days, data, low, high, mode, value)
                if r is not None:
                    results.append(r)
        return {
            "symbol": symbol,
            "category": category,
            "days": days,
            "volume": volume_rsi_metrics(data),
            "results": results,
        }
    except Exception as exc:
        return {"symbol": symbol, "skipped": f"error:{type(exc).__name__}:{exc}"}


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["category"], row["strategy"], row["sl"])].append(row)
    result = []
    for (category, strategy, sl), rs in groups.items():
        trades = sum(r["trades"] for r in rs)
        wins = sum(r["wins"] for r in rs)
        nets = np.asarray([r["net_pnl"] for r in rs], dtype=np.float64)
        avg_trade = np.asarray([r["avg_pnl"] for r in rs], dtype=np.float64)
        dds = np.asarray([r["max_dd"] for r in rs], dtype=np.float64)
        profitable = int((nets > 0.0).sum())
        actual_sl_losses = sum(r["actual_sl_losses"] for r in rs)
        sl_closes = sum(r["sl_closes"] for r in rs)
        # Opportunity score: median per-trade profit, penalised by median DD.
        # Do not optimise raw net P&L: that would mainly select the largest group.
        median_avg = float(np.median(avg_trade))
        median_dd = float(np.median(dds))
        score = median_avg / (1.0 + median_dd / 100.0)
        result.append({
            "category": category,
            "strategy": strategy,
            "sl": sl,
            "symbols": len(rs),
            "trades": trades,
            "win_rate": wins / trades * 100.0 if trades else 0.0,
            "net_pnl_sum": float(nets.sum()),
            "avg_pnl_trade": sum(r["net_pnl"] for r in rs) / trades if trades else 0.0,
            "median_symbol_net": float(np.median(nets)),
            "median_symbol_avg_trade": median_avg,
            "profitable_symbols_pct": profitable / len(rs) * 100.0,
            "mean_max_dd": float(dds.mean()),
            "median_max_dd": median_dd,
            "actual_sl_loss_pct": actual_sl_losses / sl_closes * 100.0 if sl_closes else 0.0,
            "score": score,
        })
    return result


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Cached RSI/ATR postmortem")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--categories", default=DEFAULT_CATEGORIES)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-per-category", type=int, default=50)
    ap.add_argument("--min-days", type=float, default=180.0)
    ap.add_argument("--symbols", default="", help="Comma-separated exact symbols; bypasses sampling")
    args = ap.parse_args()

    categories = load_category_rows(args.categories)
    if args.symbols:
        wanted = {x.strip().upper() for x in args.symbols.split(",") if x.strip()}
        selected = [(s, m) for s, m in categories.items() if s in wanted]
    else:
        by_cat = defaultdict(list)
        for symbol, meta in categories.items():
            path = os.path.join(args.data_dir, symbol, f"{symbol}_1m.parquet")
            if os.path.exists(path):
                by_cat[meta["category"]].append((symbol, meta))
        selected = []
        for cat, members in sorted(by_cat.items()):
            # Stable pairs are unhelpful for RSI trend research; kept out of grid.
            if cat == "stable":
                continue
            cap = args.limit_per_category
            if cat in {"large", "large_meme", "mid", "mid_meme", "stocks", "commodities"}:
                cap = max(cap, len(members))
            chosen = evenly_spaced(members, cap)
            print(f"{cat:<12}: {len(chosen)}/{len(members)} symbols selected", flush=True)
            selected.extend(chosen)

    if not selected:
        raise SystemExit("No selected parquet symbols")

    print(f"\nPrepared analysis: {len(selected)} symbols x {len(RSI_CONFIGS) * len(SL_CONFIGS)} configs")
    t0 = time.time()
    tasks = [(symbol, meta, args.data_dir, args.min_days) for symbol, meta in selected]
    if args.workers > 1 and len(tasks) > 1:
        with get_context("spawn").Pool(processes=args.workers) as pool:
            worker_results = list(pool.imap_unordered(worker, tasks, chunksize=1))
    else:
        worker_results = [worker(task) for task in tasks]

    symbol_rows = []
    volume_rows = []
    skipped = []
    for r in worker_results:
        if "results" in r:
            symbol_rows.extend(r["results"])
            volume_rows.append({
                "symbol": r["symbol"], "category": r["category"], "days": round(r["days"], 2), **r["volume"],
            })
        else:
            skipped.append(r)

    summary_rows = aggregate(symbol_rows)
    write_csv(os.path.join(ROOT, "postmortem_symbol_results.csv"), symbol_rows)
    write_csv(os.path.join(ROOT, "postmortem_summary.csv"), summary_rows)
    write_csv(os.path.join(ROOT, "volume_rsi_results.csv"), volume_rows)
    with open(os.path.join(ROOT, "postmortem_skipped.json"), "w", encoding="utf-8") as f:
        json.dump(skipped, f, indent=2)

    print(f"\nCompleted in {time.time() - t0:.1f}s")
    print(f"Symbols analysed: {len(volume_rows)} | skipped: {len(skipped)} | strategy rows: {len(summary_rows)}")
    print("\nBest config per category (opportunity score = median avg-trade P&L / DD penalty):")
    by_cat = defaultdict(list)
    for row in summary_rows:
        if row["trades"] >= 10:
            by_cat[row["category"]].append(row)
    for cat, rows in sorted(by_cat.items()):
        best = max(rows, key=lambda r: r["score"])
        print(
            f"  {cat:<12} {best['strategy']:<6} {best['sl']:<12} "
            f"symbols={best['symbols']:<3} trades={best['trades']:<5} "
            f"median/trade={best['median_symbol_avg_trade']:+.3f}% "
            f"medianDD={best['median_max_dd']:.2f}% "
            f"win={best['win_rate']:.1f}%"
        )


if __name__ == "__main__":
    main()
