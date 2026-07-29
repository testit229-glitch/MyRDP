"""Scan all symbols: avg daily USDT volume + date range. Saves to volume_scan.csv."""
import os, sys, time
import polars as pl
import numpy as np
from multiprocessing import Pool

DATA_DIR = r'C:/Users/mobil/Downloads/OHCL Downloder/data/futures'
OUT = r'C:/Users/mobil/Desktop/GitLab/volume_scan.csv'


def scan_one(symbol):
    path = os.path.join(DATA_DIR, symbol, f'{symbol}_1m.parquet')
    if not os.path.exists(path):
        return None
    try:
        df = pl.read_parquet(path, columns=['datetime', 'close', 'volume'])
    except Exception:
        return None
    n = df.height
    if n < 100:
        return None
    dt = df['datetime']
    first_ts = dt[0]
    last_ts = dt[n - 1]
    # span in days
    span_days = max((last_ts - first_ts).total_seconds() / 86400.0, 1.0 / 1440.0)
    close = df['close'].to_numpy().astype(np.float64)
    vol = df['volume'].to_numpy().astype(np.float64)
    # USDT volume per candle = volume * close (approx)
    usdt_vol = np.nansum(vol * close)
    avg_daily_usdt = usdt_vol / span_days
    return {
        'symbol': symbol,
        'n_candles': int(n),
        'span_days': round(span_days, 2),
        'total_usdt_volume': float(usdt_vol),
        'avg_daily_usdt_volume': float(avg_daily_usdt),
        'first_ts': str(first_ts),
        'last_ts': str(last_ts),
    }


def main():
    syms = sorted([d for d in os.listdir(DATA_DIR)
                   if os.path.isdir(os.path.join(DATA_DIR, d))])
    print(f'Scanning {len(syms)} symbols...', flush=True)
    t0 = time.time()
    workers = os.cpu_count() or 8
    with Pool(processes=workers) as pool:
        results = pool.map(scan_one, syms, chunksize=8)
    results = [r for r in results if r is not None]
    df = pl.DataFrame(results).sort('avg_daily_usdt_volume', descending=True)
    df.write_csv(OUT)
    print(f'Done {len(results)} symbols in {time.time()-t0:.1f}s -> {OUT}', flush=True)
    print(df.head(20).to_pandas().to_string(), flush=True)
    print('...', flush=True)
    print(df.tail(10).to_pandas().to_string(), flush=True)


if __name__ == '__main__':
    main()
