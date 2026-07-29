"""Validate vectorized Wilder RSI == bot IncrementalRSI, and Polars 1m->TF resample."""
import sys, time, numpy as np
sys.path.insert(0, r'C:/Users/mobil/Desktop/GitLab')
import polars as pl
from numba import njit
from bot.rsi import IncrementalRSI
from config import RSI_CONFIG

PERIOD = RSI_CONFIG['period']

@njit(cache=True)
def wilder_rsi(closes, period):
    n = closes.shape[0]
    rsi = np.full(n, np.nan)
    if n < period + 1:
        return rsi
    gains = np.empty(n - 1); losses = np.empty(n - 1)
    for i in range(1, n):
        ch = closes[i] - closes[i-1]
        gains[i-1] = ch if ch > 0 else 0.0
        losses[i-1] = -ch if ch < 0 else 0.0
    ag = 0.0; al = 0.0
    for i in range(period):
        ag += gains[i]; al += losses[i]
    ag /= period; al /= period
    rsi[period] = (np.nan if (ag + al) == 0 else 100.0 * ag / (ag + al))
    for k in range(period, n - 1):
        ag = (ag * (period - 1) + gains[k]) / period
        al = (al * (period - 1) + losses[k]) / period
        rsi[k + 1] = (np.nan if (ag + al) == 0 else 100.0 * ag / (ag + al))
    return rsi

def pp(*a):
    print(*a, flush=True)

t0 = time.time()
df = pl.read_parquet(r'C:/Users/mobil/Downloads/OHCL Downloder/data/futures/BTCUSDT/BTCUSDT_1m.parquet',
                     columns=['datetime','open','high','low','close','volume']).sort('datetime')
pp('read+sort', round(time.time()-t0,2), 'rows', df.height)

t0 = time.time()
tf5 = (df.group_by_dynamic('datetime', every='5m', period='5m', closed='left', label='left', start_by='window')
         .agg(pl.col('close').last().alias('close'),
              pl.col('high').max().alias('high'),
              pl.col('low').min().alias('low'),
              pl.len().alias('n')))
pp('resample 5m', round(time.time()-t0,2), 'candles', tf5.height, 'first window n=', int(tf5['n'][0]))
closes_full = tf5['close'].to_numpy().astype(np.float64)

# validate on a representative slice to stay fast
closes = closes_full[:4000].copy()
inc = IncrementalRSI(PERIOD)
inc.initialize_from_candles(closes[:PERIOD+1].tolist())
rsi_inc = np.full(closes.shape[0], np.nan)
rsi_inc[PERIOD] = inc.get_rsi()
for j in range(PERIOD+1, closes.shape[0]):
    rsi_inc[j] = inc.update(float(closes[j]))
rsi_vec = wilder_rsi(closes, PERIOD)
mask = ~np.isnan(rsi_vec) & ~np.isnan(rsi_inc)
pp('bars compared:', mask.sum())
pp('MAX ABS DIFF (vec vs IncrementalRSI):', float(np.nanmax(np.abs(rsi_vec[mask]-rsi_inc[mask]))))
pp('vec [:4 valid]:', np.round(rsi_vec[PERIOD:PERIOD+4],6).tolist())
pp('inc [:4 valid]:', np.round(rsi_inc[PERIOD:PERIOD+4],6).tolist())
