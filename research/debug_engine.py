import os, sys, numpy as np
sys.path.insert(0, r'C:/Users/mobil/Desktop/GitLab')
from backtest import load_symbol, run_backtest, OVERSOLD, OVERBOUGHT, SL_PCT, PEAK_WIN

SYM='BTCUSDT'; DD=r'C:/Users/mobil/Downloads/OHCL Downloder/data/futures'
d = load_symbol(SYM, DD)
for name,a in [('r5',d['r5']),('r15',d['r15']),('r1h',d['r1h']),('r4h',d['r4h'])]:
    print(name, 'len', len(a), 'valid', int(np.sum(~np.isnan(a))),
          'min', np.nanmin(a), 'max', np.nanmax(a),
          'first valid idx', int(np.argmax(~np.isnan(a))) if np.any(~np.isnan(a)) else -1)
print('n5m', len(d['r5']), 't5_close range', d['t5_close'][0], d['t5_close'][-1])

trades, nt = run_backtest(d['r5'],d['r15'],d['r1h'],d['r4h'],d['H'],d['L'],d['C'],d['t5_close'],
                          20.0,80.0,OVERSOLD,OVERBOUGHT,SL_PCT,PEAK_WIN)
print('RAW trades:', nt)
if nt:
    tr = trades[:nt]
    from collections import Counter
    print('reason counts', Counter(tr[:,5].astype(int).tolist()))
    print('direction', Counter(tr[:,4].astype(int).tolist()))
    print('first 5 trades (entry,exit,pnl,win,dir,reason):')
    for row in tr[:5]:
        print('  ', np.round(row[:7],4).tolist(), int(row[7]))
    print('last 5 trades:')
    for row in tr[-5:]:
        print('  ', np.round(row[:7],4).tolist(), int(row[7]))
    # time span of trades
    print('trade close times: first', int(tr[0,7]), 'last', int(tr[-1,7]))
    # avg gap between consecutive trade closes (in 5m bars) -- infer from sorted close_ns
    order=np.argsort(tr[:,7]); sc=tr[order,7]
    gaps=np.diff(sc)/(5*60_000_000_000)
    print('median gap between trades (5m bars):', np.median(gaps))
