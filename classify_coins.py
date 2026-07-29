"""Classify 704 symbols into categories by avg daily USDT volume + name patterns.

Categories:
  - stable  : stablecoins / gold-backed (USDC, USDT, PAXG, XAU, DAI...) - basically zero volatility
  - large   : avg daily USDT vol >= 500M  (BTC, ETH, SOL tier)
  - mid     : 100M - 500M
  - low     : 30M - 100M
  - shit    : < 30M  (low liquidity meme/unknown coins)

Also flags meme/shitcoins by name pattern (DOGE, SHIB, PEPE, FLOKI, BONK, WIF, etc.)
"""
import csv
import os

SCAN = r'C:/Users/mobil/Desktop/GitLab/volume_scan.csv'
OUT = r'C:/Users/mobil/Desktop/GitLab/coin_categories.csv'

# Known stablecoins / precious-metal pegs (near-zero volatility)
STABLES = {
    'USDCUSDT', 'USDTUSDT', 'BUSDCUSDT', 'FDUSDUSDT', 'TUSDUSDT', 'DAIUSDT',
    'USDPUSDT', 'PAXGUSDT', 'XAUTUSDT', 'XAUUSDT', 'XAGUSDT', 'EURUSDT',
    'GBPUSDT', 'TRYUSDT', 'BUSDUSDT', 'USTCUSDT', 'USTUSDT', 'FRAXUSDT',
    'STABLEUSDT', 'STBLUSDT', 'USDSUSDT',
}

# Meme / shitcoin name patterns
MEME_PATTERNS = (
    'DOGE', 'SHIB', 'PEPE', 'FLOKI', 'BONK', 'WIF', 'MEME', 'MELANIA', 'TRUMP',
    'PNUT', 'CHILLGUY', 'TURBO', 'BOME', 'MOODENG', 'NEIRO', 'FARTCOIN', 'PUMP',
    'PIPPIN', 'GOAT', 'AI16Z', 'MUBARAK', 'BANANAS', 'USELESS', 'GRIFFAIN',
    'SWARMS', 'ZEREBRO', 'JELLY', 'SIREN', 'COOKIE', 'VINE', 'POPCAT', 'BONK',
    '1000PEPE', '1000SHIB', '1000BONK', '1000FLOKI', '1000SATS', '1000LUNC',
    '1000WHY', '1000XEC', '1000RATS', '1000CATUSDT', '1000CHEEMS', '1000BABYDOGE',
    'MUA', 'GIGGLE', 'BIRA', 'COCK',
)


def is_meme(symbol):
    up = symbol.upper()
    if any(up.startswith(p) or up == p for p in MEME_PATTERNS):
        return True
    if 'INU' in up:
        return True
    return False


def categorize(avg_daily_vol, symbol):
    up = symbol.upper()
    if up in STABLES:
        return 'stable'
    if is_meme(symbol):
        # meme coins categorized by volume but flagged
        if avg_daily_vol >= 500e6:
            return 'large_meme'
        elif avg_daily_vol >= 100e6:
            return 'mid_meme'
        elif avg_daily_vol >= 30e6:
            return 'low_meme'
        else:
            return 'shit_meme'
    if avg_daily_vol >= 500e6:
        return 'large'
    elif avg_daily_vol >= 100e6:
        return 'mid'
    elif avg_daily_vol >= 30e6:
        return 'low'
    else:
        return 'shit'


def main():
    rows = []
    with open(SCAN, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            sym = r['symbol']
            try:
                vol = float(r['avg_daily_usdt_volume'])
            except (ValueError, KeyError):
                continue
            cat = categorize(vol, sym)
            rows.append((sym, cat, vol, is_meme(sym)))

    # write CSV
    with open(OUT, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['symbol', 'category', 'avg_daily_usdt_volume', 'is_meme'])
        for sym, cat, vol, meme in rows:
            w.writerow([sym, cat, f'{vol:.2f}', int(meme)])

    # summary
    from collections import Counter
    c = Counter(r[1] for r in rows)
    print(f"Total symbols: {len(rows)}")
    print("Category counts:")
    for cat in ['stable', 'large', 'large_meme', 'mid', 'mid_meme', 'low', 'low_meme', 'shit', 'shit_meme']:
        if cat in c:
            print(f"  {cat:<12}: {c[cat]}")
    print(f"\nWrote: {OUT}")


if __name__ == '__main__':
    main()
