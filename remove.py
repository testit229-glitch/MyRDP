# ============================================
# REMOVE.PY — MANUAL COIN EXCLUSION LIST
# ============================================
# Yahan wo coins add karo jo bot ko TRACK NAHI karne hain.
# Bot startup par aur har daily symbol-check par ye list apply hoti hai.
#
# HOW TO USE:
#   1. EXCLUDED_COINS me sirf BASE coin ka naam likho (bina /USDT ke):
#        "USDC"  -> USDC/USDT:USDT excluded
#        "DOGE"  -> DOGE/USDT:USDT excluded
#   2. EXCLUDED_KEYWORDS me koi bhi substring — jis coin ke naam me ye aaye
#      wo excluded (e.g. "1000" likhne par 1000PEPE, 1000SHIB sab exclude).
#   3. File save karo aur bot restart karo (ya agle daily check ka wait karo).
#
# NOTE: Agar kisi excluded coin par pehle se ACTIVE TRADE chal raha hai,
# to bot us trade ko stoploss tak monitor karta rahega (safe delist),
# bas naye signals nahi lega.
# ============================================

# --- Exact base-coin matches (case-insensitive) ---
EXCLUDED_COINS = [
    # Stablecoins — inme RSI trading ka koi matlab nahi (price ~1.00 pinned)
    "USDC",
    "TUSD",
    "BUSD",
    "FDUSD",
    "DAI",
    "USDP",
    "EURI",

    # Fiat pairs
    "EUR",

    # >>> Apne coins yahan add karo, example: <<<
    # "DOGE",
    # "SHIB",
    # "PEPE",
]

# --- Substring matches (case-insensitive) ---
# Coin ke naam me ye text aaye to exclude. Khali rakho to disabled.
EXCLUDED_KEYWORDS = [
    # "1000",   # uncomment karne par saare 1000X coins (1000PEPE, 1000SHIB...) exclude
]


# ============================================
# INTERNAL HELPERS — neeche kuch change mat karo
# ============================================

_EXCLUDED_SET = {c.strip().upper() for c in EXCLUDED_COINS if c.strip()}
_KEYWORDS = [k.strip().upper() for k in EXCLUDED_KEYWORDS if k.strip()]


def _base(ccxt_symbol):
    """'USDC/USDT:USDT' -> 'USDC'"""
    return ccxt_symbol.split('/')[0].strip().upper()


def is_excluded(ccxt_symbol):
    """True if this symbol should be excluded from tracking."""
    base = _base(ccxt_symbol)
    if base in _EXCLUDED_SET:
        return True
    for kw in _KEYWORDS:
        if kw in base:
            return True
    return False


def filter_symbols(symbols):
    """Return the list with all excluded symbols removed."""
    return [s for s in symbols if not is_excluded(s)]


def excluded_from(symbols):
    """Return which of the given symbols ARE excluded (for logging)."""
    return [s for s in symbols if is_excluded(s)]
