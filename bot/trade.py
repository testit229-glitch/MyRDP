# ============================================
# TRADE DATA MODEL (Tip 5.4: dataclass with slots)
# Extracted from main.py for cleaner architecture.
# ============================================
from dataclasses import dataclass
from typing import Optional


@dataclass(slots=True)
class Trade:
    """Active trade tracker. Replaces the raw dict that was typo-prone
    (the last_price=None crash came from an unguarded dict key access).
    Keeps dict-style access (__getitem__/get) for backward compatibility
    with tests and any call site still using trade['key']."""
    symbol: str
    direction: str            # 'trigger_long' or 'trigger_short'
    entry_price: float
    stoploss: float
    profit_target: float
    peak_price: float         # highest for LONG, lowest for SHORT
    peak_profit_pct: float = 0.0
    profit_achieved: bool = False
    start_time: float = 0.0
    tp_time: Optional[float] = None
    peak_time: Optional[float] = None
    trigger_msg_id: Optional[int] = None
    last_price: float = 0.0
    trigger_candle_open_time: Optional[int] = None  # ms epoch; SL/peak checks skip this candle (no look-ahead)

    # --- dict-style backward-compat shim ---
    def __getitem__(self, key):
        return getattr(self, key)

    def __setitem__(self, key, value):
        setattr(self, key, value)

    def get(self, key, default=None):
        return getattr(self, key, default)
