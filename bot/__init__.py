"""RSI Tracker Bot — core package.

Pure modules extracted from the original main.py (Tips 5.1 pragmatic split):
  - bot.trade   : Trade dataclass (active trade state)
  - bot.rsi     : IncrementalRSI + SymbolState (Wilder's RSI + Pine Script logic)
  - bot.db      : DatabaseManager (async SQLite/WAL)
  - bot.server  : StatsServer (aiohttp /health + /stats endpoint, Tip 7.3)

RSITrackerBot orchestration remains in main.py for now — it has too many
internal cross-references and tests importing `from main import X` to move
safely in a single pass. These modules are the self-contained building blocks.
"""
from .trade import Trade
from .rsi import IncrementalRSI, SymbolState
from .db import DatabaseManager
from .server import HealthServer

__all__ = ['Trade', 'IncrementalRSI', 'SymbolState', 'DatabaseManager', 'HealthServer']
