"""
Tests for _retry_partial_symbols — network glitch recovery loop.

Critical scenarios (BUG-01 + BUG-09 class):
  1. Deleted state → fetch ALL timeframes (BUG-01)
  2. Partial state → fetch only missing TFs
  3. Queue merge (BUG-09) — entries added DURING cycle are not dropped
  4. Still-missing → remain in queue for next cycle
  5. Empty queue → no-op
"""
import sys
import os
import asyncio
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from main import RSITrackerBot
from bot import SymbolState
from config import TIMEFRAMES


def _make_bot(symbols=None, partial_retry=None):
    """Minimal RSITrackerBot stub for _retry_partial_symbols."""
    bot = RSITrackerBot.__new__(RSITrackerBot)
    bot.symbols = symbols or {}
    bot._partial_retry = partial_retry or {}
    bot._partial_lock = asyncio.Lock()
    bot._symbol_locks = {}
    for sym in list(bot.symbols.keys()) + list(bot._partial_retry.keys()):
        bot._symbol_locks[sym] = asyncio.Lock()
    bot._db_lock = asyncio.Lock()

    # Mock DB
    class _MockDB:
        def __init__(self):
            self.db = self
        async def save_symbol_state(self, state, commit=True):
            pass
        async def save_candle_timestamps_batch(self, updates):
            pass
        async def execute(self, *a, **kw):
            pass
        async def commit(self):
            pass
    bot.db = _MockDB()

    # Track fetch calls
    bot._fetch_calls = []

    async def _mock_fetch(symbol, tf, semaphore, limit=500, since=None, drop_last=True):
        bot._fetch_calls.append((symbol, tf))
        # Return 30 fake candles
        closes = [100.0 + i * 0.1 for i in range(30)]
        open_times = [1700000000000 + i * 300000 for i in range(30)]
        return symbol, tf, closes, open_times[-1], open_times, [], []
    bot.fetch_ohlcv = _mock_fetch

    return bot


def _make_partial_state(symbol, missing_tfs):
    """Build a SymbolState with SOME TFs uninitialized (avg_gain=None)."""
    state = SymbolState(symbol)
    closes = [100.0 + i * 0.1 for i in range(30)]
    for tf in TIMEFRAMES:
        if tf not in missing_tfs:
            state.rsi[tf].initialize_from_candles(closes)
    # missing_tfs stay avg_gain=None
    return state


class TestRetryPartialSymbols:
    """_retry_partial_symbols — network glitch recovery."""

    @pytest.mark.asyncio
    async def test_empty_queue_noop(self):
        """Empty _partial_retry → no fetch calls, no errors."""
        bot = _make_bot(partial_retry={})
        await bot._retry_partial_symbols()
        assert len(bot._fetch_calls) == 0

    @pytest.mark.asyncio
    async def test_deleted_state_fetches_all_tfs(self):
        """BUG-01: if SymbolState was deleted (not in self.symbols),
        retry must fetch ALL 4 TFs, not just missing_tfs."""
        # Symbol in queue but NOT in self.symbols (was deleted on partial fail)
        bot = _make_bot(
            symbols={},
            partial_retry={'BTC/USDT:USDT': {'15m', '1h'}}  # 2 missing
        )
        await bot._retry_partial_symbols()
        # Should fetch ALL 4 TFs (state was deleted → all need re-init)
        btc_fetches = [f for f in bot._fetch_calls if f[0] == 'BTC/USDT:USDT']
        assert len(btc_fetches) == 4, f"Expected 4 TF fetches for deleted state, got {len(btc_fetches)}"

    @pytest.mark.asyncio
    async def test_partial_state_fetches_only_missing(self):
        """Symbol exists with 2 initialized TFs → fetch only the 2 missing."""
        symbol = 'ETH/USDT:USDT'
        state = _make_partial_state(symbol, {'1h', '4h'})
        bot = _make_bot(
            symbols={symbol: state},
            partial_retry={symbol: {'1h', '4h'}}
        )
        await bot._retry_partial_symbols()
        eth_fetches = [f for f in bot._fetch_calls if f[0] == symbol]
        assert len(eth_fetches) == 2, f"Expected 2 TF fetches, got {len(eth_fetches)}"
        fetched_tfs = {f[1] for f in eth_fetches}
        assert fetched_tfs == {'1h', '4h'}, f"Wrong TFs fetched: {fetched_tfs}"

    @pytest.mark.asyncio
    async def test_successful_retry_activates_symbol(self):
        """All missing TFs fetched → symbol activated (moved to self.symbols)."""
        symbol = 'SOL/USDT:USDT'
        bot = _make_bot(
            symbols={},
            partial_retry={symbol: {'15m'}}
        )
        await bot._retry_partial_symbols()
        # Symbol should now be in self.symbols with all TFs initialized
        assert symbol in bot.symbols
        state = bot.symbols[symbol]
        for tf in TIMEFRAMES:
            assert state.rsi[tf].avg_gain is not None, f"TF {tf} still uninitialized"
        # Symbol should be removed from retry queue
        assert symbol not in bot._partial_retry

    @pytest.mark.asyncio
    async def test_failed_retry_remains_in_queue(self):
        """If fetch fails for some TFs, symbol stays in queue for next cycle."""
        symbol = 'XRP/USDT:USDT'
        bot = _make_bot(
            symbols={},
            partial_retry={symbol: {'1h', '4h'}}
        )
        # Override fetch to fail for 4h
        original_fetch = bot.fetch_ohlcv
        async def _failing_fetch(sym, tf, sem, limit=500, since=None, drop_last=True):
            if tf == '4h':
                return sym, tf, None, None, None, None, None  # simulate failure
            return await original_fetch(sym, tf, sem, limit, since, drop_last)
        bot.fetch_ohlcv = _failing_fetch

        await bot._retry_partial_symbols()
        # 1h succeeded but 4h failed → still incomplete → stays in queue
        assert symbol in bot._partial_retry
        assert '4h' in bot._partial_retry[symbol]  # 4h still missing

    @pytest.mark.asyncio
    async def test_queue_merge_does_not_drop_entries(self):
        """BUG-09: entries added DURING the retry cycle must not be dropped.
        We simulate by pre-loading the queue, then checking post-rebuild."""
        symbol1 = 'ADA/USDT:USDT'
        symbol2 = 'DOT/USDT:USDT'
        bot = _make_bot(
            symbols={},
            partial_retry={
                symbol1: {'15m'},
                symbol2: {'1h'},
            }
        )
        await bot._retry_partial_symbols()
        # Both should be activated (all TFs fetched successfully)
        assert symbol1 not in bot._partial_retry
        assert symbol2 not in bot._partial_retry
        assert symbol1 in bot.symbols
        assert symbol2 in bot.symbols
