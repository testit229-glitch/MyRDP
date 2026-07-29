"""
Tests for smart_reconnect_fetch — connection loss recovery.

Critical scenarios covered:
  1. No missed data → skip fetch
  2. Missed candles → correct limit calculated
  3. Full re-init when missed > max_missed_candles
  4. Single TF backfill (timeframe param)
  5. Post-reconnect SL recheck for active trades
  6. Post-reconnect arming check
"""
import sys
import os
import asyncio
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from main import RSITrackerBot
from bot import SymbolState
from config import TIMEFRAMES, RECONNECT_CONFIG, CANDLE_DURATIONS


def _make_bot(symbols=None, active_trades=None, timestamps=None):
    """Minimal RSITrackerBot stub for smart_reconnect_fetch."""
    bot = RSITrackerBot.__new__(RSITrackerBot)
    bot.symbols = symbols or {}
    bot.all_symbols = list((symbols or {}).keys())
    bot.active_trades = active_trades or {}
    bot._trade_lock = asyncio.Lock()
    bot._db_lock = asyncio.Lock()
    bot._partial_retry = {}
    bot._symbol_locks = {}
    bot.ws_manager = None  # smart_reconnect checks self.ws_manager.streams
    # Populate per-symbol locks
    for sym in bot.all_symbols:
        bot._symbol_locks[sym] = asyncio.Lock()

    # Mock DB
    class _MockDB:
        def __init__(self, ts):
            self._ts = ts or {}
            self.db = self
        async def load_candle_timestamps(self):
            return self._ts
        async def save_symbol_state(self, state, commit=True):
            pass
        async def save_candle_timestamps_batch(self, updates):
            pass
        async def commit(self):
            pass
        async def execute(self, *a, **kw):
            pass
    bot.db = _MockDB(timestamps)

    # Track SL rechecks
    bot._sl_checks = []
    async def _track_sl(symbol, close_price, high=None, low=None, candle_open_time=None):
        bot._sl_checks.append((symbol, close_price, high, low, candle_open_time))
    bot._check_active_trades = _track_sl

    # Mock fetch_ohlcv — returns canned data
    bot._fetch_calls = []
    async def _mock_fetch(symbol, tf, semaphore, limit=500, since=None, drop_last=True):
        bot._fetch_calls.append((symbol, tf, limit, since))
        # Return 5 fake candles
        now_ms = int(time.time() * 1000)
        closes = [100.0, 101.0, 102.0, 103.0, 104.0]
        open_times = [now_ms - (5-i)*CANDLE_DURATIONS[tf]*1000 for i in range(5)]
        highs = [c + 1 for c in closes]
        lows = [c - 1 for c in closes]
        last_ts = open_times[-1]
        return symbol, tf, closes, last_ts, open_times, highs, lows
    bot.fetch_ohlcv = _mock_fetch

    # Mock initial_fetch (only called if no timestamps)
    async def _mock_initial():
        bot._initial_called = True
    bot._initial_called = False
    bot.initial_fetch = _mock_initial

    return bot


def _make_symbol_state(symbol, closes=None, period=14):
    """Build a SymbolState with seeded RSI for all TFs."""
    state = SymbolState(symbol)
    closes = closes or [100.0 + i * 0.5 for i in range(30)]
    for tf in TIMEFRAMES:
        state.rsi[tf].initialize_from_candles(closes)
    return state


class TestSmartReconnectFetch:
    """smart_reconnect_fetch — connection loss recovery logic."""

    @pytest.mark.asyncio
    async def test_no_timestamps_triggers_initial_fetch(self):
        """If DB has no timestamps, full initial_fetch should be called."""
        bot = _make_bot(symbols={'BTC/USDT:USDT': _make_symbol_state('BTC/USDT:USDT')})
        await bot.smart_reconnect_fetch()
        assert bot._initial_called is True

    @pytest.mark.asyncio
    async def test_all_up_to_date_no_fetch(self):
        """If all timestamps are recent, no fetch calls should be made."""
        now_ms = int(time.time() * 1000)
        timestamps = {}
        for tf in TIMEFRAMES:
            timestamps[tf] = {'BTC/USDT:USDT': now_ms}
        bot = _make_bot(
            symbols={'BTC/USDT:USDT': _make_symbol_state('BTC/USDT:USDT')},
            timestamps=timestamps
        )
        await bot.smart_reconnect_fetch()
        # No fetch calls — data is up to date
        assert len(bot._fetch_calls) == 0

    @pytest.mark.asyncio
    async def test_missed_candles_triggers_fetch(self):
        """If N candles are missed, fetch should be called with correct limit."""
        # Last timestamp was 3 candles ago
        now_ms = int(time.time() * 1000)
        candle_ms = CANDLE_DURATIONS['5m'] * 1000
        missed_ago = now_ms - (3 * candle_ms)
        timestamps = {
            '5m': {'BTC/USDT:USDT': missed_ago},
            '15m': {'BTC/USDT:USDT': now_ms},
            '1h': {'BTC/USDT:USDT': now_ms},
            '4h': {'BTC/USDT:USDT': now_ms},
        }
        bot = _make_bot(
            symbols={'BTC/USDT:USDT': _make_symbol_state('BTC/USDT:USDT')},
            timestamps=timestamps
        )
        await bot.smart_reconnect_fetch()
        # Should fetch for 5m TF only
        fetched_tfs = [call[1] for call in bot._fetch_calls]
        assert '5m' in fetched_tfs
        # Limit should be missed + safety buffer
        expected_limit = 3 + RECONNECT_CONFIG['safety_buffer_candles']
        for sym, tf, limit, since in bot._fetch_calls:
            if tf == '5m':
                assert limit == expected_limit, f"Expected limit {expected_limit}, got {limit}"

    @pytest.mark.asyncio
    async def test_excessive_missed_triggers_full_reinit(self):
        """If missed > max_missed_candles, full re-init (limit=502) should happen."""
        # Last timestamp was 550 candles ago (> 500 max_missed_candles)
        now_ms = int(time.time() * 1000)
        candle_ms = CANDLE_DURATIONS['5m'] * 1000
        missed_ago = now_ms - (550 * candle_ms)
        timestamps = {
            '5m': {'BTC/USDT:USDT': missed_ago},
            '15m': {'BTC/USDT:USDT': now_ms},
            '1h': {'BTC/USDT:USDT': now_ms},
            '4h': {'BTC/USDT:USDT': now_ms},
        }
        bot = _make_bot(
            symbols={'BTC/USDT:USDT': _make_symbol_state('BTC/USDT:USDT')},
            timestamps=timestamps
        )
        await bot.smart_reconnect_fetch()
        # Full re-init → limit should be FETCH_CONFIG candle_limit (500)
        for sym, tf, limit, since in bot._fetch_calls:
            if tf == '5m':
                assert limit == 500, f"Full re-init expected limit=500, got {limit}"

    @pytest.mark.asyncio
    async def test_single_timeframe_backfill(self):
        """If timeframe='1h' is specified, only that TF should be backfilled."""
        now_ms = int(time.time() * 1000)
        candle_ms = CANDLE_DURATIONS['1h'] * 1000
        missed_ago = now_ms - (2 * candle_ms)
        timestamps = {
            '5m': {'BTC/USDT:USDT': now_ms},
            '15m': {'BTC/USDT:USDT': now_ms},
            '1h': {'BTC/USDT:USDT': missed_ago},  # only 1h is behind
            '4h': {'BTC/USDT:USDT': now_ms},
        }
        bot = _make_bot(
            symbols={'BTC/USDT:USDT': _make_symbol_state('BTC/USDT:USDT')},
            timestamps=timestamps
        )
        await bot.smart_reconnect_fetch(timeframe='1h')
        # Only 1h should be fetched
        fetched_tfs = set(call[1] for call in bot._fetch_calls)
        assert fetched_tfs == {'1h'}, f"Expected only 1h backfill, got {fetched_tfs}"

    @pytest.mark.asyncio
    async def test_post_reconnect_sl_recheck_for_active_trades(self):
        """After reconnect, active trades should be SL-checked with backfilled data."""
        now_ms = int(time.time() * 1000)
        candle_ms = CANDLE_DURATIONS['5m'] * 1000
        missed_ago = now_ms - (2 * candle_ms)
        timestamps = {
            '5m': {'BTC/USDT:USDT': missed_ago},
            '15m': {'BTC/USDT:USDT': now_ms},
            '1h': {'BTC/USDT:USDT': now_ms},
            '4h': {'BTC/USDT:USDT': now_ms},
        }
        bot = _make_bot(
            symbols={'BTC/USDT:USDT': _make_symbol_state('BTC/USDT:USDT')},
            timestamps=timestamps
        )
        # Add active trade
        bot.active_trades['BTC/USDT:USDT'] = {'direction': 'trigger_long', 'entry_price': 100.0}
        await bot.smart_reconnect_fetch()
        # SL check should have been called for BTC
        assert len(bot._sl_checks) >= 1
        assert bot._sl_checks[0][0] == 'BTC/USDT:USDT'
