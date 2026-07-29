import asyncio
import sys
import os
from collections import defaultdict

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main
from main import RSITrackerBot
from bot import SymbolState
from config import TIMEFRAMES


class _CommitDB:
    async def commit(self):
        pass


class _RecordingDB:
    def __init__(self):
        self.db = _CommitDB()
        self.states = []
        self.timestamps = []
        self.signals = []

    async def save_symbol_state(self, state, commit=True):
        self.states.append(state)

    async def save_symbol_states_batch(self, snapshots):
        self.states.extend(snapshots)

    async def save_candle_timestamps_batch(self, updates):
        self.timestamps.extend(updates)

    async def save_signal(self, symbol, sig, avg_rsi, rsi_values, commit=False):
        self.signals.append((symbol, sig, avg_rsi, rsi_values))


def _seed_state(symbol):
    state = SymbolState(symbol)
    closes = [100.0 + ((-1) ** i) for i in range(30)]
    for tf in TIMEFRAMES:
        state.rsi[tf].initialize_from_candles(closes)
    return state


def _make_core_bot(symbol):
    bot = RSITrackerBot.__new__(RSITrackerBot)
    bot.symbols = {symbol: _seed_state(symbol)}
    bot._symbol_locks = defaultdict(asyncio.Lock)
    bot._partial_retry = defaultdict(set)
    bot._partial_lock = asyncio.Lock()
    bot._db_lock = asyncio.Lock()
    bot._last_candle_time = 0
    bot.pending_updates = []
    bot.batch_counter = 0
    bot.BATCH_SIZE = 100
    bot.db = _RecordingDB()
    bot.active_trades = {}

    async def _noop_check(*args, **kwargs):
        pass

    bot._check_active_trades = _noop_check
    return bot


@pytest.mark.asyncio
async def test_successful_rsi_update_persists_timestamp_and_state_without_signal():
    """Timestamp buffered immediately; RSI state is now saved in periodic
    batches (Flaw 2 fix), not on every candle close."""
    symbol = 'BTC/USDT:USDT'
    bot = _make_core_bot(symbol)
    await bot.process_candle_close(symbol, '5m', 131.0, 1700000000000)
    # Timestamp is buffered immediately (Flaw 1 fix)
    assert bot.pending_updates == [(symbol, '5m', 1700000000000)]
    # RSI state is NO LONGER saved per-candle (Flaw 2 fix: moved to 5-min batch).
    # The test confirms the new contract: no immediate DB write for state.
    assert len(bot.db.states) == 0
    assert bot.db.signals == []


class TestInitialFetchTimeoutQueue:
    @pytest.mark.asyncio
    async def test_timeout_queues_never_started_symbols_for_all_timeframes(self, monkeypatch):
        bot = RSITrackerBot.__new__(RSITrackerBot)
        bot.all_symbols = ['READY/USDT:USDT', 'NEW/USDT:USDT']
        bot.symbols = {'READY/USDT:USDT': _seed_state('READY/USDT:USDT')}
        bot._partial_retry = defaultdict(set)
        bot._partial_lock = asyncio.Lock()
        bot._symbol_locks = defaultdict(asyncio.Lock)

        async def _timeout_impl():
            raise asyncio.TimeoutError

        bot._initial_fetch_impl = _timeout_impl
        monkeypatch.setitem(main.FETCH_CONFIG, 'initial_fetch_timeout', 10)

        await bot.initial_fetch()

        assert bot._partial_retry['NEW/USDT:USDT'] == set(TIMEFRAMES)
        assert 'READY/USDT:USDT' not in bot._partial_retry


class TestRetryPartialMerge:
    @pytest.mark.asyncio
    async def test_retry_subtracts_successful_tfs_without_dropping_concurrent_additions(self):
        symbol = 'ADA/USDT:USDT'
        bot = RSITrackerBot.__new__(RSITrackerBot)
        bot.symbols = {symbol: _seed_state(symbol)}
        bot.symbols[symbol].rsi['1h'].avg_gain = None
        bot.symbols[symbol].rsi['1h'].avg_loss = None
        bot._partial_retry = defaultdict(set, {symbol: {'1h'}})
        bot._partial_lock = asyncio.Lock()
        bot._symbol_locks = defaultdict(asyncio.Lock)
        bot._db_lock = asyncio.Lock()
        bot.db = _RecordingDB()
        bot._concurrent_add_done = False

        async def _mock_fetch(sym, tf, semaphore, limit=500, since=None, drop_last=True):
            async with bot._partial_lock:
                if not bot._concurrent_add_done:
                    bot._partial_retry[symbol].add('4h')
                    bot._concurrent_add_done = True
            closes = [200.0 + i for i in range(30)]
            open_times = [1700000000000 + i * 300000 for i in range(30)]
            return sym, tf, closes, open_times[-1], open_times, [], []

        bot.fetch_ohlcv = _mock_fetch

        await bot._retry_partial_symbols()

        assert bot._partial_retry[symbol] == {'4h'}
        assert bot.symbols[symbol].rsi['1h'].avg_gain is not None


class TestShutdownOrdering:
    @pytest.mark.asyncio
    async def test_close_stops_websocket_before_final_state_and_timestamp_saves(self):
        symbol = 'SOL/USDT:USDT'
        bot = RSITrackerBot.__new__(RSITrackerBot)
        bot.symbols = {symbol: _seed_state(symbol)}
        bot._symbol_locks = defaultdict(asyncio.Lock)
        bot._db_lock = asyncio.Lock()
        bot.pending_updates = [(symbol, '5m', 1700000000000)]
        bot._stats_server = None
        bot.exchange = None
        bot._shutting_down = False
        events = []

        class _DB(_RecordingDB):
            async def save_symbol_state(self, state, commit=True):
                events.append('save_state')
                await super().save_symbol_state(state, commit)

            async def save_symbol_states_batch(self, snapshots):
                events.append('save_state')
                await super().save_symbol_states_batch(snapshots)

            async def save_candle_timestamps_batch(self, updates):
                events.append('save_timestamps')
                await super().save_candle_timestamps_batch(updates)

            async def close(self):
                events.append('db_close')

        class _WS:
            def stop(self):
                events.append('ws_stop')

        class _TG:
            async def close(self):
                events.append('tg_close')

        bot.db = _DB()
        bot.ws_manager = _WS()
        bot.tg_arm = _TG()
        bot.tg_trigger = _TG()
        bot.tg_close = _TG()

        await bot.close()

        assert events[0] == 'ws_stop'
        assert events.index('ws_stop') < events.index('save_state')
        assert events.index('ws_stop') < events.index('save_timestamps')
