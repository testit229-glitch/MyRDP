"""
E2E Integration Test: Full candle-close → RSI → signal → trade lifecycle.

Simulates the complete live path that a symbol takes through the bot,
WITHOUT touching the network or DB:
  1. Initialize RSI from historical candles (incremental Wilder's)
  2. Feed live candle closes one-by-one via update()
  3. Verify armed/trigger signal generation (Pine Script parity)
  4. Verify trade lifecycle: trigger → peak → WIN lock → SL close
  5. Verify direction-change close logic
  6. Verify partial-restore guard (BUG-03)
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
import pytest
from main import RSITrackerBot
from bot import SymbolState
from config import TIMEFRAMES


def _gen_closes(base=100.0, n=30, drift=0.0, volatility=0.5, seed=42):
    """Generate deterministic OHLCV closes for testing."""
    import random
    rng = random.Random(seed)
    closes = [base]
    for _ in range(n - 1):
        change = drift + rng.gauss(0, volatility)
        closes.append(max(0.01, closes[-1] + change))
    return closes


class TestRSIToSignalIntegration:
    """RSI values → armed/trigger logic — end-to-end SymbolState flow."""

    def _make_state_with_data(self, closes_per_tf=None):
        """Build a SymbolState seeded with historical closes per TF."""
        state = SymbolState('TEST/USDT:USDT')
        closes_per_tf = closes_per_tf or {}
        for tf in TIMEFRAMES:
            closes = closes_per_tf.get(tf, _gen_closes(n=30))
            state.rsi[tf].initialize_from_candles(closes)
        return state

    def test_downtrend_arms_long(self):
        """Strong downtrend → avg RSI ≤ 20 → armed_long."""
        closes = _gen_closes(base=100.0, n=30, drift=-0.8, volatility=0.3)
        state = self._make_state_with_data({tf: closes for tf in TIMEFRAMES})
        signals, avg_rsi, rsi_values = state.update_logic()
        assert 'armed_long' in signals
        assert state.ready_for_long is True

    def test_uptrend_arms_short(self):
        """Strong uptrend → avg RSI ≥ 80 → armed_short."""
        closes = _gen_closes(base=100.0, n=30, drift=0.8, volatility=0.3)
        state = self._make_state_with_data({tf: closes for tf in TIMEFRAMES})
        signals, avg_rsi, rsi_values = state.update_logic()
        assert 'armed_short' in signals
        assert state.ready_for_short is True

    def test_neutral_no_signal(self):
        """Sideways market → no arming."""
        closes = _gen_closes(base=100.0, n=30, drift=0.0, volatility=0.1)
        state = self._make_state_with_data({tf: closes for tf in TIMEFRAMES})
        signals, avg_rsi, rsi_values = state.update_logic()
        assert signals == [] or signals is None

    def test_armed_then_trigger_long(self):
        """Armed long → all RSI ≥ 30 → trigger_long."""
        low_closes = _gen_closes(base=100.0, n=30, drift=-0.9, volatility=0.2)
        state = self._make_state_with_data({tf: low_closes for tf in TIMEFRAMES})
        state.update_logic()
        assert state.ready_for_long is True

        up_closes = [low_closes[-1] + i * 1.0 for i in range(1, 20)]
        for c in up_closes:
            for tf in TIMEFRAMES:
                state.rsi[tf].update(c)

        signals, avg_rsi, rsi_values = state.update_logic()
        assert 'trigger_long' in signals
        assert state.ready_for_long is False  # consumed


class TestTradeLifecycleE2E:
    """Full trade lifecycle: trigger → peak → WIN → close."""

    def _make_bot(self):
        """Minimal RSITrackerBot stub for trade methods."""
        bot = RSITrackerBot.__new__(RSITrackerBot)
        bot.active_trades = {}
        import asyncio
        bot._trade_lock = asyncio.Lock()
        bot._db_lock = asyncio.Lock()
        bot._dirty_trades = set()
        bot._notification_tasks = set()
        bot._closed = []
        bot._updates = []
        class _MockTg:
            async def alert_trigger_long(self, *a, **kw): return 1
            async def alert_trigger_short(self, *a, **kw): return 1
        bot.tg_trigger = _MockTg()
        bot.tg_close = _MockTg()

        async def _noop_update(trade):
            bot._updates.append(trade)
        bot._update_active_trade = _noop_update

        async def _noop_save(trade):
            return True
        bot._save_active_trade = _noop_save

        async def _noop_close(symbol, reason, exit_price=None):
            bot._closed.append((symbol, reason, exit_price))
        bot._close_trade = _noop_close
        return bot

    @pytest.mark.asyncio
    async def test_full_win_lifecycle(self):
        """Trigger → peak 1.5% → WIN locked → SL hit → closed as WIN."""
        bot = self._make_bot()
        await bot._start_trade('TEST', 'trigger_long', 100.0, trigger_msg_id=1)
        assert 'TEST' in bot.active_trades

        await bot._check_active_trades('TEST', close_price=101.0, high_price=101.5, low_price=100.5)
        trade = bot.active_trades['TEST']
        assert trade['profit_achieved'] is True

        await bot._check_active_trades('TEST', close_price=96.0, high_price=97.0, low_price=95.0)
        assert len(bot._closed) == 1
        assert bot._closed[0][1] == 'stoploss'
        assert trade['profit_achieved'] is True

    @pytest.mark.asyncio
    async def test_full_loss_lifecycle(self):
        """Trigger → SL hit before 1% → closed as LOSS."""
        bot = self._make_bot()
        await bot._start_trade('TEST', 'trigger_long', 100.0, trigger_msg_id=1)

        await bot._check_active_trades('TEST', close_price=96.0, high_price=97.0, low_price=94.0)
        assert len(bot._closed) == 1
        assert bot._closed[0][1] == 'stoploss'
        trade = bot.active_trades['TEST']
        assert trade['profit_achieved'] is False

    @pytest.mark.asyncio
    async def test_direction_change_closes_short_opens_long(self):
        """Short trade open → trigger_long fires → short closed as direction_change."""
        bot = self._make_bot()

        async def _noop_save(trade):
            pass
        bot._save_active_trade = _noop_save

        async def _noop_close_locked(symbol, reason, exit_price=None):
            bot._closed.append((symbol, reason, exit_price))
            return None
        bot._close_trade_locked = _noop_close_locked

        async def _noop_send_notif(*args):
            pass
        bot._send_trade_close_notification = _noop_send_notif

        def _safe_msg_id(x):
            return x
        bot._safe_msg_id = staticmethod(_safe_msg_id)

        await bot._start_trade('TEST', 'trigger_short', 100.0, trigger_msg_id=1)
        assert bot.active_trades['TEST']['direction'] == 'trigger_short'

        await bot._pcc_handle_trade_signal('TEST', 'trigger_long', 105.0, 50.0, {})

        assert len(bot._closed) == 1
        assert bot._closed[0][1] == 'direction_change'
        assert bot.active_trades['TEST']['direction'] == 'trigger_long'

    @pytest.mark.asyncio
    async def test_trigger_persists_trade_before_blocked_telegram_alert(self):
        """Telegram latency must not delay the active-trade lifecycle state."""
        bot = self._make_bot()
        started = asyncio.Event()
        release = asyncio.Event()
        saved = []

        async def _blocked_alert(*args, **kwargs):
            started.set()
            await release.wait()
            return 123

        async def _save(trade):
            saved.append(trade['symbol'])

        async def _update_message_id(symbol, start_time, message_id):
            saved.append((symbol, message_id))

        bot.tg_trigger.alert_trigger_long = _blocked_alert
        bot._save_active_trade = _save
        bot._update_trigger_message_id = _update_message_id

        await bot._pcc_handle_trade_signal('TEST', 'trigger_long', 100.0, 50.0, {})

        assert bot.active_trades['TEST']['direction'] == 'trigger_long'
        assert saved == ['TEST']
        await started.wait()
        release.set()
        await asyncio.gather(*bot._notification_tasks)
        assert bot.active_trades['TEST']['trigger_msg_id'] == 123
        assert saved == ['TEST', ('TEST', 123)]


class TestPartialRestoreGuard:
    """BUG-03: partially-restored symbol must not crash on update()."""

    def test_partial_tf_does_not_crash(self):
        """A SymbolState with 1 uninitialized TF must not raise RuntimeError
        when update_logic() is called — get_avg_rsi returns None gracefully."""
        state = SymbolState('TEST/USDT:USDT')
        for tf in ['5m', '15m', '1h']:
            state.rsi[tf].initialize_from_candles(_gen_closes(n=30))
        assert state.rsi['4h'].avg_gain is None

        signals, avg_rsi, rsi_values = state.update_logic()
        assert signals is None
