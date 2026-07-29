"""
Diamond-level tests: Trade lifecycle (trigger -> peak -> SL -> close),
WIN/SL determination, format_duration, _safe_msg_id edge cases.
Covers GPT.md peak-profit tracking exactly.
"""
import asyncio
from types import SimpleNamespace
import pytest
from main import RSITrackerBot
from main import Trade
from bot.utils import format_duration


def _make_trade(direction='trigger_long', entry=100.0, peak=None, profit_achieved=False,
                stoploss=None, peak_profit_pct=0.0, tp_time=None, peak_time=None,
                start_time=1000.0, trigger_msg_id=None):
    sl = stoploss if stoploss is not None else entry * (0.98 if direction == 'trigger_long' else 1.02)
    return Trade(
        symbol='TEST/USDT:USDT',
        direction=direction,
        entry_price=entry,
        stoploss=sl,
        profit_target=entry * (1.02 if direction == 'trigger_long' else 0.98),
        peak_price=peak if peak is not None else entry,
        peak_profit_pct=peak_profit_pct,
        profit_achieved=profit_achieved,
        start_time=start_time,
        tp_time=tp_time,
        peak_time=peak_time,
        trigger_msg_id=trigger_msg_id,
        last_price=entry,
    )


def _make_bot(closed_list, updates_list):
    """Build a minimal RSITrackerBot with stubbed trade methods."""
    bot = RSITrackerBot.__new__(RSITrackerBot)
    bot.active_trades = {}
    bot._trade_lock = asyncio.Lock()
    bot._db_lock = asyncio.Lock()
    bot._closed = closed_list
    bot._updates = updates_list

    async def _noop_update(trade):
        updates_list.append(trade)
    bot._update_active_trade = _noop_update

    async def _noop_close(symbol, reason, exit_price=None):
        closed_list.append((symbol, reason, exit_price))
    bot._close_trade = _noop_close

    return bot


class TestFormatDuration:
    def _bot(self):
        return RSITrackerBot.__new__(RSITrackerBot)

    def test_none(self):
        assert format_duration(None) == "N/A"

    def test_seconds(self):
        assert format_duration(45) == "45s"

    def test_seconds_zero(self):
        assert format_duration(0) == "0s"

    def test_minutes(self):
        assert format_duration(125) == "2m 5s"

    def test_minutes_exact(self):
        assert format_duration(180) == "3m"

    def test_hours(self):
        assert format_duration(3661) == "1h 1m"

    def test_hours_exact(self):
        assert format_duration(7200) == "2h"

    def test_days(self):
        assert format_duration(90061) == "1d 1h"

    def test_days_exact(self):
        assert format_duration(172800) == "2d"


class TestSafeMsgId:
    def test_valid_positive_int(self):
        assert RSITrackerBot._safe_msg_id(123) == 123

    def test_none_returns_none(self):
        assert RSITrackerBot._safe_msg_id(None) is None

    def test_zero_returns_none(self):
        assert RSITrackerBot._safe_msg_id(0) is None

    def test_negative_returns_none(self):
        assert RSITrackerBot._safe_msg_id(-5) is None

    def test_bool_returns_none(self):
        assert RSITrackerBot._safe_msg_id(True) is None
        assert RSITrackerBot._safe_msg_id(False) is None

    def test_string_returns_none(self):
        assert RSITrackerBot._safe_msg_id("123") is None

    def test_float_returns_none(self):
        assert RSITrackerBot._safe_msg_id(12.5) is None


class TestCheckActiveTrades:
    """WIN/SL determination -- exact GPT.md peak-profit tracking."""

    def _setup(self):
        self._closed = []
        self._updates = []
        return _make_bot(self._closed, self._updates)

    @pytest.mark.asyncio
    async def test_long_peak_update_uses_high_price(self):
        """LONG peak must use candle HIGH (favourable extreme), not close."""
        bot = self._setup()
        trade = _make_trade('trigger_long', entry=100.0, peak=100.0)
        bot.active_trades['TEST'] = trade
        # high=105 (favourable), low=99, close=101
        await bot._check_active_trades('TEST', close_price=101.0, high_price=105.0, low_price=99.0)
        assert trade['peak_price'] == 105.0
        assert abs(trade['peak_profit_pct'] - 5.0) < 0.001  # 5% favourable

    @pytest.mark.asyncio
    async def test_short_peak_update_uses_low_price(self):
        """SHORT peak must use candle LOW (favourable extreme), not close."""
        bot = self._setup()
        trade = _make_trade('trigger_short', entry=100.0, peak=100.0)
        bot.active_trades['TEST'] = trade
        # low=95 (favourable for short), high=101, close=99
        await bot._check_active_trades('TEST', close_price=99.0, high_price=101.0, low_price=95.0)
        assert trade['peak_price'] == 95.0
        assert abs(trade['peak_profit_pct'] - 5.0) < 0.001

    @pytest.mark.asyncio
    async def test_peak_not_downgraded(self):
        """Peak must never decrease even if a later candle is less favourable."""
        bot = self._setup()
        trade = _make_trade('trigger_long', entry=100.0, peak=108.0, peak_profit_pct=8.0)
        bot.active_trades['TEST'] = trade
        # later candle high only 105 (less favourable) -- must NOT lower peak
        await bot._check_active_trades('TEST', close_price=104.0, high_price=105.0, low_price=103.0)
        assert trade['peak_price'] == 108.0
        assert abs(trade['peak_profit_pct'] - 8.0) < 0.001

    @pytest.mark.asyncio
    async def test_win_locks_at_peak_win_pct(self):
        """WIN flag must lock the moment peak reaches peak_win_pct."""
        bot = self._setup()
        trade = _make_trade('trigger_long', entry=100.0, peak=100.0, profit_achieved=False)
        bot.active_trades['TEST'] = trade
        # 1.5% favourable move crosses peak_win_pct (default 1.0)
        await bot._check_active_trades('TEST', close_price=101.0, high_price=101.5, low_price=100.5)
        assert trade['profit_achieved'] is True
        assert trade['tp_time'] is not None

    @pytest.mark.asyncio
    async def test_win_persists_after_sl(self):
        """GPT.md: WIN is determined by peak, independent of later SL hit.
        A trade touching peak_win_pct then hitting SL is still a WIN."""
        bot = self._setup()
        trade = _make_trade('trigger_long', entry=100.0, peak=105.0,
                            peak_profit_pct=5.0, profit_achieved=True, tp_time=2000.0)
        bot.active_trades['TEST'] = trade
        # SL hit
        await bot._check_active_trades('TEST', close_price=98.0, high_price=98.5, low_price=97.0)
        # Trade should be closed via stoploss
        assert len(self._closed) == 1
        assert self._closed[0][1] == 'stoploss'
        # WIN flag must still be True (peak was touched earlier)
        assert trade['profit_achieved'] is True

    @pytest.mark.asyncio
    async def test_sl_hit_closes_long(self):
        """LONG: SL hit when low <= stoploss closes the trade."""
        bot = self._setup()
        trade = _make_trade('trigger_long', entry=100.0, peak=100.0)
        bot.active_trades['TEST'] = trade
        # stoploss = 98 (entry * 0.98); low=97 hits it
        await bot._check_active_trades('TEST', close_price=97.5, high_price=98.5, low_price=97.0)
        assert len(self._closed) == 1
        assert self._closed[0] == ('TEST', 'stoploss', 98.0)

    @pytest.mark.asyncio
    async def test_sl_hit_closes_short(self):
        """SHORT: SL hit when high >= stoploss closes the trade."""
        bot = self._setup()
        trade = _make_trade('trigger_short', entry=100.0, peak=100.0)
        bot.active_trades['TEST'] = trade
        # stoploss = 102 (entry * 1.02); high=103 hits it
        await bot._check_active_trades('TEST', close_price=102.5, high_price=103.0, low_price=102.0)
        assert len(self._closed) == 1
        assert self._closed[0] == ('TEST', 'stoploss', 102.0)

    @pytest.mark.asyncio
    async def test_no_trade_returns_early(self):
        """No active trade -> no-op."""
        bot = self._setup()
        await bot._check_active_trades('MISSING', close_price=100.0)
        assert len(self._closed) == 0
        assert len(self._updates) == 0

    @pytest.mark.asyncio
    async def test_malformed_high_low_falls_back_to_close(self):
        """Non-numeric high/low must fall back to close (no crash)."""
        bot = self._setup()
        trade = _make_trade('trigger_long', entry=100.0, peak=100.0)
        bot.active_trades['TEST'] = trade
        await bot._check_active_trades('TEST', close_price=101.0, high_price="bad", low_price=None)
        assert trade['last_price'] == 101.0

    @pytest.mark.asyncio
    async def test_peak_updates_mark_dirty_without_immediate_db_write(self):
        """Peak persistence is batched instead of committing on every candle."""
        bot = self._setup()
        bot._dirty_trades = set()
        immediate_updates = []

        async def _unexpected_update(trade):
            immediate_updates.append(trade['symbol'])

        bot._update_active_trade = _unexpected_update
        trade = _make_trade('trigger_long', entry=100.0, peak=100.0)
        bot.active_trades['TEST'] = trade

        await bot._check_active_trades('TEST', close_price=101.0, high_price=102.0, low_price=100.0)

        assert immediate_updates == []
        assert bot._dirty_trades == {'TEST'}

    @pytest.mark.asyncio
    async def test_dirty_flush_cannot_overwrite_reentered_trade(self):
        """A stale peak snapshot must match its original trade generation."""
        bot = self._setup()
        trade = _make_trade('trigger_long', entry=100.0, start_time=123.0)
        bot.active_trades['TEST'] = trade
        bot._dirty_trades = {'TEST'}
        calls = []

        class _Db:
            async def executemany(self, query, rows):
                calls.append((query, rows))

            async def commit(self):
                calls.append(('commit', None))

        bot.db = SimpleNamespace(db=_Db())
        await bot._flush_dirty_trades()

        query, rows = calls[0]
        assert 'WHERE symbol=? AND start_time=?' in query
        assert rows[0][-2:] == (trade['symbol'], 123.0)

    @pytest.mark.asyncio
    async def test_last_price_always_updated(self):
        """last_price tracks close price even when no peak/SL change."""
        bot = self._setup()
        trade = _make_trade('trigger_long', entry=100.0, peak=100.0)
        bot.active_trades['TEST'] = trade
        await bot._check_active_trades('TEST', close_price=99.5, high_price=99.8, low_price=99.2)
        assert trade['last_price'] == 99.5
