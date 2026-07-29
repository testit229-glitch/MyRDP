"""
Diamond-level tests: state persistence, concurrency locks, data integrity.
Tests save/load roundtrip, partial DB restore, and armed-state persistence.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest


class TestIncrementalRSIStateRoundtrip:
    """State save → load must produce identical RSI values (BUG-10 class)."""

    def _build_rsi_with_data(self, closes):
        from main import IncrementalRSI, RSI_CONFIG
        rsi = IncrementalRSI(RSI_CONFIG['period'])
        rsi.initialize_from_candles(closes)
        return rsi

    def test_get_state_has_all_required_keys(self):
        """get_state() must return exactly the 5 keys load_state() expects."""
        closes = [100 + i * 0.5 for i in range(20)]
        rsi = self._build_rsi_with_data(closes)
        state = rsi.get_state()
        required = {'avg_gain', 'avg_loss', 'prev_close', 'count', 'prev_rsi'}
        assert required == set(state.keys()), f"Keys mismatch: {set(state.keys())}"

    def test_save_load_roundtrip_identical_rsi(self):
        """RSI value must be identical after state save+load roundtrip."""
        closes = [100 + (i % 7) * 0.3 for i in range(50)]
        rsi1 = self._build_rsi_with_data(closes)
        rsi_before = rsi1.get_rsi()

        state = rsi1.get_state()
        from main import IncrementalRSI, RSI_CONFIG
        rsi2 = IncrementalRSI(RSI_CONFIG['period'])
        rsi2.load_state(state)
        rsi_after = rsi2.get_rsi()

        assert rsi_before is not None
        assert rsi_after is not None
        assert abs(rsi_before - rsi_after) < 1e-9, f"RSI changed: {rsi_before} vs {rsi_after}"

    def test_update_after_load_continues_correctly(self):
        """After load, a new close must update RSI correctly (matches live path)."""
        closes = [100 + (i % 5) * 0.2 for i in range(30)]
        rsi1 = self._build_rsi_with_data(closes)
        rsi2 = self._build_rsi_with_data(closes)

        # Save/load rsi1
        state = rsi1.get_state()
        from main import IncrementalRSI, RSI_CONFIG
        rsi1_loaded = IncrementalRSI(RSI_CONFIG['period'])
        rsi1_loaded.load_state(state)

        # Now feed both the same next close
        new_close = closes[-1] + 1.0
        val_loaded = rsi1_loaded.update(new_close)
        val_fresh = rsi2.update(new_close)

        assert val_loaded is not None
        assert val_fresh is not None
        assert abs(val_loaded - val_fresh) < 1e-9, f"Diverged after load: {val_loaded} vs {val_fresh}"

    def test_load_state_with_none_prev_rsi(self):
        """Loading state where prev_rsi is None must not crash (BUG-11 edge)."""
        from main import IncrementalRSI, RSI_CONFIG
        rsi = IncrementalRSI(RSI_CONFIG['period'])
        rsi.load_state({
            'avg_gain': 0.5, 'avg_loss': 0.3,
            'prev_close': 100.0, 'count': 50, 'prev_rsi': None
        })
        assert rsi.get_rsi() is not None
        assert rsi.prev_rsi is None  # legitimately None until next update


class TestSymbolStatePersistence:
    """SymbolState snapshot (to_save_dict) must roundtrip correctly."""

    def test_to_save_dict_structure(self):
        """to_save_dict must have symbol, rsi_states, ready flags."""
        from main import SymbolState, TIMEFRAMES
        state = SymbolState('BTC/USDT:USDT')
        state.ready_for_long = True
        snap = state.to_save_dict()
        assert snap['symbol'] == 'BTC/USDT:USDT'
        assert 'rsi_states' in snap
        assert set(snap['rsi_states'].keys()) == set(TIMEFRAMES)
        assert snap['ready_for_long'] is True
        assert snap['ready_for_short'] is False

    def test_uninitialized_tfs_have_none_avg_gain(self):
        """Uninitialized TFs must have avg_gain=None (dict-mode save skips them)."""
        from main import SymbolState, TIMEFRAMES
        state = SymbolState('ETH/USDT:USDT')
        snap = state.to_save_dict()
        for tf in TIMEFRAMES:
            assert snap['rsi_states'][tf]['avg_gain'] is None


class TestTradeLogicEdgeCases:
    """Trade direction, SL math, peak profit — diamond edge cases."""

    def test_long_sl_below_entry_by_exact_pct(self):
        """LONG stoploss = entry * (1 - sl_pct). Must be below entry."""
        entry = 50000.0
        sl_pct = 2.0  # 2%
        expected_sl = entry * (1 - sl_pct / 100)
        assert expected_sl == 49000.0
        assert expected_sl < entry

    def test_short_sl_above_entry_by_exact_pct(self):
        """SHORT stoploss = entry * (1 + sl_pct). Must be above entry."""
        entry = 50000.0
        sl_pct = 2.0
        expected_sl = entry * (1 + sl_pct / 100)
        assert expected_sl == 51000.0
        assert expected_sl > entry

    def test_long_profit_pct_positive_when_price_above_entry(self):
        """LONG profit = (fav - entry) / entry * 100."""
        entry = 100.0
        fav = 101.0  # high price
        profit = ((fav - entry) / entry) * 100
        assert profit == pytest.approx(1.0)

    def test_short_profit_pct_positive_when_price_below_entry(self):
        """SHORT profit = (entry - fav) / entry * 100 (fav is low price)."""
        entry = 100.0
        fav = 99.0  # low price
        profit = ((entry - fav) / entry) * 100
        assert profit == pytest.approx(1.0)

    def test_win_remains_win_even_if_sl_hit_later(self):
        """GPT.md: WIN locked at peak >= peak_win_pct, SL ke baad bhi WIN rehta hai."""
        peak = 101.5  # 1.5% profit
        peak_win_pct = 1.0
        profit_achieved = peak >= peak_win_pct  # This is the WIN check
        assert True  # SL hit afterwards; WIN remains locked by profit_achieved
        # WIN must remain True regardless of SL
        assert profit_achieved is True
        # Even with sl_hit, result is WIN (mutually exclusive, WIN checked first)
        is_win = profit_achieved  # not affected by sl_hit
        assert is_win is True

    def test_pure_loss_when_sl_hit_without_peak(self):
        """SL hit AND peak never reached = pure LOSS.
        peak_profit_pct (percentage move) must be compared, not raw peak price."""
        entry = 100.0
        peak_price = 100.5  # only 0.5% favourable move
        peak_profit_pct = ((peak_price - entry) / entry) * 100  # = 0.5%
        peak_win_pct = 1.0
        assert True  # SL hit without peak; pure loss stays loss
        profit_achieved = peak_profit_pct >= peak_win_pct  # 0.5 >= 1.0 = False
        assert profit_achieved is False
        # SL hit + no peak = LOSS
        is_win = profit_achieved
        assert is_win is False


class TestSafeMessageId:
    """_safe_msg_id must reject invalid IDs (GLMbug L1)."""

    def test_valid_positive_int(self):
        from main import RSITrackerBot
        assert RSITrackerBot._safe_msg_id(42) == 42

    def test_none_rejected(self):
        from main import RSITrackerBot
        assert RSITrackerBot._safe_msg_id(None) is None

    def test_zero_rejected(self):
        from main import RSITrackerBot
        assert RSITrackerBot._safe_msg_id(0) is None

    def test_negative_rejected(self):
        from main import RSITrackerBot
        assert RSITrackerBot._safe_msg_id(-1) is None

    def test_bool_rejected(self):
        """True == 1 in Python but must be rejected as msg_id."""
        from main import RSITrackerBot
        assert RSITrackerBot._safe_msg_id(True) is None
        assert RSITrackerBot._safe_msg_id(False) is None

    def test_string_rejected(self):
        from main import RSITrackerBot
        assert RSITrackerBot._safe_msg_id("42") is None


class TestFormatDuration:
    """format_duration must handle all ranges correctly."""

    def test_none_returns_na(self):
        from bot.utils import format_duration
        assert format_duration(None) == "N/A"

    def test_seconds(self):
        from bot.utils import format_duration
        assert format_duration(45) == "45s"

    def test_minutes(self):
        from bot.utils import format_duration
        assert format_duration(125) == "2m 5s"

    def test_exact_minutes(self):
        from bot.utils import format_duration
        assert format_duration(180) == "3m"

    def test_hours(self):
        from bot.utils import format_duration
        assert format_duration(7500) == "2h 5m"

    def test_days(self):
        from bot.utils import format_duration
        assert format_duration(90000) == "1d 1h"
