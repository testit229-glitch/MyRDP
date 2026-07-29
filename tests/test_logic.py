"""
Unit tests for SymbolState logic — armed/trigger state transitions.
Verifies that the Pine Script logic is correctly replicated in Python.
"""
import sys
import os
# GLMbug H4: insert the project root (parent of tests/) instead of a hardcoded
# container path so tests run from any checkout / CI environment.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from main import SymbolState, IncrementalRSI, RSI_CONFIG, LOGIC_CONFIG, TIMEFRAMES


def _set_rsi_values(state, rsi_map):
    """
    Helper: Force set RSI values on a state for testing logic transitions.
    Bypasses Wilder's smoothing to isolate the ARM/TRIGGER logic tests.
    """
    for tf, rsi_val in rsi_map.items():
        rsi = state.rsi[tf]
        rsi.avg_gain = rsi_val if rsi_val is not None else None
        rsi.avg_loss = (100.0 - rsi_val) if rsi_val is not None else None
        rsi.prev_close = 100.0  # Dummy
        rsi.count = 100
        rsi.prev_rsi = rsi_val


class TestArmedLogic:
    """Tests for the armed_long / armed_short logic."""

    def test_armed_long_when_avg_rsi_below_threshold(self):
        """When avg RSI ≤ armed_long_threshold (20), should arm for LONG."""
        state = SymbolState("BTC/USDT:USDT")
        # Set all TFs to RSI 18 (avg = 18 ≤ 20)
        _set_rsi_values(state, {'5m': 18.0, '15m': 18.0, '1h': 18.0, '4h': 18.0})
        assert state.get_avg_rsi() == pytest.approx(18.0)
        
        signals, _, _ = state.update_logic()
        assert signals is not None
        assert 'armed_long' in signals
        assert state.ready_for_long is True
        assert state.ready_for_short is False

    def test_armed_short_when_avg_rsi_above_threshold(self):
        """When avg RSI ≥ armed_short_threshold (80), should arm for SHORT."""
        state = SymbolState("ETH/USDT:USDT")
        _set_rsi_values(state, {'5m': 82.0, '15m': 82.0, '1h': 82.0, '4h': 82.0})
        assert state.get_avg_rsi() == pytest.approx(82.0)
        
        signals, _, _ = state.update_logic()
        assert signals is not None
        assert 'armed_short' in signals
        assert state.ready_for_short is True
        assert state.ready_for_long is False

    def test_no_signal_in_neutral_zone(self):
        """RSI between 20-80 should not arm anything."""
        state = SymbolState("SOL/USDT:USDT")
        _set_rsi_values(state, {'5m': 50.0, '15m': 50.0, '1h': 50.0, '4h': 50.0})
        
        signals, _, _ = state.update_logic()
        assert signals is None, f"Neutral RSI should not trigger, got {signals}"
        assert state.ready_for_long is False
        assert state.ready_for_short is False

    def test_armed_state_persists(self):
        """Once armed, calling update_logic again should NOT re-emit 'armed_long'."""
        state = SymbolState("DOGE/USDT:USDT")
        _set_rsi_values(state, {'5m': 15.0, '15m': 15.0, '1h': 15.0, '4h': 15.0})
        
        # First call: should arm
        signals1, _, _ = state.update_logic()
        assert signals1 is not None and 'armed_long' in signals1
        
        # Second call: avg RSI still ≤ 20, but already armed
        signals2, _, _ = state.update_logic()
        # Should NOT contain 'armed_long' again
        if signals2 is not None:
            assert 'armed_long' not in signals2, \
                "Already armed - should not fire armed_long again"

    def test_opposite_signal_resets_armed_state(self):
        """Arming LONG should reset ready_for_short, and vice versa."""
        state = SymbolState("XRP/USDT:USDT")
        
        # First arm SHORT
        _set_rsi_values(state, {'5m': 85.0, '15m': 85.0, '1h': 85.0, '4h': 85.0})
        state.update_logic()
        assert state.ready_for_short is True
        assert state.ready_for_long is False
        
        # Now arm LONG (should reset SHORT)
        _set_rsi_values(state, {'5m': 18.0, '15m': 18.0, '1h': 18.0, '4h': 18.0})
        state.update_logic()
        assert state.ready_for_long is True
        assert state.ready_for_short is False, "Arming LONG should reset ready_for_short"


class TestTriggerLogic:
    """Tests for trigger_long / trigger_short signals."""

    def test_trigger_long_fires_when_armed_and_all_rsi_above_oversold(self):
        """Armed LONG + all TF RSI ≥ trigger_oversold (25) → trigger_long."""
        state = SymbolState("ADA/USDT:USDT")
        _set_rsi_values(state, {'5m': 15.0, '15m': 15.0, '1h': 15.0, '4h': 15.0})
        state.update_logic()
        assert state.ready_for_long is True
        
        # Now trigger (all TFs ≥ 25)
        _set_rsi_values(state, {'5m': 32.0, '15m': 35.0, '1h': 31.0, '4h': 26.0})
        signals, _, _ = state.update_logic()
        
        assert 'trigger_long' in signals, f"Expected trigger_long, got {signals}"
        assert state.ready_for_long is False, "Trigger should consume armed state"

    def test_trigger_short_fires_when_armed_and_all_rsi_below_overbought(self):
        """Armed SHORT + all TF RSI ≤ trigger_overbought (75) → trigger_short."""
        state = SymbolState("LINK/USDT:USDT")
        _set_rsi_values(state, {'5m': 85.0, '15m': 85.0, '1h': 85.0, '4h': 85.0})
        state.update_logic()
        
        _set_rsi_values(state, {'5m': 65.0, '15m': 68.0, '1h': 69.0, '4h': 74.0})
        signals, _, _ = state.update_logic()
        
        assert 'trigger_short' in signals, f"Expected trigger_short, got {signals}"
        assert state.ready_for_short is False

    def test_no_trigger_when_not_armed(self):
        """Without prior arming, trigger conditions should do nothing."""
        state = SymbolState("DOT/USDT:USDT")
        _set_rsi_values(state, {'5m': 40.0, '15m': 40.0, '1h': 40.0, '4h': 40.0})
        
        result = state.update_logic()
        # Performance Fix 2: update_logic returns (None, avg_rsi, rsi_values) if no signals
        assert result[0] is None, "Should not trigger when not armed"

    def test_same_bar_arm_and_trigger_is_impossible_with_default_thresholds(self):
        """With defaults (arm ≤20, trigger ≥25), same-bar arm+trigger is impossible.
        Because if avg ≤ 20, at least one TF is < 25, so trigger cannot fire."""
        state = SymbolState("AVAX/USDT:USDT")
        _set_rsi_values(state, {'5m': 32.0, '15m': 16.0, '1h': 16.0, '4h': 16.0})
        signals, _, _ = state.update_logic()
        
        assert 'armed_long' in signals, "Should arm long"
        assert 'trigger_long' not in signals, "Cannot trigger on same bar with defaults"

    def test_uninitialized_timeframe_returns_none(self):
        """If any TF RSI is None, update_logic should return None tuple."""
        state = SymbolState("MATIC/USDT:USDT")
        # Leave 4h uninitialized
        _set_rsi_values(state, {'5m': 18.0, '15m': 18.0, '1h': 18.0})
        result = state.update_logic()
        assert result[0] is None, "Should return None for signals when any TF is uninitialized"


class TestGetRsiState:
    """Tests for get_rsi_state() which matches Pine Script's get_rsi_state()."""

    def test_oversold_state(self):
        state = SymbolState("LTC/USDT:USDT")
        _set_rsi_values(state, {'5m': 15.0, '15m': 15.0, '1h': 15.0, '4h': 15.0})
        # get_rsi_state expects a specific TF
        sig, _ = state.get_rsi_state('5m')
        # 15 < oversold(30), prev_rsi is 15 (no cross), so state = 1 (oversold)
        assert sig == 1

    def test_cross_up_into_oversold(self):
        state = SymbolState("BCH/USDT:USDT")
        _set_rsi_values(state, {'5m': 25.0, '15m': 25.0, '1h': 25.0, '4h': 25.0})
        # Set prev_rsi to something above oversold to trigger cross_up
        for tf in TIMEFRAMES:
            state.rsi[tf].prev_rsi = 35.0
        sig, _ = state.get_rsi_state('5m')
        assert sig == 2  # Cross UP into oversold

    def test_overbought_state(self):
        state = SymbolState("UNI/USDT:USDT")
        _set_rsi_values(state, {'5m': 85.0, '15m': 85.0, '1h': 85.0, '4h': 85.0})
        sig, _ = state.get_rsi_state('5m')
        assert sig == -1  # Overbought

    def test_cross_down_into_overbought(self):
        state = SymbolState("ATOM/USDT:USDT")
        _set_rsi_values(state, {'5m': 75.0, '15m': 75.0, '1h': 75.0, '4h': 75.0})
        # Set prev_rsi to something below overbought to trigger cross_down
        for tf in TIMEFRAMES:
            state.rsi[tf].prev_rsi = 65.0
        sig, _ = state.get_rsi_state('5m')
        assert sig == -2  # Cross DOWN into overbought

    def test_neutral_state(self):
        state = SymbolState("FIL/USDT:USDT")
        _set_rsi_values(state, {'5m': 50.0, '15m': 50.0, '1h': 50.0, '4h': 50.0})
        sig, _ = state.get_rsi_state('5m')
        assert sig == 0  # Neutral
