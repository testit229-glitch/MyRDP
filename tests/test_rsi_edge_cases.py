"""
Diamond-level edge case tests for IncrementalRSI.
Covers: boundary values, monotonicity, Wilder smoothing integrity,
state corruption detection, and extreme market scenarios.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import IncrementalRSI, RSI_CONFIG


class TestRSIBoundaryValues:
    """RSI should be bounded [0, 100] under all inputs."""

    def test_all_gains_rsi_near_100(self):
        """Pure uptrend: RSI should approach but never exceed 100."""
        closes = [100 + i for i in range(50)]
        rsi = IncrementalRSI(RSI_CONFIG['period'])
        result = rsi.initialize_from_candles(closes)
        assert result is not None
        # In a pure uptrend, avg_loss is 0 → RSI = 100
        assert 95 <= result <= 100, f"Pure uptrend RSI should be near 100, got {result}"

    def test_all_losses_rsi_near_0(self):
        """Pure downtrend: RSI should approach but never drop below 0."""
        closes = [100 - i for i in range(50)]
        rsi = IncrementalRSI(RSI_CONFIG['period'])
        result = rsi.initialize_from_candles(closes)
        assert result is not None
        assert 0 <= result <= 5, f"Pure downtrend RSI should be near 0, got {result}"

    def test_rsi_never_exceeds_bounds_on_extreme_jumps(self):
        """A massive price jump should not push RSI above 100 or below 0."""
        closes = [100.0] * 20
        rsi = IncrementalRSI(RSI_CONFIG['period'])
        rsi.initialize_from_candles(closes)
        # Flat market → None (no movement). Use slight movement.
        closes2 = [100.0 + (i % 3) * 0.01 for i in range(20)]
        rsi2 = IncrementalRSI(RSI_CONFIG['period'])
        rsi2.initialize_from_candles(closes2)
        # Now inject extreme jumps
        for extreme in [1e9, 1e-9, 0.0, 1e18]:
            val = rsi2.update(extreme)
            if val is not None:
                assert 0 <= val <= 100, f"RSI {val} out of bounds for extreme price {extreme}"

    def test_zero_price_handled(self):
        """Price of 0 should not crash (degenerate but possible)."""
        closes = [100.0, 99.0, 98.0, 101.0, 100.0, 97.0, 96.0, 95.0,
                  94.0, 93.0, 92.0, 91.0, 90.0, 89.0, 88.0]
        rsi = IncrementalRSI(RSI_CONFIG['period'])
        rsi.initialize_from_candles(closes)
        val = rsi.update(0.0)
        # Should not crash; value may be degenerate but bounded
        if val is not None:
            assert 0 <= val <= 100


class TestRSIMonotonicity:
    """RSI updates should be smooth, no wild oscillations on stable trends."""

    def test_stable_uptrend_rsi_increasing(self):
        """On a steady uptrend, RSI should generally increase."""
        closes = [100 + i * 0.5 for i in range(30)]
        rsi = IncrementalRSI(RSI_CONFIG['period'])
        rsi.initialize_from_candles(closes)
        values = []
        for i in range(31, 50):
            v = rsi.update(100 + i * 0.5)
            if v is not None:
                values.append(v)
        # RSI should be in upper range and generally stable/increasing
        assert all(v > 50 for v in values), "Steady uptrend should keep RSI > 50"

    def test_stable_downtrend_rsi_decreasing(self):
        """On a steady downtrend, RSI should generally decrease."""
        closes = [100 - i * 0.5 for i in range(30)]
        rsi = IncrementalRSI(RSI_CONFIG['period'])
        rsi.initialize_from_candles(closes)
        values = []
        for i in range(31, 50):
            v = rsi.update(100 - i * 0.5)
            if v is not None:
                values.append(v)
        assert all(v < 50 for v in values), "Steady downtrend should keep RSI < 50"


class TestRSIStateIntegrity:
    """get_state/load_state roundtrip must be lossless."""

    def test_state_roundtrip_preserves_values(self):
        closes = [100 + i * 0.1 * (-1 if i % 2 else 1) for i in range(50)]
        rsi = IncrementalRSI(RSI_CONFIG['period'])
        rsi.initialize_from_candles(closes)
        rsi.update(105.0)
        original = rsi.get_rsi()

        state = rsi.get_state()
        rsi2 = IncrementalRSI(RSI_CONFIG['period'])
        rsi2.load_state(state)
        assert rsi2.get_rsi() == original, "State roundtrip must preserve RSI value"

    def test_state_roundtrip_preserves_count(self):
        closes = [100 + i for i in range(30)]
        rsi = IncrementalRSI(RSI_CONFIG['period'])
        rsi.initialize_from_candles(closes)
        state = rsi.get_state()
        rsi2 = IncrementalRSI(RSI_CONFIG['period'])
        rsi2.load_state(state)
        assert rsi2.count == rsi.count, "Count must match after roundtrip"

    def test_loaded_state_accepts_updates(self):
        """A loaded state must accept new updates correctly."""
        closes = [100 + i * 0.5 for i in range(30)]
        rsi = IncrementalRSI(RSI_CONFIG['period'])
        rsi.initialize_from_candles(closes)
        state = rsi.get_state()
        rsi2 = IncrementalRSI(RSI_CONFIG['period'])
        rsi2.load_state(state)
        # Next update should produce a valid RSI
        val = rsi2.update(120.0)
        assert val is not None and 0 <= val <= 100

    def test_load_empty_state_does_not_crash(self):
        """Loading an empty/minimal state should not crash."""
        rsi = IncrementalRSI(RSI_CONFIG['period'])
        rsi.load_state({'avg_gain': None, 'avg_loss': None, 'prev_close': None, 'count': 0, 'prev_rsi': None})
        assert rsi.get_rsi() is None


class TestRSIPrevRsiTracking:
    """prev_rsi is used for cross-detection — must be correct."""

    def test_prev_rsi_is_previous_update_value(self):
        closes = [100 + i * 0.1 for i in range(30)]
        rsi = IncrementalRSI(RSI_CONFIG['period'])
        rsi.initialize_from_candles(closes)
        v1 = rsi.get_rsi()
        rsi.update(110.0)
        assert rsi.prev_rsi == v1, "prev_rsi must be the value before the last update"

    def test_prev_rsi_none_with_exactly_period_plus_1_candles(self):
        """BUG-11: with exactly period+1 closes, prev_rsi was None.
        Fixed directly in main.py (initialize_from_candles seeds prev_rsi)."""
        closes = [100 + i for i in range(RSI_CONFIG['period'] + 1)]
        rsi = IncrementalRSI(RSI_CONFIG['period'])
        rsi.initialize_from_candles(closes)
        # After BUG-11 fix, prev_rsi should be seeded
        assert rsi.prev_rsi is not None, "prev_rsi must be seeded with period+1 closes"
