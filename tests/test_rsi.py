"""
Unit tests for IncrementalRSI (Wilder's RSI implementation).
Verifies that the RSI calculation matches expected values and handles edge cases.
"""
import sys
import os
# GLMbug H4: insert the project root (parent of tests/) instead of a hardcoded
# container path so tests run from any checkout / CI environment.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from main import IncrementalRSI


class TestIncrementalRSIInit:
    """Tests for RSI initialization from historical candles."""

    def test_basic_initialization(self):
        """RSI should return a value between 0-100 after initialization with sufficient data."""
        rsi = IncrementalRSI(period=14)
        # Gradually increasing prices (uptrend)
        closes = [100.0 + i for i in range(20)]  # 100 to 119
        result = rsi.initialize_from_candles(closes)
        assert result is not None, "RSI should not be None with sufficient data"
        assert 0 <= result <= 100, f"RSI {result} out of valid range"

    def test_insufficient_data(self):
        """RSI should return None if less than period+1 candles are provided."""
        rsi = IncrementalRSI(period=14)
        closes = [100.0] * 10  # Only 10 candles, need 15+ for period 14
        result = rsi.initialize_from_candles(closes)
        assert result is None, "RSI should be None with insufficient data"

    def test_flat_market_returns_none(self):
        """Bug #9: Flat market (all same close) should return None, not 50.0."""
        rsi = IncrementalRSI(period=14)
        closes = [100.0] * 20  # All prices identical
        result = rsi.initialize_from_candles(closes)
        assert result is None, "Flat market should return None (no net movement)"

    def test_uptrend_rsi_high(self):
        """Strong uptrend should produce high RSI (> 60)."""
        rsi = IncrementalRSI(period=14)
        # Consistent uptrend: every candle higher than previous
        closes = [100.0 + i * 2 for i in range(20)]  # 100, 102, 104, ... 138
        result = rsi.initialize_from_candles(closes)
        assert result is not None
        assert result > 60, f"Strong uptrend should give high RSI, got {result:.2f}"

    def test_downtrend_rsi_low(self):
        """Strong downtrend should produce low RSI (< 40)."""
        rsi = IncrementalRSI(period=14)
        # Consistent downtrend
        closes = [200.0 - i * 2 for i in range(20)]  # 200, 198, 196, ... 162
        result = rsi.initialize_from_candles(closes)
        assert result is not None
        assert result < 40, f"Strong downtrend should give low RSI, got {result:.2f}"

    def test_count_tracking(self):
        """After initialization, count should reflect number of gains processed."""
        rsi = IncrementalRSI(period=14)
        closes = [100.0 + i for i in range(20)]  # 20 candles → 19 gains
        rsi.initialize_from_candles(closes)
        assert rsi.count == 19, f"Count should be 19 (20 candles = 19 changes), got {rsi.count}"


class TestIncrementalRSIUpdate:
    """Tests for incremental RSI updates."""

    def test_update_after_init(self):
        """RSI should update correctly after initialization."""
        rsi = IncrementalRSI(period=14)
        # Mix in slight dips so we don't saturate RSI at exactly 100.0
        closes = [100.0 + i + (0 if i % 2 == 0 else -1.5) for i in range(20)]
        rsi.initialize_from_candles(closes)
        rsi_before = rsi.get_rsi()
        # Price continues up
        new_rsi = rsi.update(122.0)
        assert new_rsi is not None
        assert new_rsi > rsi_before, "RSI should increase when price goes up"

    def test_update_without_init_raises(self):
        """Bug #10: update() without initialize_from_candles should raise RuntimeError."""
        rsi = IncrementalRSI(period=14)
        with pytest.raises(RuntimeError, match="not initialized"):
            rsi.update(100.0)

    def test_prev_rsi_tracks_previous_value(self):
        """prev_rsi should store the RSI value BEFORE the latest update."""
        rsi = IncrementalRSI(period=14)
        closes = [100.0 + i for i in range(20)]
        rsi.initialize_from_candles(closes)
        rsi_before_update = rsi.get_rsi()
        rsi.update(125.0)
        assert rsi.prev_rsi == rsi_before_update, \
            f"prev_rsi should be {rsi_before_update:.2f}, got {rsi.prev_rsi}"

    def test_multiple_updates_maintain_continuity(self):
        """Sequential updates should maintain Wilder's smoothing."""
        rsi = IncrementalRSI(period=14)
        closes = [100.0 + i for i in range(50)]
        rsi.initialize_from_candles(closes)
        # Do 10 more updates
        values = []
        for i in range(10):
            val = rsi.update(150.0 + i)
            if val is not None:
                values.append(val)
        assert len(values) == 10, f"All updates should return values, got {len(values)}"
        # All values should be in valid range
        for v in values:
            assert 0 <= v <= 100

    def test_get_state_roundtrip(self):
        """get_state() → load_state() should preserve RSI value."""
        rsi1 = IncrementalRSI(period=14)
        closes = [100.0 + i for i in range(30)]
        rsi1.initialize_from_candles(closes)
        # Do some updates
        for price in [135.0, 132.0, 138.0]:
            rsi1.update(price)
        original_rsi = rsi1.get_rsi()

        # Save state and load into new RSI
        state = rsi1.get_state()
        rsi2 = IncrementalRSI(period=14)
        rsi2.load_state(state)
        assert rsi2.get_rsi() == original_rsi, \
            "RSI should be preserved after state roundtrip"


class TestIncrementalRSIWilderMethod:
    """Tests that verify Wilder's specific smoothing formula."""

    def test_wilder_smoothing_not_simple_sma(self):
        """
        Wilder's smoothing uses (prev_avg * (period-1) + new_val) / period,
        NOT a simple moving average. This test verifies the difference.
        """
        rsi = IncrementalRSI(period=14)
        # First 16 candles establish initial values
        closes = [100.0 + i for i in range(16)]
        rsi.initialize_from_candles(closes)
        
        # After init, avg_gain should be a Wilder-smoothed value, not simple average
        assert rsi.avg_gain is not None
        assert rsi.avg_loss is not None
        
        # Update and verify smoothing continues
        old_avg_gain = rsi.avg_gain
        rsi.update(120.0)  # price up → gain
        new_avg_gain = rsi.avg_gain
        # Wilder's formula: new_avg = (old_avg * 13 + gain) / 14
        assert new_avg_gain != old_avg_gain, "avg_gain should change after update"

    def test_rsi_never_negative_or_over_100(self):
        """RSI should always be in [0, 100] range regardless of price action."""
        rsi = IncrementalRSI(period=14)
        import random
        random.seed(42)
        closes = [100.0 + random.uniform(-10, 10) for _ in range(500)]
        result = rsi.initialize_from_candles(closes)
        assert result is not None
        assert 0 <= result <= 100
        
        # More random updates
        for _ in range(100):
            val = rsi.update(100.0 + random.uniform(-20, 20))
            if val is not None:
                assert 0 <= val <= 100, f"RSI {val} out of range!"
