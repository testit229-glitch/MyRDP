"""
Tests for _replay_armed_state — chronological bar-by-bar history replay.

This is the MOST complex logic in the bot. It reconstructs the exact armed
state from historical candles so coins that armed mid-history but never
triggered are NOT missed (Pine Script parity).

Covers:
  1. Pure downtrend → armed_long
  2. Pure uptrend → armed_short
  3. Arm-but-never-trigger → armed state persists
  4. Insufficient history → returns (False, False)
  5. Flat market → no arming
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import RSITrackerBot
from config import RSI_CONFIG


def _make_bot():
    """Minimal RSITrackerBot stub — _replay_armed_state needs no self state."""
    return RSITrackerBot.__new__(RSITrackerBot)


def _gen_closes(base=100.0, n=30, drift=0.0, volatility=0.5, seed=42):
    """Generate deterministic OHLCV closes."""
    import random
    rng = random.Random(seed)
    closes = [base]
    for _ in range(n - 1):
        change = drift + rng.gauss(0, volatility)
        closes.append(max(0.01, closes[-1] + change))
    return closes


def _build_candle_data(closes_5m, interval_5m=300000):
    """Build candle_data dict where ALL TFs are properly aligned and have
    enough candles (period+1) for Wilder's bootstrap.

    Slower TFs sample every Nth 5m close, so they share the SAME trend.
    Open-times are aligned to the 5m grid so the replay advances them correctly.
    """
    start_ms = 1700000000000
    ot_5m = [start_ms + i * interval_5m for i in range(len(closes_5m))]
    data = {'5m': {'closes': closes_5m, 'open_times': ot_5m}}

    tf_map = [('15m', 3), ('1h', 12), ('4h', 48)]
    for tf, mult in tf_map:
        # Sample every mult-th 5m close
        closes = closes_5m[::mult]
        ot = ot_5m[::mult][:len(closes)]
        # Pad if fewer than period+1 (so RSI can bootstrap)
        needed = RSI_CONFIG['period'] + 1
        if len(closes) < needed:
            pad = [closes[-1]] * (needed - len(closes))
            closes = list(closes) + pad
            last_ot = ot[-1] if ot else start_ms
            ot = list(ot) + [last_ot + interval_5m * mult * (i + 1) for i in range(len(pad))]
        data[tf] = {'closes': closes, 'open_times': ot}
    return data


class TestReplayArmedState:
    """_replay_armed_state — Pine Script chronological parity."""

    def test_insufficient_history_returns_false(self):
        """Fewer than period+1 candles → returns (False, False)."""
        bot = _make_bot()
        closes = _gen_closes(n=5)  # only 5, need 15
        data = _build_candle_data(closes)
        armed_long, armed_short = bot._replay_armed_state('TEST', data)
        assert armed_long is False
        assert armed_short is False

    def test_flat_market_no_arming(self):
        """No trend → RSI ~50 → no arming."""
        bot = _make_bot()
        closes = _gen_closes(base=100.0, n=120, drift=0.0, volatility=0.01, seed=99)
        data = _build_candle_data(closes)
        armed_long, armed_short = bot._replay_armed_state('TEST', data)
        assert armed_long is False
        assert armed_short is False

    def test_strong_downtrend_arms_long(self):
        """Strong downtrend → avg RSI ≤ 20 → armed_long=True."""
        bot = _make_bot()
        closes = _gen_closes(base=100.0, n=120, drift=-1.0, volatility=0.2, seed=11)
        data = _build_candle_data(closes)
        armed_long, armed_short = bot._replay_armed_state('TEST', data)
        assert armed_long is True, "Strong downtrend should arm long"
        assert armed_short is False

    def test_strong_uptrend_arms_short(self):
        """Strong uptrend → avg RSI ≥ 80 → armed_short=True."""
        bot = _make_bot()
        closes = _gen_closes(base=100.0, n=120, drift=1.0, volatility=0.2, seed=88)
        data = _build_candle_data(closes)
        armed_long, armed_short = bot._replay_armed_state('TEST', data)
        assert armed_short is True, "Strong uptrend should arm short"
        assert armed_long is False

    def test_arm_persists_if_never_triggered(self):
        """If RSI dips into armed territory and NEVER recovers above oversold,
        the armed flag persists to the end (no trigger to consume it)."""
        bot = _make_bot()
        # Downtrend then flat low — RSI stays low, never crosses 30
        down = _gen_closes(base=100.0, n=80, drift=-0.8, volatility=0.2, seed=10)
        flat = [down[-1]] * 40  # flat at the bottom
        closes = down + flat
        data = _build_candle_data(closes)
        armed_long, armed_short = bot._replay_armed_state('TEST', data)
        assert armed_long is True, "Armed long should persist if never triggered"
        assert armed_short is False
