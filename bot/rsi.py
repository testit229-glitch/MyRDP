# ============================================
# INCREMENTAL RSI + SYMBOL STATE (Pure Python)
# ============================================
# Extracted from main.py as part of pragmatic split (tips.md 5.1).
# No behavioral changes — pure extraction for testability/reuse.
# ============================================

import logging

from config import TIMEFRAMES, RSI_CONFIG, LOGIC_CONFIG

logger = logging.getLogger(__name__)


# ==========================================
# INCREMENTAL RSI - Pure Python (No Pandas)
# ==========================================
class IncrementalRSI:
    """
    O(1) incremental Wilder's RSI using pure Python.
    __slots__ avoids the per-instance __dict__ overhead (~100 bytes/instance).
    """
    __slots__ = ['period', 'avg_gain', 'avg_loss', 'prev_close', 'count', 'prev_rsi']

    def __init__(self, period: int = 14) -> None:
        self.period = period
        self.avg_gain = None
        self.avg_loss = None
        self.prev_close = None
        self.count = 0
        self.prev_rsi = None  # Track previous bar RSI for cross detection (matches Pine Script rsiValPrev)

    def initialize_from_candles(self, closes: list[float]) -> float | None:
        """Initialize from historical data - Pure Python"""
        if len(closes) < self.period + 1:
            return None

        # Calculate gains/losses
        gains = []
        losses = []
        for i in range(1, len(closes)):
            change = closes[i] - closes[i-1]
            gains.append(change if change > 0 else 0)
            losses.append(-change if change < 0 else 0)

        # Wilder's RSI: First calculation uses simple average of first 'period' gains/losses
        self.avg_gain = sum(gains[:self.period]) / self.period
        self.avg_loss = sum(losses[:self.period]) / self.period

        # Then apply Wilder's smoothing for remaining candles.
        # Capture prev_rsi on last iteration (before applying last candle's contribution)
        # to avoid expensive inverse Wilder's approximation.
        for i in range(self.period, len(gains)):
            if i == len(gains) - 1:
                # Current state is RSI of second-to-last close — perfect prev_rsi
                self.prev_rsi = self.get_rsi()
            self.avg_gain = (self.avg_gain * (self.period - 1) + gains[i]) / self.period
            self.avg_loss = (self.avg_loss * (self.period - 1) + losses[i]) / self.period

        self.prev_close = closes[-1]
        self.count = len(gains)

        # BUG-11: if exactly period+1 closes, smoothing loop never runs
        # and prev_rsi stays None. Seed it for immediate cross-detection.
        if self.prev_rsi is None and self.avg_gain is not None:
            self.prev_rsi = self.get_rsi()

        return self.get_rsi()

    def update(self, new_close: float) -> float | None:
        """Incremental update - O(1) operation"""
        # Bug #10: fail loudly instead of silently bootstrapping from one price.
        if self.avg_gain is None or self.avg_loss is None:
            raise RuntimeError("IncrementalRSI not initialized — call initialize_from_candles first")

        prev_close_before = self.prev_close
        if prev_close_before is None:
            self.prev_close = new_close
            return None

        change = new_close - prev_close_before
        gain = change if change > 0 else 0
        loss = -change if change < 0 else 0

        # Save current RSI as prev_rsi BEFORE updating averages
        current_rsi = self.get_rsi()

        # Wilder's RSI smoothing (initialized state guaranteed above)
        self.avg_gain = (self.avg_gain * (self.period - 1) + gain) / self.period
        self.avg_loss = (self.avg_loss * (self.period - 1) + loss) / self.period

        self.prev_close = new_close
        self.prev_rsi = current_rsi
        self.count += 1

        rsi = self.get_rsi()
        if rsi is not None:
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"RSI Update: prev_close={prev_close_before}, new_close={new_close}, change={change:.4f}, gain={gain:.4f}, loss={loss:.4f}, RSI={rsi:.2f}")

        return rsi

    def get_rsi(self) -> float | None:
        """Current RSI value (Wilder's smoothed RSI)"""
        if self.avg_gain is None or self.avg_loss is None:
            return None
        total = self.avg_gain + self.avg_loss
        if total == 0:
            return None  # Bug #9: flat market — no net movement (was 50.0, biased averages)
        return 100.0 * self.avg_gain / total

    def get_state(self) -> dict:
        return {
            'avg_gain': self.avg_gain,
            'avg_loss': self.avg_loss,
            'prev_close': self.prev_close,
            'count': self.count,
            'prev_rsi': self.prev_rsi
        }

    def load_state(self, state: dict) -> None:
        self.avg_gain = state['avg_gain']
        self.avg_loss = state['avg_loss']
        self.prev_close = state['prev_close']
        self.count = state['count']
        self.prev_rsi = state.get('prev_rsi', None)


# ==========================================
# SYMBOL STATE - Pine Script Logic
# ==========================================
class SymbolState:
    """Tracks RSI and Armed/Trigger states for one symbol"""
    __slots__ = ['symbol', 'rsi', 'ready_for_long', 'ready_for_short']

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        self.rsi = {tf: IncrementalRSI(RSI_CONFIG['period']) for tf in TIMEFRAMES}
        self.ready_for_long = False
        self.ready_for_short = False

    def to_save_dict(self) -> dict:
        """
        Capture thread-safe snapshot for DB save outside symbol lock.
        Returns a dict instead of live reference to prevent race condition.
        """
        return {
            'symbol': self.symbol,
            'rsi_states': {tf: self.rsi[tf].get_state() for tf in TIMEFRAMES},
            'ready_for_long': self.ready_for_long,
            'ready_for_short': self.ready_for_short,
        }

    def get_avg_rsi(self) -> float | None:
        """Average RSI across all timeframes
        FIX: Returns None if ANY timeframe RSI is None (instead of averaging partial values).
        Prevents inaccurate averages when some timeframes aren't initialized yet.
        """
        values = []
        for tf in TIMEFRAMES:
            rsi = self.rsi[tf].get_rsi()
            if rsi is None:
                return None
            values.append(rsi)
        return sum(values) / len(values)

    def get_all_rsi(self) -> dict[str, float | None]:
        """All timeframe RSI values (None if not initialized)"""
        return {tf: self.rsi[tf].get_rsi() for tf in TIMEFRAMES}

    def get_rsi_state(self, tf: str) -> tuple[int, float | None]:
        """
        Exact replica of Pine Script get_rsi_state() function (TV lines 10-29).
        Returns (finalSignal, rsiVal) tuple.
        """
        rsi_obj = self.rsi[tf]
        rsi_val = rsi_obj.get_rsi()
        if rsi_val is None:
            return (0, None)

        if rsi_val < RSI_CONFIG['oversold']:
            current_state = 1   # Oversold
        elif rsi_val > RSI_CONFIG['overbought']:
            current_state = -1  # Overbought
        else:
            current_state = 0   # Neutral

        rsi_val_prev = rsi_obj.prev_rsi

        if current_state == 1:
            if rsi_val_prev is not None and rsi_val_prev >= RSI_CONFIG['oversold']:
                final_signal = 2  # Cross UP into oversold
            else:
                final_signal = 1  # Staying oversold
        elif current_state == -1:
            if rsi_val_prev is not None and rsi_val_prev <= RSI_CONFIG['overbought']:
                final_signal = -2  # Cross DOWN into overbought
            else:
                final_signal = -1  # Staying overbought
        else:
            final_signal = 0  # Neutral

        return (final_signal, rsi_val)

    def get_all_rsi_states(self):
        """Get RSI states for all timeframes (matches Pine Script lines 32-35)"""
        return {tf: self.get_rsi_state(tf) for tf in TIMEFRAMES}

    def update_logic(self):
        """
        PINE SCRIPT LOGIC - EXACT MATCH
        Execution order matches Pine Script exactly:
        1. ARM first
        2. TRIGGER second
        With the validated default thresholds (arm long ≤20 vs trigger long ≥25,
        arm short ≥80 vs trigger short ≤75), a same-candle arm+trigger is
        mathematically impossible even though trigger evaluation follows arming.
        No extra reset logic - armed state persists until trigger or opposite arming.

        Performance Fix 2 (Qwen): Inlined RSI calculations to avoid 3x iteration
        over the 4 timeframes per candle close. Returns:
          (signals, avg_rsi, rsi_values) or (None, None, None) if not initialized.
        """
        # 1. Calculate RSI for all TFs in a single pass
        rsi_values = {}
        total_rsi = 0.0
        for tf in TIMEFRAMES:
            rsi = self.rsi[tf].get_rsi()
            if rsi is None:
                return None, None, None  # Not fully initialized
            rsi_values[tf] = rsi
            total_rsi += rsi

        avg_rsi = total_rsi / len(TIMEFRAMES)
        signals = []

        # 2. ARMING Logic FIRST (matches Pine Script: lines 51-57)
        if avg_rsi <= LOGIC_CONFIG['armed_long_threshold']:
            if not self.ready_for_long:
                self.ready_for_long = True
                self.ready_for_short = False
                signals.append('armed_long')

        if avg_rsi >= LOGIC_CONFIG['armed_short_threshold']:
            if not self.ready_for_short:
                self.ready_for_short = True
                self.ready_for_long = False
                signals.append('armed_short')

        # 3. TRIGGER Logic SECOND (matches Pine Script: lines 67-74)
        if self.ready_for_long and all(rsi_values[tf] >= LOGIC_CONFIG['trigger_oversold'] for tf in TIMEFRAMES):
            self.ready_for_long = False
            signals.append('trigger_long')

        if self.ready_for_short and all(rsi_values[tf] <= LOGIC_CONFIG['trigger_overbought'] for tf in TIMEFRAMES):
            self.ready_for_short = False
            signals.append('trigger_short')

        return (signals if signals else None), avg_rsi, rsi_values
