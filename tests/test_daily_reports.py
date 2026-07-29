"""
Tests for tg_report.py — Daily/Weekly/Monthly report calculations.

Covers:
  1. _get_exit_pnl (None handling, breakeven 0.0)
  2. _calc_streaks (win/loss streak from recent trades)
  3. _calc_directional_stats (Long vs Short split)
  4. _format_trade_result (win rate, PnL, R:R, equity simulation)
  5. Edge cases (empty trades, all wins, all losses, mixed)
"""
import sys
import os
import asyncio
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))



def _make_trade(result='win', direction='trigger_long', exit_pnl_pct=None,
                peak_profit_pct=0.0, start_time=None, close_time=None):
    """Build a trade dict matching the trade_results DB schema."""
    return {
        'symbol': 'BTC/USDT:USDT',
        'direction': direction,
        'result': result,
        'exit_pnl_pct': exit_pnl_pct,
        'peak_profit_pct': peak_profit_pct,
        'start_time': start_time or '2024-01-01T10:00:00+00:00',
        'close_time': close_time or '2024-01-01T11:00:00+00:00',
    }


def _make_reporter():
    """Minimal ReportGenerator stub (no DB needed for static methods)."""
    from tg_report import ReportGenerator
    return ReportGenerator.__new__(ReportGenerator)


class TestTradeCloseReportSerialization:
    @pytest.mark.asyncio
    async def test_concurrent_closes_run_one_report_pipeline_at_a_time(self):
        """Independent close callbacks must not overlap final-report generation."""
        from tg_report import ReportGenerator

        reporter = ReportGenerator.__new__(ReportGenerator)
        reporter._close_report_lock = asyncio.Lock()
        reporter._pending_signal_dates = set()
        reporter._pending_months = set()
        active = 0
        maximum_active = 0
        calls = []

        def _register(start_time):
            calls.append(('register', start_time))

        async def _check_dates():
            nonlocal active, maximum_active
            active += 1
            maximum_active = max(maximum_active, active)
            await asyncio.sleep(0.01)
            active -= 1
            return []

        async def _check_months():
            return []

        reporter.register_trade_close = _register
        reporter.check_signal_day_complete = _check_dates
        reporter.check_month_batch_complete = _check_months
        reporter.generate_signal_day_report = lambda date: None
        reporter.generate_month_batch_report = lambda month: None

        await asyncio.gather(
            reporter.process_trade_close('2024-01-01T00:00:00+00:00'),
            reporter.process_trade_close('2024-01-01T00:01:00+00:00'),
        )

        assert maximum_active == 1
        assert len(calls) == 2

    @pytest.mark.asyncio
    async def test_periodic_retry_reuses_serialized_batch_pipeline(self):
        """A failed final report can be retried without another trade close."""
        from tg_report import ReportGenerator

        reporter = ReportGenerator.__new__(ReportGenerator)
        reporter._close_report_lock = asyncio.Lock()
        calls = []

        async def _process():
            calls.append('processed')

        reporter._process_pending_batch_reports = _process
        await reporter.retry_pending_batch_reports()

        assert calls == ['processed']


class TestGetExitPnl:
    """_get_exit_pnl — exit P&L extraction with None/0 handling."""

    def test_valid_positive_pnl(self):
        from tg_report import ReportGenerator
        trade = {'exit_pnl_pct': 2.5}
        assert ReportGenerator._get_exit_pnl(trade) == 2.5

    def test_valid_negative_pnl(self):
        from tg_report import ReportGenerator
        trade = {'exit_pnl_pct': -3.0}
        assert ReportGenerator._get_exit_pnl(trade) == -3.0

    def test_breakeven_zero(self):
        """0.0 is a valid P&L (breakeven), must NOT be treated as missing."""
        from tg_report import ReportGenerator
        trade = {'exit_pnl_pct': 0.0}
        assert ReportGenerator._get_exit_pnl(trade) == 0.0

    def test_none_returns_zero(self):
        """If exit_pnl_pct is None, default to 0.0 (not crash)."""
        from tg_report import ReportGenerator
        trade = {'exit_pnl_pct': None}
        assert ReportGenerator._get_exit_pnl(trade) == 0.0

    def test_missing_key_returns_zero(self):
        """If key doesn't exist, default to 0.0."""
        from tg_report import ReportGenerator
        trade = {}
        assert ReportGenerator._get_exit_pnl(trade) == 0.0


class TestCalcStreaks:
    """_calc_streaks — current win/loss streak."""

    def test_empty_trades(self):
        from tg_report import ReportGenerator
        assert ReportGenerator._calc_streaks([]) == (0, None)

    def test_all_wins(self):
        from tg_report import ReportGenerator
        trades = [_make_trade(result='win') for _ in range(3)]
        count, stype = ReportGenerator._calc_streaks(trades)
        assert count == 3
        assert stype == 'win'

    def test_all_losses(self):
        from tg_report import ReportGenerator
        trades = [_make_trade(result='loss') for _ in range(4)]
        count, stype = ReportGenerator._calc_streaks(trades)
        assert count == 4
        assert stype == 'loss'

    def test_mixed_streak(self):
        """Only consecutive matching from the start count."""
        from tg_report import ReportGenerator
        trades = [
            _make_trade(result='win'),
            _make_trade(result='win'),
            _make_trade(result='loss'),  # streak breaks here
            _make_trade(result='win'),
        ]
        count, stype = ReportGenerator._calc_streaks(trades)
        assert count == 2
        assert stype == 'win'


class TestCalcDirectionalStats:
    """_calc_directional_stats — Long vs Short breakdown."""

    def test_all_longs(self):
        from tg_report import ReportGenerator
        trades = [
            _make_trade(direction='trigger_long', result='win', exit_pnl_pct=2.0),
            _make_trade(direction='trigger_long', result='loss', exit_pnl_pct=-1.0),
        ]
        stats = ReportGenerator._calc_directional_stats(trades)
        assert stats['long']['trades'] == 2
        assert stats['long']['wins'] == 1
        assert stats['short']['trades'] == 0

    def test_all_shorts(self):
        from tg_report import ReportGenerator
        trades = [
            _make_trade(direction='trigger_short', result='win', exit_pnl_pct=1.5),
        ]
        stats = ReportGenerator._calc_directional_stats(trades)
        assert stats['short']['trades'] == 1
        assert stats['short']['win_rate'] == 100.0
        assert stats['long']['trades'] == 0

    def test_mixed_directions(self):
        from tg_report import ReportGenerator
        trades = [
            _make_trade(direction='trigger_long', result='win', exit_pnl_pct=2.0),
            _make_trade(direction='trigger_short', result='loss', exit_pnl_pct=-1.5),
            _make_trade(direction='trigger_short', result='win', exit_pnl_pct=3.0),
        ]
        stats = ReportGenerator._calc_directional_stats(trades)
        assert stats['long']['trades'] == 1
        assert stats['long']['pnl'] == 2.0
        assert stats['short']['trades'] == 2
        assert stats['short']['wins'] == 1
        assert stats['short']['losses'] == 1

    def test_empty_trades(self):
        from tg_report import ReportGenerator
        stats = ReportGenerator._calc_directional_stats([])
        assert stats['long']['trades'] == 0
        assert stats['short']['trades'] == 0


class TestFormatTradeResult:
    """_format_trade_result — full stats computation."""

    def test_empty_trades(self):
        reporter = _make_reporter()
        stats = reporter._format_trade_result([])
        assert stats['total'] == 0
        assert stats['win_rate'] == 0
        assert stats['net_pnl'] == 0
        assert stats['equity'] == 1000.0  # no change

    def test_all_wins(self):
        reporter = _make_reporter()
        trades = [
            _make_trade(result='win', exit_pnl_pct=2.0),
            _make_trade(result='win', exit_pnl_pct=3.0),
        ]
        stats = reporter._format_trade_result(trades)
        assert stats['total'] == 2
        assert stats['wins'] == 2
        assert stats['losses'] == 0
        assert stats['win_rate'] == 100.0
        assert stats['net_pnl'] == 5.0
        assert stats['avg_win'] == 2.5

    def test_all_losses(self):
        reporter = _make_reporter()
        trades = [
            _make_trade(result='loss', exit_pnl_pct=-2.0),
            _make_trade(result='loss', exit_pnl_pct=-3.0),
        ]
        stats = reporter._format_trade_result(trades)
        assert stats['total'] == 2
        assert stats['wins'] == 0
        assert stats['losses'] == 2
        assert stats['win_rate'] == 0.0
        assert stats['net_pnl'] == -5.0
        assert stats['avg_loss'] == -2.5

    def test_mixed_win_loss(self):
        reporter = _make_reporter()
        trades = [
            _make_trade(result='win', exit_pnl_pct=4.0),
            _make_trade(result='loss', exit_pnl_pct=-2.0),
        ]
        stats = reporter._format_trade_result(trades)
        assert stats['total'] == 2
        assert stats['win_rate'] == 50.0
        assert stats['net_pnl'] == 2.0
        assert stats['rr_ratio'] == 2.0  # 4.0 / 2.0

    def test_equity_simulation(self):
        """Equity starts at $1000 and compounds per-trade."""
        reporter = _make_reporter()
        trades = [
            _make_trade(result='win', exit_pnl_pct=10.0),   # 1000 → 1100
            _make_trade(result='loss', exit_pnl_pct=-5.0),  # 1100 → 1045
        ]
        stats = reporter._format_trade_result(trades)
        assert abs(stats['equity'] - 1045.0) < 0.01

    def test_best_worst_trade_selection(self):
        """BUG-14: worst trade must be by exit_pnl, not peak_profit."""
        reporter = _make_reporter()
        trades = [
            _make_trade(result='win', exit_pnl_pct=1.0, peak_profit_pct=5.0),
            _make_trade(result='loss', exit_pnl_pct=-4.0, peak_profit_pct=2.0),
            _make_trade(result='loss', exit_pnl_pct=-2.0, peak_profit_pct=1.0),
        ]
        stats = reporter._format_trade_result(trades)
        # Worst by exit_pnl: -4.0 (2nd trade)
        assert stats['worst']['exit_pnl_pct'] == -4.0
