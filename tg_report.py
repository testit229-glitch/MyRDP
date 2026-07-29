# ============================================
# RSI TRACKER BOT - DAILY/WEEKLY/MONTHLY REPORTS
# Separate module for clean architecture
# ============================================

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from collections import defaultdict

from bot.utils import format_duration

logger = logging.getLogger(__name__)


# ==========================================
# REPORT GENERATOR
# ==========================================
class ReportGenerator:
    """
    Generates Daily/Weekly/Monthly trade reports.
    Sends them to the trigger Telegram channel.
    """
    
    def __init__(self, db, tg_trigger):
        self.db = db
        self.tg = tg_trigger
        now = datetime.now(timezone.utc)
        self._last_daily_date = now.strftime('%Y-%m-%d')
        self._last_weekly_week = self._iso_year_week(now)
        self._last_monthly_month = now.strftime('%Y-%m')
        # Bug #6: in-memory candidate sets so check_signal_day_complete /
        # check_month_batch_complete don't re-scan all of trade_results on
        # every close. Populated once at load_metadata and updated on each close.
        self._pending_signal_dates = set()
        self._pending_months = set()
        # Trade closes arrive from independent candle callbacks. One lock keeps
        # completion checks and final-report sends from racing each other.
        self._close_report_lock = asyncio.Lock()

    @staticmethod
    def _iso_year_week(dt):
        iso = dt.isocalendar()
        return f'{iso[0]}-W{iso[1]:02d}'

    @staticmethod
    def _month_start(dt):
        return dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    
    async def load_metadata(self):
        """Load persisted report execution dates from DB"""
        try:
            cursor = await self.db.db.execute("SELECT key, value FROM report_metadata")
            rows = await cursor.fetchall()
            meta = {r['key']: r['value'] for r in rows}
            if 'last_daily_date' in meta:
                self._last_daily_date = meta['last_daily_date']
            if 'last_weekly_week' in meta:
                self._last_weekly_week = meta['last_weekly_week']
            if 'last_monthly_month' in meta:
                self._last_monthly_month = meta['last_monthly_month']
            logger.info(f"📊 Restored report metadata: Daily={self._last_daily_date}, Weekly={self._last_weekly_week}, Monthly={self._last_monthly_month}")
            # Bug #6: one-time startup population of the pending candidate sets
            # (replaces the per-close correlated full-table scan).
            cursor = await self.db.db.execute('''
                SELECT DISTINCT signal_date
                FROM trade_results
                WHERE signal_date IS NOT NULL
                  AND signal_date NOT IN (SELECT signal_date FROM signal_day_reports)
            ''')
            for row in await cursor.fetchall():
                if row[0]:
                    self._pending_signal_dates.add(row[0])
            cursor = await self.db.db.execute('''
                SELECT DISTINCT month_key
                FROM trade_results
                WHERE month_key IS NOT NULL
                  AND month_key NOT IN (SELECT month_key FROM month_batch_reports)
            ''')
            for row in await cursor.fetchall():
                if row[0]:
                    self._pending_months.add(row[0])
            # BUG_REPORT #15: also rebuild pending sets from OPEN active_trades,
            # not just closed trade_results. If the bot restarts after a trigger
            # but before the trade closes, the signal date/month would otherwise
            # be missing from the pending set and the batch report never fires.
            cursor = await self.db.db.execute(
                'SELECT DISTINCT start_time FROM active_trades'
            )
            for row in await cursor.fetchall():
                ts = row[0]
                if ts is None:
                    continue
                try:
                    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
                    self._pending_signal_dates.add(dt.strftime('%Y-%m-%d'))
                    self._pending_months.add(dt.strftime('%Y-%m'))
                except (ValueError, TypeError, OSError):
                    pass
        except Exception as e:
            logger.error(f"Error loading report metadata: {e}", exc_info=True)

    async def save_metadata(self, key, value):
        """Save report execution date to DB"""
        try:
            await self.db.db.execute("INSERT OR REPLACE INTO report_metadata VALUES (?, ?)", (key, str(value)))
            await self.db.db.commit()
        except Exception as e:
            # GLMbug M6: was DEBUG — if SQLite is read-only, the checkpoint
            # never persists and reports re-fire every cycle. Surface the error.
            logger.error(f"Error saving report metadata ({key}): {e}", exc_info=True)

    def register_trade_close(self, start_time_str):
        """Bug #6: register a closed trade's signal date/month with the in-memory
        candidate sets so check_signal_day/month_complete can query a small bounded
        set instead of re-scanning all of trade_results on every close.
        GLMbug H1: accepts both ISO string and float (Unix timestamp)."""
        if not start_time_str:
            return
        try:
            if isinstance(start_time_str, (int, float)):
                s = datetime.fromtimestamp(start_time_str, tz=timezone.utc).isoformat()
            else:
                s = str(start_time_str)
            self._pending_signal_dates.add(s[:10])
            self._pending_months.add(s[:7])
        except Exception:
            pass

    async def process_trade_close(self, start_time_str):
        """Serialize final signal-day/month report generation after a close."""
        async with self._close_report_lock:
            self.register_trade_close(start_time_str)
            await self._process_pending_batch_reports()

    async def retry_pending_batch_reports(self):
        """Retry final reports that previously failed to send."""
        async with self._close_report_lock:
            await self._process_pending_batch_reports()

    async def _process_pending_batch_reports(self):
        """Generate every currently-complete pending batch; caller holds lock."""
        completed_dates = await self.check_signal_day_complete()
        for signal_date in completed_dates:
            await self.generate_signal_day_report(signal_date)

        completed_months = await self.check_month_batch_complete()
        for month_key in completed_months:
            await self.generate_month_batch_report(month_key)
    
    
    async def get_trade_data(self, since_time=None, until_time=None):
        """Fetch trade results from DB for a given time range"""
        trades = []
        try:
            query = 'SELECT * FROM trade_results WHERE 1=1'
            params = []
            if since_time:
                query += ' AND close_time >= ?'
                params.append(since_time.isoformat() if hasattr(since_time, 'isoformat') else since_time)
            if until_time:
                query += ' AND close_time < ?'
                params.append(until_time.isoformat() if hasattr(until_time, 'isoformat') else until_time)
            query += ' ORDER BY close_time ASC'
            
            cursor = await self.db.db.execute(query, params)
            rows = await cursor.fetchall()
            for row in rows:
                trades.append(dict(row))
        except Exception as e:
            logger.error(f"Error fetching trade data: {e}", exc_info=True)
        return trades
    
    async def get_signal_counts(self, since_time, until_time=None):
        """Count signals in a time range"""
        counts = {'armed_long': 0, 'armed_short': 0, 'trigger_long': 0, 'trigger_short': 0}
        try:
            query = 'SELECT signal_type, COUNT(*) as cnt FROM signal_history WHERE timestamp >= ?'
            params = [since_time.isoformat() if hasattr(since_time, 'isoformat') else since_time]
            if until_time:
                query += ' AND timestamp < ?'
                params.append(until_time.isoformat() if hasattr(until_time, 'isoformat') else until_time)
            query += ' GROUP BY signal_type'
            
            cursor = await self.db.db.execute(query, params)
            rows = await cursor.fetchall()
            for row in rows:
                st = row['signal_type']
                if st in counts:
                    counts[st] = row['cnt']
        except Exception as e:
            logger.error(f"Error fetching signal counts: {e}", exc_info=True)
        return counts
    
    @staticmethod
    def _get_exit_pnl(trade):
        """Get exit P&L from trade dict. Only uses exit_pnl_pct (actual close result).
        Uses `is not None` to correctly handle 0.0 (breakeven) values."""
        v = trade.get('exit_pnl_pct')
        if v is not None:
            return v
        return 0.0

    async def get_active_trades_info(self):
        """Get active trades count and unrealized P&L from the active_trades table.

        BUG #14 FIX: docstring now matches reality — returns dict with keys
        'count', 'unrealized_pnl' (sum of % moves), 'in_profit', 'in_loss'.
        The old docstring claimed a 'trades' list that was never populated.
        """
        result = {'count': 0, 'unrealized_pnl': 0.0, 'in_profit': 0, 'in_loss': 0}
        try:
            cursor = await self.db.db.execute(
                'SELECT symbol, direction, entry_price, last_price FROM active_trades'
            )
            rows = await cursor.fetchall()
            total_pnl = 0.0
            in_profit = 0
            in_loss = 0
            valid_count = 0
            for row in rows:
                direction = row['direction']
                entry_price = row['entry_price']
                last_price = row['last_price']
                # GLMbug M5: skip corrupt rows (entry_price==0) BEFORE counting.
                if not entry_price or entry_price == 0:
                    continue
                valid_count += 1
                last = last_price if last_price and last_price > 0 else entry_price
                if direction == 'trigger_long':
                    pnl = ((last - entry_price) / entry_price) * 100
                else:  # trigger_short
                    pnl = ((entry_price - last) / entry_price) * 100
                total_pnl += pnl
                if pnl >= 0:
                    in_profit += 1
                else:
                    in_loss += 1
            result['count'] = valid_count
            result['unrealized_pnl'] = total_pnl
            result['in_profit'] = in_profit
            result['in_loss'] = in_loss
        except Exception as e:
            logger.error(f"Error fetching active trades info: {e}", exc_info=True)
        return result

    @staticmethod
    def _calc_streaks(trades):
        """Calculate current win/loss streak from most recent trades.
        Returns (streak_count, streak_type) e.g. (3, 'win') or (2, 'loss')"""
        if not trades:
            return 0, None
        # trades are ordered by close_time DESC from get_trade_data
        streak_type = trades[0].get('result')
        if not streak_type:
            return 0, None
        count = 0
        for t in trades:
            if t.get('result') == streak_type:
                count += 1
            else:
                break
        return count, streak_type

    @staticmethod
    def _calc_directional_stats(trades):
        """Split trade stats by direction (Long vs Short).
        Returns dict with 'long' and 'short' keys."""
        result = {}
        for direction in ['trigger_long', 'trigger_short']:
            key = 'long' if direction == 'trigger_long' else 'short'
            subset = [t for t in trades if t.get('direction') == direction]
            if not subset:
                result[key] = {'trades': 0, 'wins': 0, 'losses': 0, 'win_rate': 0, 'pnl': 0}
                continue
            wins = sum(1 for t in subset if t.get('result') == 'win')
            losses = sum(1 for t in subset if t.get('result') == 'loss')
            pnl = sum(ReportGenerator._get_exit_pnl(t) for t in subset)
            wr = (wins / len(subset) * 100) if subset else 0
            result[key] = {
                'trades': len(subset), 'wins': wins, 'losses': losses,
                'win_rate': wr, 'pnl': pnl,
            }
        return result

    def _format_trade_result(self, trades):
        """Analyze trades and return stats dict"""
        total = len(trades)
        wins = sum(1 for t in trades if t.get('result') == 'win')
        losses = sum(1 for t in trades if t.get('result') == 'loss')

        pnls = [self._get_exit_pnl(t) for t in trades]
        total_profit = sum(p for p in pnls if p > 0)
        total_loss = sum(p for p in pnls if p < 0)
        net_pnl = sum(pnls)

        # best/worst by peak profit (true peak, for display only)
        best_trade = max(trades, key=lambda t: t.get('peak_profit_pct') if t.get('peak_profit_pct') is not None else 0) if trades else None
        worst_trade = min(trades, key=self._get_exit_pnl) if trades else None

        # Calculate durations
        durations = []
        for t in trades:
            try:
                close_t = datetime.fromisoformat(t.get('close_time', ''))
                start_t = datetime.fromisoformat(t.get('start_time', ''))
                durations.append((close_t - start_t).total_seconds())
            except Exception:
                pass

        avg_duration = sum(durations) / len(durations) if durations else 0

        # Avg exit P&L per winning/losing trade
        avg_win = total_profit / wins if wins > 0 else 0
        avg_loss = total_loss / losses if losses > 0 else 0

        # Reward:Risk ratio
        rr_ratio = (avg_win / abs(avg_loss)) if avg_loss != 0 else 0

        # Current streak
        streak_count, streak_type = self._calc_streaks(list(reversed(trades)))

        # Directional breakdown
        dir_stats = self._calc_directional_stats(trades)

        # Equity simulation (start with $1000, compound per-trade)
        equity = 1000.0
        for t in trades:
            equity *= (1 + self._get_exit_pnl(t) / 100)

        return {
            'total': total,
            'wins': wins,
            'losses': losses,
            'win_rate': (wins / total * 100) if total > 0 else 0,
            'net_pnl': net_pnl,
            'total_profit': total_profit,
            'total_loss': total_loss,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'avg_duration': avg_duration,
            'rr_ratio': rr_ratio,
            'best': best_trade,
            'worst': worst_trade,
            'streak_count': streak_count,
            'streak_type': streak_type,
            'dir_stats': dir_stats,
            'equity': equity,
        }
    
    def _format_profit_bar(self, pnl_pct):
        """Format PnL with visual bar"""
        if pnl_pct >= 0:
            bars = min(int(pnl_pct / 2), 20)
            return f"🟢 +{pnl_pct:.2f}% {'█' * bars}"
        else:
            bars = min(int(abs(pnl_pct) / 2), 20)
            return f"🔴 {pnl_pct:.2f}% {'█' * bars}"
    
    def _get_trade_result_text(self, stats, is_daily=True, day_name=None):
        """Format trade analysis into readable text"""
        lines = []

        # Active trades (always show)
        active_info = stats.get('active_info', {})
        active_count = active_info.get('count', 0)
        if active_count > 0:
            unrealized = active_info['unrealized_pnl']
            in_profit = active_info.get('in_profit', 0)
            in_loss = active_info.get('in_loss', 0)
            icon = "🟢" if unrealized >= 0 else "🔴"
            lines.append(f"🔄 Active Trades: <b>{active_count}</b> ({icon} Unrealized: {unrealized:+.2f}%)")
            lines.append(f"   ✅ In Profit: {in_profit} | ❌ In Loss: {in_loss}")

        # Win/Loss summary
        win_str = f"🏆 WIN: {stats['wins']}" if stats['wins'] > 0 else ""
        loss_str = f"❌ LOSS: {stats['losses']}" if stats['losses'] > 0 else ""

        if stats['total'] > 0:
            separator = " | " if win_str and loss_str else ""
            lines.append(f"{'📊' if is_daily else '📈'} Closed Trades: <b>{stats['total']}</b>")
            lines.append(f"   {win_str}{separator}{loss_str}")
            # Closed profit/loss breakdown
            lines.append(f"   📈 Total Profit: <b>+{stats['total_profit']:.2f}%</b>")
            lines.append(f"   📉 Total Loss: <b>{stats['total_loss']:.2f}%</b>")
            lines.append(f"   {self._format_profit_bar(stats['net_pnl'])}")
        else:
            lines.append("📊 Closed Trades: <b>0</b>")

        # Best/Worst trade
        if stats['best'] and stats['best'].get('peak_profit_pct') is not None and stats['best']['peak_profit_pct'] > 0:
            best_sym = stats['best']['symbol'].split('/')[0] if '/' in stats['best'].get('symbol', '') else stats['best'].get('symbol', '?')
            lines.append(f"🏆 Best: <b>{best_sym}</b> (+{stats['best']['peak_profit_pct']:.2f}%)")
        if stats['worst']:
            worst_exit = self._get_exit_pnl(stats['worst'])
            worst_sym = stats['worst']['symbol'].split('/')[0] if '/' in stats['worst'].get('symbol', '') else stats['worst'].get('symbol', '?')
            lines.append(f"💀 Worst: <b>{worst_sym}</b> ({worst_exit:+.2f}%)")

        # Averages + RR ratio
        if stats['total'] > 0:
            lines.append(f"📈 Avg Win: <b>+{stats['avg_win']:.2f}%</b> | Avg Loss: <b>{stats['avg_loss']:.2f}%</b>")

            lines.append(f"⏱️ Avg Duration: <b>{format_duration(stats['avg_duration'])}</b>")

        # Current streak
        sc, st = stats.get('streak_count', 0), stats.get('streak_type')
        if sc > 0:
            streak_icon = "🔥" if st == 'win' else "❄️"
            streak_label = "Wins" if st == 'win' else "Losses"
            lines.append(f"{streak_icon} Streak: <b>{sc} {streak_label}</b>")

        # Equity simulation
        if stats['total'] > 0:
            lines.append(f"💰 Equity ($1000): <b>${stats['equity']:,.2f}</b>")

        return "\n".join(lines)
    
    async def generate_daily_report(self):
        """Generate and send Daily Report for the previous calendar UTC day."""
        now = datetime.now(timezone.utc)
        today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        day_start = today_start - timedelta(days=1)

        # Fetch data
        trades = await self.get_trade_data(since_time=day_start, until_time=today_start)
        signals = await self.get_signal_counts(since_time=day_start, until_time=today_start)
        stats = self._format_trade_result(trades)
        stats['active_info'] = await self.get_active_trades_info()

        # Signal conversion rate
        total_arms = signals['armed_long'] + signals['armed_short']
        total_triggers = signals['trigger_long'] + signals['trigger_short']
        conversion = (total_triggers / total_arms * 100) if total_arms > 0 else 0

        # Build message
        day_name = day_start.strftime('%A')
        date_str = day_start.strftime('%d-%b-%Y')

        msg = "📊 <b>RSI BOT - DAILY REPORT</b>\n"
        msg += f"📅 {day_name}, {date_str}\n"
        msg += "━━━━━━━━━━━━━━━━━━━\n\n"

        msg += "📈 <b>SIGNAL SUMMARY</b>\n"
        msg += "━━━━━━━━━━━━━━━━━━━\n"
        msg += f"🟢 Armed LONG: <b>{signals['armed_long']}</b>\n"
        msg += f"🔴 Armed SHORT: <b>{signals['armed_short']}</b>\n"
        msg += f"🚀 Long Triggers: <b>{signals['trigger_long']}</b>\n"
        msg += f"💀 Short Triggers: <b>{signals['trigger_short']}</b>\n"
        msg += f"🎯 Conversion: <b>{conversion:.1f}%</b> ({total_triggers}/{total_arms})\n\n"

        msg += "📊 <b>TRADE RESULTS</b>\n"
        msg += "━━━━━━━━━━━━━━━━━━━\n"
        msg += f"{self._get_trade_result_text(stats, is_daily=True, day_name=day_name)}\n\n"

        # Quick stats
        if stats['total'] > 0:
            msg += "💡 <b>QUICK STATS</b>\n"
            msg += "━━━━━━━━━━━━━━━━━━━\n"
            msg += f"⭐ Win Rate: <b>{stats['win_rate']:.1f}%</b>\n"
            msg += f"💰 Net P&L: <b>{stats['net_pnl']:+.2f}%</b>\n"

        msg += "\n━━━━━━━━━━━━━━━━━━━\n"
        msg += f"⏰ {now.strftime('%H:%M')} UTC"

        logger.info(f"📊 Daily report generated | Trades: {stats['total']} | P&L: {stats['net_pnl']:+.2f}%")
        return await self.tg.send_message(msg)
    
    async def generate_weekly_report(self):
        """Generate and send Weekly Report (last 7 days UTC)"""
        now = datetime.now(timezone.utc)
        week_ago = now - timedelta(days=7)

        trades = await self.get_trade_data(since_time=week_ago, until_time=now)
        stats = self._format_trade_result(trades)
        stats['active_info'] = await self.get_active_trades_info()

        iso_week = self._iso_year_week(now)
        year, week_num = iso_week.split('-W')

        # Day-wise breakdown
        day_stats = {}
        for t in trades:
            try:
                close_time = datetime.fromisoformat(t.get('close_time', ''))
                day_name = close_time.strftime('%A')
                if day_name not in day_stats:
                    day_stats[day_name] = {'wins': 0, 'losses': 0, 'total': 0, 'pnl': 0}
                day_stats[day_name]['total'] += 1
                if t.get('result') == 'win':
                    day_stats[day_name]['wins'] += 1
                else:
                    day_stats[day_name]['losses'] += 1
                pnl = self._get_exit_pnl(t)
                day_stats[day_name]['pnl'] += pnl
            except Exception:
                pass

        # Build message
        msg = "📊 <b>RSI BOT - WEEKLY REPORT</b>\n"
        msg += f"📅 Week {week_num}, {year}\n"
        msg += "━━━━━━━━━━━━━━━━━━━━━━━\n\n"

        msg += "📈 <b>OVERALL PERFORMANCE</b>\n"
        msg += "━━━━━━━━━━━━━━━━━━━━━━━\n"
        msg += f"{self._get_trade_result_text(stats, is_daily=False)}\n\n"

        # Directional breakdown
        ds = stats.get('dir_stats', {})
        if stats['total'] > 0:
            long_d = ds.get('long', {})
            short_d = ds.get('short', {})
            if long_d.get('trades', 0) > 0 or short_d.get('trades', 0) > 0:
                msg += "📊 <b>DIRECTIONAL BREAKDOWN</b>\n"
                msg += "━━━━━━━━━━━━━━━━━━━━━━━\n"
                if long_d.get('trades', 0) > 0:
                    msg += f"📈 Longs: <b>{long_d['trades']}</b> trades | WR: {long_d['win_rate']:.0f}% | P&L: {long_d['pnl']:+.2f}%\n"
                if short_d.get('trades', 0) > 0:
                    msg += f"📉 Shorts: <b>{short_d['trades']}</b> trades | WR: {short_d['win_rate']:.0f}% | P&L: {short_d['pnl']:+.2f}%\n"
                msg += "\n"

        # Day-wise breakdown
        if day_stats:
            msg += "📅 <b>DAY-WISE BREAKDOWN</b>\n"
            msg += "━━━━━━━━━━━━━━━━━━━━━━━\n"
            days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            best_day = None
            worst_day = None
            for d in days_order:
                if d in day_stats:
                    ds_d = day_stats[d]
                    bar = "🟢" if ds_d['pnl'] >= 0 else "🔴"
                    wr = (ds_d['wins'] / ds_d['total'] * 100) if ds_d['total'] > 0 else 0
                    msg += f"{bar} {d}: {ds_d['total']} trades | WR: {wr:.0f}% | P&L: {ds_d['pnl']:+.2f}%\n"
                    if best_day is None or ds_d['pnl'] > day_stats[best_day]['pnl']:
                        best_day = d
                    if worst_day is None or ds_d['pnl'] < day_stats[worst_day]['pnl']:
                        worst_day = d

            if best_day and worst_day:
                msg += f"\n⭐ Best Day: <b>{best_day}</b> | ⚠️ Worst: <b>{worst_day}</b>\n"

        msg += "\n━━━━━━━━━━━━━━━━━━━━━━━\n"
        msg += f"⏰ {now.strftime('%H:%M')} UTC"

        logger.info(f"📊 Weekly report generated | Trades: {stats['total']} | P&L: {stats['net_pnl']:+.2f}%")
        return await self.tg.send_message(msg)
    
    async def generate_monthly_report(self):
        """Generate and send Monthly Report for the previous completed UTC calendar month."""
        now = datetime.now(timezone.utc)
        first_of_this_month = self._month_start(now)
        first_of_last_month = self._month_start(first_of_this_month - timedelta(days=1))
        first_of_prev_month = self._month_start(first_of_last_month - timedelta(days=1))

        trades_this = await self.get_trade_data(since_time=first_of_last_month, until_time=first_of_this_month)
        trades_last = await self.get_trade_data(since_time=first_of_prev_month, until_time=first_of_last_month)

        stats_this = self._format_trade_result(trades_this)
        stats_this['active_info'] = await self.get_active_trades_info()
        stats_last = self._format_trade_result(trades_last)

        month_name = first_of_last_month.strftime('%B %Y')

        # Per-coin stats
        coin_stats = defaultdict(lambda: {'trades': 0, 'wins': 0, 'pnl': 0})
        for t in trades_this:
            sym = t.get('symbol', 'Unknown').split('/')[0] if '/' in t.get('symbol', '') else t.get('symbol', 'Unknown')
            coin_stats[sym]['trades'] += 1
            if t.get('result') == 'win':
                coin_stats[sym]['wins'] += 1
            pnl = ReportGenerator._get_exit_pnl(t)
            coin_stats[sym]['pnl'] += pnl

        top_coins = sorted(coin_stats.items(), key=lambda x: x[1]['pnl'], reverse=True)[:5]
        worst_coins = sorted(coin_stats.items(), key=lambda x: x[1]['pnl'])[:5]

        # Build message
        msg = "📊 <b>RSI BOT - MONTHLY REPORT</b>\n"
        msg += f"📅 {month_name}\n"
        msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"

        msg += "📈 <b>MONTHLY PERFORMANCE</b>\n"
        msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        msg += f"{self._get_trade_result_text(stats_this, is_daily=False)}\n\n"

        # Directional breakdown
        ds = stats_this.get('dir_stats', {})
        if stats_this['total'] > 0:
            long_d = ds.get('long', {})
            short_d = ds.get('short', {})
            if long_d.get('trades', 0) > 0 or short_d.get('trades', 0) > 0:
                msg += "📊 <b>DIRECTIONAL BREAKDOWN</b>\n"
                msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                if long_d.get('trades', 0) > 0:
                    msg += f"📈 Longs: <b>{long_d['trades']}</b> trades | WR: {long_d['win_rate']:.0f}% | P&L: {long_d['pnl']:+.2f}%\n"
                if short_d.get('trades', 0) > 0:
                    msg += f"📉 Shorts: <b>{short_d['trades']}</b> trades | WR: {short_d['win_rate']:.0f}% | P&L: {short_d['pnl']:+.2f}%\n"
                msg += "\n"

        # Month-over-month comparison
        if stats_last['total'] > 0:
            change = stats_this['net_pnl'] - stats_last['net_pnl']
            wr_change = stats_this['win_rate'] - stats_last['win_rate']
            arrow = "📈" if change >= 0 else "📉"
            msg += "📊 <b>vs LAST MONTH</b>\n"
            msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            msg += f"{arrow} P&L Change: <b>{change:+.2f}%</b>\n"
            msg += f"   Win Rate: {stats_last['win_rate']:.1f}% → <b>{stats_this['win_rate']:.1f}%</b> ({wr_change:+.1f}%)\n"
            msg += f"📈 Trades: {stats_last['total']} → <b>{stats_this['total']}</b>\n\n"

        # Top 5 winners
        if top_coins:
            msg += "🏆 <b>TOP PERFORMERS</b>\n"
            msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            for i, (sym, sc) in enumerate(top_coins, 1):
                wr = (sc['wins'] / sc['trades'] * 100) if sc['trades'] > 0 else 0
                medal = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"][i-1] if i <= 5 else f"{i}."
                msg += f"{medal} <b>{sym}/USDT</b>: {sc['trades']} trades | WR: {wr:.0f}% | P&L: {sc['pnl']:+.2f}%\n"

        # Bottom 5 losers
        loser_coins = [x for x in worst_coins if x[1]['pnl'] < 0]
        if loser_coins:
            msg += "\n💀 <b>WORST PERFORMERS</b>\n"
            msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            for i, (sym, sc) in enumerate(loser_coins, 1):
                wr = (sc['wins'] / sc['trades'] * 100) if sc['trades'] > 0 else 0
                msg += f"{i}. <b>{sym}/USDT</b>: {sc['trades']} trades | WR: {wr:.0f}% | P&L: {sc['pnl']:+.2f}%\n"

        msg += "\n━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        msg += f"⏰ {now.strftime('%H:%M')} UTC"

        logger.info(f"📊 Monthly report generated | Trades: {stats_this['total']} | P&L: {stats_this['net_pnl']:+.2f}%")
        return await self.tg.send_message(msg)
    
    async def check_and_send_reports(self):
        """Check if reports are due and send them after UTC day/week/month rollover."""
        now = datetime.now(timezone.utc)
        today_date = now.strftime('%Y-%m-%d')
        today_week = self._iso_year_week(now)
        today_month = now.strftime('%Y-%m')
        
        # Daily: send once per day
        if self._last_daily_date != today_date:
            try:
                if await self.generate_daily_report() is not None:
                    self._last_daily_date = today_date
                    await self.save_metadata('last_daily_date', today_date)
                else:
                    logger.warning("Daily report send returned None, will retry next cycle")
            except Exception as e:
                logger.error(f"Daily report failed, will retry next cycle: {e}")

        # Weekly: catch-up if missed (regardless of weekday)
        if self._last_weekly_week != today_week:
            try:
                if await self.generate_weekly_report() is not None:
                    self._last_weekly_week = today_week
                    await self.save_metadata('last_weekly_week', today_week)
                else:
                    logger.warning("Weekly report send returned None, will retry next cycle")
            except Exception as e:
                logger.error(f"Weekly report failed, will retry next cycle: {e}")

        # Monthly: catch-up if missed (regardless of day of month)
        if self._last_monthly_month != today_month:
            try:
                if await self.generate_monthly_report() is not None:
                    self._last_monthly_month = today_month
                    await self.save_metadata('last_monthly_month', today_month)
                else:
                    logger.warning("Monthly report send returned None, will retry next cycle")
            except Exception as e:
                logger.error(f"Monthly report failed, will retry next cycle: {e}")

    async def check_signal_day_complete(self):
        """Check if any signal-day batch is now fully complete (all triggers closed).
        Called after every trade close. Returns list of completed dates.
        Bug #6: iterates the in-memory _pending_signal_dates set instead of
        re-scanning all of trade_results on every close."""
        completed_dates = []
        try:
            for signal_date in list(self._pending_signal_dates):
                if not signal_date:
                    continue

                # Already reported? discard from the set and skip.
                cursor = await self.db.db.execute(
                    'SELECT 1 FROM signal_day_reports WHERE signal_date = ?', (signal_date,))
                if await cursor.fetchone():
                    self._pending_signal_dates.discard(signal_date)
                    continue

                # 2. How many trigger signals fired on this date?
                cursor = await self.db.db.execute('''
                    SELECT COUNT(*) FROM signal_history
                    WHERE signal_type IN ('trigger_long', 'trigger_short')
                    AND signal_date = ?
                ''', (signal_date,))
                total_signals = (await cursor.fetchone())[0]

                if total_signals == 0:
                    continue

                # 3. How many trades from this signal date are closed?
                cursor = await self.db.db.execute('''
                    SELECT COUNT(*) FROM trade_results
                    WHERE signal_date = ?
                ''', (signal_date,))
                closed_trades = (await cursor.fetchone())[0]

                # 4. How many active trades started on this date?
                # active_trades.start_time is Unix timestamp
                try:
                    day_start = datetime.strptime(signal_date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
                    day_end = day_start + timedelta(days=1)
                    ts_start = day_start.timestamp()
                    ts_end = day_end.timestamp()
                    cursor = await self.db.db.execute('''
                        SELECT COUNT(*) FROM active_trades
                        WHERE start_time >= ? AND start_time < ?
                    ''', (ts_start, ts_end))
                    active_from_this_day = (await cursor.fetchone())[0]
                except Exception as e:
                    logger.debug(f"Error checking active trades for {signal_date}: {e}")
                    active_from_this_day = -1  # Safe default: skip this date, don't send premature report

                # 5. If no active trades remain from this day AND total signals > 0, AND day is in the past, it's complete!
                today_str = datetime.now(timezone.utc).strftime('%Y-%m-%d')
                if active_from_this_day == 0 and closed_trades >= total_signals and signal_date < today_str:
                    completed_dates.append(signal_date)
                    logger.info(f"🏁 Signal-day {signal_date} BATCH COMPLETE: {closed_trades}/{total_signals} signals closed")

        except Exception as e:
            logger.error(f"Error checking signal-day completion: {e}", exc_info=True)

        return completed_dates

    async def generate_signal_day_report(self, signal_date):
        """Generate and send a FINAL report for a signal day when all its triggers are closed.
        signal_date format: 'YYYY-MM-DD'"""
        try:
            # 1. Get all signals for this date
            cursor = await self.db.db.execute('''
                SELECT signal_type, COUNT(*) as cnt
                FROM signal_history
                WHERE signal_date = ?
                AND signal_type IN ('armed_long', 'armed_short', 'trigger_long', 'trigger_short')
                GROUP BY signal_type
            ''', (signal_date,))
            signal_counts = {row[0]: row[1] for row in await cursor.fetchall()}
            armed_long = signal_counts.get('armed_long', 0)
            armed_short = signal_counts.get('armed_short', 0)
            trigger_long = signal_counts.get('trigger_long', 0)
            trigger_short = signal_counts.get('trigger_short', 0)
            total_triggers = trigger_long + trigger_short

            # 2. Get all closed trades from this signal date
            trades = []
            cursor = await self.db.db.execute('''
                SELECT * FROM trade_results
                WHERE signal_date = ?
                ORDER BY close_time ASC
            ''', (signal_date,))
            rows = await cursor.fetchall()
            for row in rows:
                trades.append(dict(row))

            if not trades and total_triggers == 0:
                return

            # 3. Calculate stats
            stats = self._format_trade_result(trades)

            # 4. How many days did it take for all to close?
            if trades:
                last_close = trades[-1].get('close_time', '')
                try:
                    start_dt = datetime.fromisoformat(signal_date + 'T00:00:00+00:00')
                    last_dt = datetime.fromisoformat(last_close)
                    duration_days = max(1, (last_dt - start_dt).days)
                except (ValueError, TypeError):
                    duration_days = 0
            else:
                duration_days = 0

            # 5. TP hit vs SL hit breakdown
            tp_hits = sum(1 for t in trades if t.get('profit_achieved'))
            sl_hits = sum(1 for t in trades if t.get('close_reason') == 'stoploss')
            dir_changes = sum(1 for t in trades if t.get('close_reason') == 'direction_change')

            # 6. Per-trade breakdown
            trade_lines = []
            for i, t in enumerate(trades, 1):
                sym = t.get('symbol', '?')
                if '/' in sym:
                    sym = sym.split('/')[0]
                direction = "📈" if t.get('direction') == 'trigger_long' else "📉"
                pnl = self._get_exit_pnl(t)
                result_icon = "✅" if t.get('result') == 'win' else "❌"
                reason = t.get('close_reason', '?')
                trade_lines.append(f"  {result_icon} {direction} {sym}: {pnl:+.2f}% ({reason})")

            # 7. Build message
            readable_date = datetime.strptime(signal_date, '%Y-%m-%d').strftime('%d-%b-%Y')
            msg = "🏁 <b>SIGNAL BATCH COMPLETE</b>\n"
            msg += f"📅 Signal Date: <b>{readable_date}</b>\n"
            msg += f"⏱️ Resolution: <b>{duration_days} day{'s' if duration_days != 1 else ''}</b>\n"
            msg += "━━━━━━━━━━━━━━━━━━━\n\n"

            msg += "📈 <b>SIGNALS FIRED</b>\n"
            msg += "━━━━━━━━━━━━━━━━━━━\n"
            msg += f"🟢 Armed LONG: <b>{armed_long}</b>\n"
            msg += f"🔴 Armed SHORT: <b>{armed_short}</b>\n"
            msg += f"🚀 Long Triggers: <b>{trigger_long}</b>\n"
            msg += f"💀 Short Triggers: <b>{trigger_short}</b>\n\n"

            msg += "📊 <b>FINAL RESULTS</b>\n"
            msg += "━━━━━━━━━━━━━━━━━━━\n"
            msg += f"📊 Total Triggers: <b>{total_triggers}</b>\n"
            msg += f"🏆 WIN: <b>{stats['wins']}</b> | ❌ LOSS: <b>{stats['losses']}</b>\n"
            msg += f"🎯 TP Hit: <b>{tp_hits}</b> | 💀 SL Hit: <b>{sl_hits}</b>\n"
            if dir_changes > 0:
                msg += f"🔄 Direction Change: <b>{dir_changes}</b>\n"
            msg += f"📈 Total Profit: <b>+{stats['total_profit']:.2f}%</b>\n"
            msg += f"📉 Total Loss: <b>{stats['total_loss']:.2f}%</b>\n"
            msg += f"{'🟢' if stats['net_pnl'] >= 0 else '🔴'} Net P&L: <b>{stats['net_pnl']:+.2f}%</b>\n"
            msg += f"💰 Equity ($1000): <b>${stats['equity']:,.2f}</b>\n\n"

            # Per-trade breakdown
            if trade_lines:
                msg += "📋 <b>TRADE BREAKDOWN</b>\n"
                msg += "━━━━━━━━━━━━━━━━━━━\n"
                msg += "\n".join(trade_lines) + "\n"

            msg += "\n━━━━━━━━━━━━━━━━━━━\n"
            msg += f"⏰ {datetime.now(timezone.utc).strftime('%H:%M')} UTC"

            # 8. Send report first, then mark as reported only on success
            if await self.tg.send_message(msg) is not None:
                await self.db.db.execute(
                    'INSERT OR IGNORE INTO signal_day_reports (signal_date, reported_at) VALUES (?, ?)',
                    (signal_date, datetime.now(timezone.utc).isoformat())
                )
                await self.db.db.commit()
                logger.info(f"🏁 Signal-day report sent for {readable_date} | Trades: {stats['total']} | P&L: {stats['net_pnl']:+.2f}%")
            else:
                logger.warning(f"⏳ Signal-day report for {readable_date} send failed, will retry next time")

        except Exception as e:
            logger.error(f"Error generating signal-day report for {signal_date}: {e}", exc_info=True)

    async def check_month_batch_complete(self):
        """Check if any month's trigger signals are now fully complete.
        Returns list of month_keys (YYYY-MM) that are complete.
        Bug #6: iterates the in-memory _pending_months set instead of
        re-scanning all of trade_results on every close."""
        completed_months = []
        try:
            for month_key in list(self._pending_months):
                if not month_key:
                    continue

                # Already reported? discard from the set and skip.
                cursor = await self.db.db.execute(
                    'SELECT 1 FROM month_batch_reports WHERE month_key = ?', (month_key,))
                if await cursor.fetchone():
                    self._pending_months.discard(month_key)
                    continue

                # How many trigger signals fired in this month?
                month_start_str = month_key + '-01'
                if month_key[5:7] == '12':
                    month_end_str = f'{int(month_key[:4]) + 1}-01-01'
                else:
                    month_end_str = f'{month_key[:4]}-{int(month_key[5:7]) + 1:02d}-01'
                cursor = await self.db.db.execute('''
                    SELECT COUNT(*) FROM signal_history
                    WHERE signal_type IN ('trigger_long', 'trigger_short')
                    AND signal_date >= ? AND signal_date < ?
                ''', (month_start_str, month_end_str))
                total_signals = (await cursor.fetchone())[0]

                if total_signals == 0:
                    continue

                # How many trades from this month are closed?
                cursor = await self.db.db.execute('''
                    SELECT COUNT(*) FROM trade_results
                    WHERE month_key = ?
                ''', (month_key,))
                closed_trades = (await cursor.fetchone())[0]

                # How many active trades started in this month?
                try:
                    month_start = datetime.strptime(month_key + '-01', '%Y-%m-%d').replace(tzinfo=timezone.utc)
                    if month_start.month == 12:
                        month_end = month_start.replace(year=month_start.year + 1, month=1)
                    else:
                        month_end = month_start.replace(month=month_start.month + 1)
                    ts_start = month_start.timestamp()
                    ts_end = month_end.timestamp()
                    cursor = await self.db.db.execute('''
                        SELECT COUNT(*) FROM active_trades
                        WHERE start_time >= ? AND start_time < ?
                    ''', (ts_start, ts_end))
                    active_from_this_month = (await cursor.fetchone())[0]
                except Exception as e:
                    logger.debug(f"Error checking active trades for {month_key}: {e}")
                    active_from_this_month = -1  # Safe default: skip this month, don't send premature report

                # If no active trades remain from this month AND all signals closed AND month is in the past, it's complete!
                today_month = datetime.now(timezone.utc).strftime('%Y-%m')
                if active_from_this_month == 0 and closed_trades >= total_signals and month_key < today_month:
                    completed_months.append(month_key)
                    logger.info(f"🏁 Month batch {month_key} COMPLETE: {closed_trades}/{total_signals} signals closed")

        except Exception as e:
            logger.error(f"Error checking month batch completion: {e}", exc_info=True)

        return completed_months

    async def generate_month_batch_report(self, month_key):
        """Generate and send a FINAL report for a month when all its triggers are closed.
        month_key format: 'YYYY-MM'"""
        try:
            # 1. Get all signals for this month
            month_start_str = month_key + '-01'
            if month_key[5:7] == '12':
                month_end_str = f'{int(month_key[:4]) + 1}-01-01'
            else:
                month_end_str = f'{month_key[:4]}-{int(month_key[5:7]) + 1:02d}-01'
            cursor = await self.db.db.execute('''
                SELECT signal_type, COUNT(*) as cnt
                FROM signal_history
                WHERE signal_date >= ? AND signal_date < ?
                AND signal_type IN ('armed_long', 'armed_short', 'trigger_long', 'trigger_short')
                GROUP BY signal_type
            ''', (month_start_str, month_end_str))
            signal_counts = {row[0]: row[1] for row in await cursor.fetchall()}
            armed_long = signal_counts.get('armed_long', 0)
            armed_short = signal_counts.get('armed_short', 0)
            trigger_long = signal_counts.get('trigger_long', 0)
            trigger_short = signal_counts.get('trigger_short', 0)
            total_triggers = trigger_long + trigger_short

            # 2. Get all closed trades from this month
            trades = []
            cursor = await self.db.db.execute('''
                SELECT * FROM trade_results
                WHERE month_key = ?
                ORDER BY close_time ASC
            ''', (month_key,))
            for row in await cursor.fetchall():
                trades.append(dict(row))

            if not trades and total_triggers == 0:
                return

            # 3. Calculate stats
            stats = self._format_trade_result(trades)

            # 4. Duration — how many days for all trades to close
            if trades:
                last_close = trades[-1].get('close_time', '')
                try:
                    last_dt = datetime.fromisoformat(last_close)
                    month_start = datetime.strptime(month_key + '-01', '%Y-%m-%d').replace(tzinfo=timezone.utc)
                    duration_days = max(1, (last_dt - month_start).days)
                except (ValueError, TypeError):
                    duration_days = 0
            else:
                duration_days = 0

            # 5. TP/SL/Direction change breakdown
            tp_hits = sum(1 for t in trades if t.get('profit_achieved'))
            sl_hits = sum(1 for t in trades if t.get('close_reason') == 'stoploss')
            dir_changes = sum(1 for t in trades if t.get('close_reason') == 'direction_change')

            # 6. Per-coin breakdown (top 5 + worst 5)
            coin_stats = defaultdict(lambda: {'trades': 0, 'wins': 0, 'pnl': 0})
            for t in trades:
                sym = t.get('symbol', 'Unknown').split('/')[0] if '/' in t.get('symbol', '') else t.get('symbol', 'Unknown')
                coin_stats[sym]['trades'] += 1
                if t.get('result') == 'win':
                    coin_stats[sym]['wins'] += 1
                coin_stats[sym]['pnl'] += self._get_exit_pnl(t)

            top_coins = sorted(coin_stats.items(), key=lambda x: x[1]['pnl'], reverse=True)[:5]
            worst_coins = [x for x in sorted(coin_stats.items(), key=lambda x: x[1]['pnl']) if x[1]['pnl'] < 0][:5]

            # 7. Directional breakdown
            dir_stats = self._calc_directional_stats(trades)

            # 8. Build message
            readable_month = datetime.strptime(month_key + '-01', '%Y-%m-%d').strftime('%B %Y')
            msg = "🏁 <b>MONTH BATCH COMPLETE</b>\n"
            msg += f"📅 Month: <b>{readable_month}</b>\n"
            msg += f"⏱️ Resolution: <b>{duration_days} days</b>\n"
            msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"

            msg += "📈 <b>SIGNALS FIRED</b>\n"
            msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            msg += f"🟢 Armed LONG: <b>{armed_long}</b>\n"
            msg += f"🔴 Armed SHORT: <b>{armed_short}</b>\n"
            msg += f"🚀 Long Triggers: <b>{trigger_long}</b>\n"
            msg += f"💀 Short Triggers: <b>{trigger_short}</b>\n\n"

            msg += "📊 <b>FINAL RESULTS</b>\n"
            msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            msg += f"📊 Total Triggers: <b>{total_triggers}</b>\n"
            msg += f"🏆 WIN: <b>{stats['wins']}</b> | ❌ LOSS: <b>{stats['losses']}</b>\n"
            msg += f"🎯 TP Hit: <b>{tp_hits}</b> | 💀 SL Hit: <b>{sl_hits}</b>\n"
            if dir_changes > 0:
                msg += f"🔄 Direction Change: <b>{dir_changes}</b>\n"
            msg += f"📈 Total Profit: <b>+{stats['total_profit']:.2f}%</b>\n"
            msg += f"📉 Total Loss: <b>{stats['total_loss']:.2f}%</b>\n"
            msg += f"{'🟢' if stats['net_pnl'] >= 0 else '🔴'} Net P&L: <b>{stats['net_pnl']:+.2f}%</b>\n"
            msg += f"💰 Equity ($1000): <b>${stats['equity']:,.2f}</b>\n\n"

            # Directional breakdown
            long_d = dir_stats.get('long', {})
            short_d = dir_stats.get('short', {})
            if long_d.get('trades', 0) > 0 or short_d.get('trades', 0) > 0:
                msg += "📊 <b>DIRECTIONAL BREAKDOWN</b>\n"
                msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                if long_d.get('trades', 0) > 0:
                    msg += f"📈 Longs: <b>{long_d['trades']}</b> trades | WR: {long_d['win_rate']:.0f}% | P&L: {long_d['pnl']:+.2f}%\n"
                if short_d.get('trades', 0) > 0:
                    msg += f"📉 Shorts: <b>{short_d['trades']}</b> trades | WR: {short_d['win_rate']:.0f}% | P&L: {short_d['pnl']:+.2f}%\n"
                msg += "\n"

            # Top 5 winners
            if top_coins:
                msg += "🏆 <b>TOP PERFORMERS</b>\n"
                msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                for i, (sym, sc) in enumerate(top_coins, 1):
                    wr = (sc['wins'] / sc['trades'] * 100) if sc['trades'] > 0 else 0
                    medal = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"][i - 1] if i <= 5 else f"{i}."
                    msg += f"{medal} <b>{sym}/USDT</b>: {sc['trades']} trades | WR: {wr:.0f}% | P&L: {sc['pnl']:+.2f}%\n"
                msg += "\n"

            # Bottom 5 losers
            if worst_coins:
                msg += "💀 <b>WORST PERFORMERS</b>\n"
                msg += "━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                for i, (sym, sc) in enumerate(worst_coins, 1):
                    wr = (sc['wins'] / sc['trades'] * 100) if sc['trades'] > 0 else 0
                    msg += f"{i}. <b>{sym}/USDT</b>: {sc['trades']} trades | WR: {wr:.0f}% | P&L: {sc['pnl']:+.2f}%\n"

            msg += "\n━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            msg += f"⏰ {datetime.now(timezone.utc).strftime('%H:%M')} UTC"

            # 9. Send report first, then mark as reported only on success
            if await self.tg.send_message(msg) is not None:
                await self.db.db.execute(
                    'INSERT OR IGNORE INTO month_batch_reports (month_key, reported_at) VALUES (?, ?)',
                    (month_key, datetime.now(timezone.utc).isoformat())
                )
                await self.db.db.commit()
                logger.info(f"🏁 Month batch report sent for {readable_month} | Trades: {stats['total']} | P&L: {stats['net_pnl']:+.2f}%")
            else:
                logger.warning(f"⏳ Month batch report for {readable_month} send failed, will retry next time")

        except Exception as e:
            logger.error(f"Error generating month batch report for {month_key}: {e}", exc_info=True)


# ==========================================
# TRADE RESULTS DB - Helper Functions
# ==========================================
async def create_trade_results_table(db):
    """Create trade_results and report_metadata tables if not exist"""
    await db.execute('''
        CREATE TABLE IF NOT EXISTS trade_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT,
            direction TEXT,
            entry_price REAL,
            stoploss REAL,
            exit_price REAL,
            result TEXT,
            peak_profit_pct REAL,
            exit_pnl_pct REAL,
            peak_price REAL,
            start_time TEXT,
            close_time TEXT,
            close_reason TEXT,
            duration_seconds INTEGER,
            trigger_msg_id INTEGER,
            profit_achieved INTEGER DEFAULT 0,
            signal_date TEXT,
            month_key TEXT
        )
        ''')
    await db.execute('CREATE INDEX IF NOT EXISTS idx_trade_results_signal_date ON trade_results(signal_date)')
    await db.execute('CREATE INDEX IF NOT EXISTS idx_trade_results_month_key ON trade_results(month_key)')
    await db.execute('CREATE INDEX IF NOT EXISTS idx_trade_results_close_time ON trade_results(close_time)')
    await db.execute('CREATE INDEX IF NOT EXISTS idx_trade_results_start_time ON trade_results(start_time)')
    await db.execute('''
        CREATE TABLE IF NOT EXISTS report_metadata (
            key TEXT PRIMARY KEY,
            value TEXT
        )
    ''')

    await db.execute('''
        CREATE TABLE IF NOT EXISTS signal_day_reports (
            signal_date TEXT PRIMARY KEY,
            reported_at TEXT
        )
    ''')

    await db.execute('''
        CREATE TABLE IF NOT EXISTS month_batch_reports (
            month_key TEXT PRIMARY KEY,
            reported_at TEXT
        )
    ''')

    # Migration: add missing columns if upgrading from old schema
    # GLMbug L2: validate column names against an allowlist before interpolating.
    _ALLOWED_COLUMNS = {'exit_pnl_pct': 'REAL', 'profit_achieved': 'INTEGER DEFAULT 0', 'signal_date': 'TEXT', 'month_key': 'TEXT'}
    cursor = await db.execute("PRAGMA table_info(trade_results)")
    existing_cols = {row[1] for row in await cursor.fetchall()}
    for col, col_type in _ALLOWED_COLUMNS.items():
        if col not in existing_cols:
            await db.execute(f'ALTER TABLE trade_results ADD COLUMN {col} {col_type}')

    await db.commit()


async def save_trade_result(db, trade_data, commit=True):
    """Save a closed trade result to DB.

    signal_date / month_key are derived from start_time (when the signal fired),
    NOT close_time — batch reports key on the signal day/month, not when the
    trade eventually closed.

    commit=False lets the caller fold this INSERT into a larger transaction
    (atomic trade close: DELETE active_trades + INSERT trade_results together).
    """
    _close_time = trade_data.get('close_time')
    _start_time = trade_data.get('start_time')
    _signal_date = None
    _month_key = None
    if _start_time:
        try:
            if isinstance(_start_time, (int, float)):
                _dt = datetime.fromtimestamp(_start_time, tz=timezone.utc)
            else:
                _dt = datetime.fromisoformat(str(_start_time).replace('Z', '+00:00'))
            _signal_date = _dt.strftime('%Y-%m-%d')
            _month_key = _dt.strftime('%Y-%m')
        except (ValueError, AttributeError, OSError, TypeError):
            pass
    await db.execute('''
    INSERT INTO trade_results
    (symbol, direction, entry_price, stoploss, exit_price, result,
    peak_profit_pct, exit_pnl_pct, peak_price, start_time, close_time,
    close_reason, duration_seconds, trigger_msg_id, profit_achieved,
    signal_date, month_key)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
    trade_data.get('symbol'),
    trade_data.get('direction'),
    trade_data.get('entry_price'),
    trade_data.get('stoploss'),
    trade_data.get('exit_price'),
    trade_data.get('result'),
    trade_data.get('peak_profit_pct'),
    trade_data.get('exit_pnl_pct'),
    trade_data.get('peak_price'),
    _start_time,
    _close_time,
    trade_data.get('close_reason'),
    trade_data.get('duration_seconds'),
    trade_data.get('trigger_msg_id'),
    1 if trade_data.get('profit_achieved') else 0,
    _signal_date,
    _month_key,
    ))
    if commit:
        await db.commit()