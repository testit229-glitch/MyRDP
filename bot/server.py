# ============================================
# HEALTH & STATS HTTP SERVER
# ============================================
# Lightweight aiohttp server exposing /health and /stats endpoints.
# Runs in the same event loop as the bot (no extra threads).
# ============================================

import time
import logging
from aiohttp import web

from config import CANDLE_DURATIONS, TIMEFRAMES

logger = logging.getLogger(__name__)


class HealthServer:
    """Minimal HTTP server for readiness, liveness, and live stats."""

    def __init__(self, bot, host='127.0.0.1', port=8080):
        self.bot = bot
        self.host = host
        self.port = port
        self._runner = None
        self._start_time = time.monotonic()

    @staticmethod
    def _timeframe_health(timeframe, stats, now):
        """Classify one stream without treating a 4h candle cadence as stale."""
        duration = CANDLE_DURATIONS[timeframe]
        fresh_limit = max(duration * 2, 300)
        stalled_limit = max(duration * 3, 600)
        connected = bool(stats.get('connected'))
        first_message = bool(stats.get('first_message_received'))
        activity_at = stats.get('last_activity_monotonic')
        processed_at = stats.get('last_processed_candle_monotonic')
        activity_age = None if not activity_at else max(0.0, now - activity_at)
        processed_age = None if not processed_at else max(0.0, now - processed_at)

        # A just-connected high timeframe may legitimately wait one full candle
        # for its first close. Afterwards, readiness is based on successful
        # callback receipts, not merely vendor transport activity: a stream that
        # receives messages while every strategy callback fails must not be ready.
        processing_age = processed_age if processed_age is not None else activity_age
        if not connected:
            state = 'disconnected'
        elif not first_message:
            state = 'awaiting_data'
        elif processing_age is not None and processing_age > stalled_limit:
            state = 'stalled'
        elif processing_age is not None and processing_age > fresh_limit:
            state = 'stale'
        else:
            state = 'fresh'

        return {
            'state': state,
            'connected': connected,
            'first_message_received': first_message,
            'last_stream_activity_seconds': None if activity_age is None else round(activity_age, 1),
            'last_processed_candle_age_seconds': None if processed_age is None else round(processed_age, 1),
            'freshness_limit_seconds': fresh_limit,
            'stalled_limit_seconds': stalled_limit,
            'pending_callbacks': stats.get('pending_callbacks', 0),
        }

    def _health_snapshot(self):
        now = time.monotonic()
        phase = getattr(self.bot, '_health_phase', 'ready')
        ws_stats = self.bot.ws_manager.get_stats(reset_interval=False) if self.bot.ws_manager else {}
        timeframes = {
            timeframe: self._timeframe_health(timeframe, ws_stats.get(timeframe, {}), now)
            for timeframe in TIMEFRAMES
        }
        ws_connected = any(item['connected'] for item in timeframes.values())
        idle = max(0.0, now - getattr(self.bot, '_last_candle_time', now))

        if phase in ('starting', 'syncing', 'stopping'):
            state = phase
        elif not ws_stats or not ws_connected:
            state = 'stalled'
        else:
            states = {item['state'] for item in timeframes.values()}
            if 'stalled' in states:
                state = 'stalled'
            elif states == {'fresh'}:
                state = 'ready'
            else:
                state = 'degraded'

        ready = state == 'ready'
        # Retain legacy status compatibility: a process that is alive but has a
        # temporarily impaired individual stream remains "healthy" in the payload
        # body, but Docker/K8s readiness probes key off the HTTP code — a degraded
        # bot must NOT report 200 or the orchestrator keeps routing to it.
        status = 'healthy' if state in ('ready', 'degraded') else state
        http_status = 200 if state == 'ready' else 503
        return {
            'status': status,
            'state': state,
            'phase': phase,
            'ready': ready,
            'idle_seconds': round(idle, 1),
            'ws_connected': ws_connected,
            'uptime_seconds': round(now - self._start_time, 1),
            'timeframes': timeframes,
        }, http_status

    async def _handle_health(self, request):
        """Readiness-aware health with per-timeframe stream freshness."""
        payload, status = self._health_snapshot()
        return web.json_response(payload, status=status)

    async def _handle_stats(self, request):
        """Live stats: symbols, strategy state, queues, and WebSocket pressure."""
        armed_long = sum(1 for s in self.bot.symbols.values() if s.ready_for_long)
        armed_short = sum(1 for s in self.bot.symbols.values() if s.ready_for_short)
        tg_queues = {
            'arm_queue': len(self.bot.tg_arm.retry_queue) + len(self.bot.tg_arm.retry_queue_high),
            'trigger_queue': len(self.bot.tg_trigger.retry_queue) + len(self.bot.tg_trigger.retry_queue_high),
        }
        websocket = self.bot.ws_manager.get_stats(reset_interval=False) if self.bot.ws_manager else {}
        return web.json_response(
            {
                'symbols_tracked': len(self.bot.symbols),
                'all_symbols': len(self.bot.all_symbols),
                'armed_long': armed_long,
                'armed_short': armed_short,
                'active_trades': len(self.bot.active_trades),
                'partial_retry_queue': len(self.bot._partial_retry),
                'pending_timestamp_saves': len(self.bot.pending_updates),
                'telegram_queues': tg_queues,
                'websocket': websocket,
            }
        )

    async def start(self):
        """Start the HTTP server in the background."""
        app = web.Application()
        app.router.add_get('/health', self._handle_health)
        app.router.add_get('/stats', self._handle_stats)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        logger.info(f"Health server started on http://{self.host}:{self.port} (/health, /stats)")

    async def stop(self):
        """Stop the HTTP server."""
        if self._runner:
            await self._runner.cleanup()
            logger.info("Health server stopped")
