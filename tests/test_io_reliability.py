"""Focused I/O reliability regression tests."""
import asyncio
import json
import os
import sys
from collections import deque
from types import SimpleNamespace

from config import TIMEFRAMES, WEBSOCKET_CONFIG

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _make_tg():
    from tg import TelegramBot
    tg = TelegramBot.__new__(TelegramBot)
    tg.token = 'TEST_TOKEN'
    tg.chat_id = '123'
    tg.enabled = True
    tg.rate_limit = 1000
    tg.max_retries = 3
    tg.retry_delay = 0
    tg.cooldown = 300
    tg.min_interval = 0
    tg.flood_until = 0
    tg.consecutive_errors = 0
    tg._session = None
    tg._send_lock = asyncio.Lock()
    tg.retry_queue_high = deque(maxlen=200)
    tg.retry_queue = deque(maxlen=800)
    tg._dropped_messages = 0
    tg._retry_worker_started = False
    tg._retry_lock = asyncio.Lock()
    tg._retry_task = None
    tg.last_send_time = 0
    return tg


@pytest.mark.asyncio
async def test_candle_timestamp_batch_is_monotonic(tmp_path):
    from bot.db import DatabaseManager

    db = DatabaseManager(str(tmp_path / 'state.db'))
    await db.connect()
    try:
        await db.save_candle_timestamps_batch([('BTC/USDT:USDT', '5m', 2000)])
        await db.save_candle_timestamps_batch([('BTC/USDT:USDT', '5m', 1000)])
        timestamps = await db.load_candle_timestamps()
        assert timestamps['5m']['BTC/USDT:USDT'] == 2000

        await db.save_candle_timestamps_batch([('BTC/USDT:USDT', '5m', 3000)])
        timestamps = await db.load_candle_timestamps()
        assert timestamps['5m']['BTC/USDT:USDT'] == 3000
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_health_uses_non_resetting_stats_and_connected_flags():
    from bot.server import HealthServer

    calls = []

    class StubWs:
        def get_stats(self, reset_interval=True):
            calls.append(reset_interval)
            return {
                '5m': {'connected': False, 'candle_closes_interval': 7},
                '15m': {'connected': True, 'candle_closes_interval': 3},
            }

    bot = SimpleNamespace(_last_candle_time=0, ws_manager=StubWs())
    server = HealthServer(bot)
    response = await server._handle_health(None)
    payload = json.loads(response.text)

    assert calls == [False]
    assert payload['ws_connected'] is True


def _fresh_ws_stats(now):
    return {
        timeframe: {
            'connected': True,
            'first_message_received': True,
            'last_activity_monotonic': now,
            'last_processed_candle_monotonic': now,
            'pending_callbacks': 0,
        }
        for timeframe in TIMEFRAMES
    }


@pytest.mark.asyncio
async def test_health_lifecycle_and_timeframe_readiness():
    from bot.server import HealthServer

    now = __import__('time').monotonic()

    class StubWs:
        def __init__(self):
            self.stats = _fresh_ws_stats(now)

        def get_stats(self, reset_interval=True):
            assert reset_interval is False
            return self.stats

    ws = StubWs()
    bot = SimpleNamespace(_last_candle_time=now, _health_phase='starting', ws_manager=ws)
    server = HealthServer(bot)

    response = await server._handle_health(None)
    assert response.status == 503
    assert json.loads(response.text)['state'] == 'starting'

    bot._health_phase = 'ready'
    response = await server._handle_health(None)
    payload = json.loads(response.text)
    assert response.status == 200
    assert payload['state'] == 'ready'
    assert payload['ready'] is True
    assert payload['timeframes']['4h']['state'] == 'fresh'

    ws.stats['5m']['connected'] = False
    response = await server._handle_health(None)
    payload = json.loads(response.text)
    assert response.status == 503  # degraded must fail readiness probes (Docker/K8s)
    assert payload['state'] == 'degraded'
    assert payload['timeframes']['5m']['state'] == 'disconnected'

    ws.stats['5m']['connected'] = True
    ws.stats['5m']['last_activity_monotonic'] = now - 1000
    ws.stats['5m']['last_processed_candle_monotonic'] = now - 1000
    response = await server._handle_health(None)
    payload = json.loads(response.text)
    assert response.status == 503
    assert payload['state'] == 'stalled'


@pytest.mark.asyncio
async def test_boundary_5m_waits_for_matching_higher_timeframe():
    from websocket_manager import WebSocketManager

    calls = []

    async def callback(symbol, timeframe, *args):
        calls.append((symbol, timeframe))

    manager = WebSocketManager(callback, {'BTCUSDT': 'BTC/USDT:USDT'})
    # 5m open at 10m closes at 15m; matching 15m candle opened at zero.
    five_task = asyncio.create_task(
        manager._dispatch_callback('BTC/USDT:USDT', '5m', 100.0, 600_000)
    )
    await asyncio.sleep(0)
    assert calls == []

    await manager._dispatch_callback('BTC/USDT:USDT', '15m', 100.0, 0)
    await five_task

    assert calls == [('BTC/USDT:USDT', '15m'), ('BTC/USDT:USDT', '5m')]


@pytest.mark.asyncio
async def test_hour_boundary_waits_for_15m_and_1h_callbacks():
    from websocket_manager import WebSocketManager

    calls = []

    async def callback(symbol, timeframe, *args):
        calls.append(timeframe)

    manager = WebSocketManager(callback)
    five_task = asyncio.create_task(manager._dispatch_callback('BTC', '5m', 100.0, 3_300_000))
    await asyncio.sleep(0)
    await manager._dispatch_callback('BTC', '15m', 100.0, 2_700_000)
    await asyncio.sleep(0)
    assert calls == ['15m']

    await manager._dispatch_callback('BTC', '1h', 100.0, 0)
    await five_task
    assert calls == ['15m', '1h', '5m']


@pytest.mark.asyncio
async def test_boundary_timeout_falls_back_once(monkeypatch):
    from websocket_manager import WebSocketManager

    monkeypatch.setitem(WEBSOCKET_CONFIG, 'boundary_callback_timeout_seconds', 0.01)
    calls = []

    async def callback(symbol, timeframe, *args):
        calls.append(timeframe)

    manager = WebSocketManager(callback)
    await manager._dispatch_callback('BTC', '5m', 100.0, 600_000)
    assert calls == ['5m']

    await manager._dispatch_callback('BTC', '15m', 100.0, 0)
    assert calls == ['5m', '15m']


def test_idle_poll_backoff_is_capped_and_resets_with_new_stream():
    from websocket_manager import TimeframeStream

    stream = TimeframeStream('5m', None, {})
    delay = WEBSOCKET_CONFIG['idle_poll_min_seconds']
    for _ in range(20):
        delay = stream._next_idle_delay(delay)
    assert delay == WEBSOCKET_CONFIG['idle_poll_max_seconds']
    assert WEBSOCKET_CONFIG['idle_poll_min_seconds'] < delay


@pytest.mark.asyncio
async def test_send_message_retries_400_once_without_reply_to():
    tg = _make_tg()
    calls = []

    async def _noop_worker():
        return None

    async def _send(text, parse_mode='HTML', reply_to_msg_id=None):
        calls.append(reply_to_msg_id)
        if reply_to_msg_id is not None:
            return None, 400
        return 123, 200

    tg._ensure_retry_worker = _noop_worker
    tg._do_send_single = _send

    result = await tg.send_message('hello', reply_to_msg_id=999)

    assert result == 123
    assert calls == [999, None]
    assert not tg.retry_queue
    assert not tg.retry_queue_high


@pytest.mark.asyncio
async def test_send_message_429_enqueues_immediately_same_priority():
    tg = _make_tg()

    async def _noop_worker():
        return None

    async def _send(text, parse_mode='HTML', reply_to_msg_id=None):
        return None, 429

    tg._ensure_retry_worker = _noop_worker
    tg._do_send_single = _send

    result = await tg.send_message('urgent', reply_to_msg_id=7, priority='high')

    assert result is None
    assert list(tg.retry_queue_high) == [('urgent', 'HTML', 7, 1)]
    assert not tg.retry_queue


@pytest.mark.asyncio
async def test_close_drains_high_then_normal_queues():
    tg = _make_tg()
    tg.retry_queue.append(('normal', 'HTML', None, 0))
    tg.retry_queue_high.append(('high', 'HTML', None, 0))
    sent = []

    async def _send(text, parse_mode='HTML', reply_to_msg_id=None):
        sent.append(text)
        return 1, 200

    tg._do_send_single = _send

    await tg.close(drain_timeout=1)

    assert sent == ['high', 'normal']
    assert not tg.retry_queue_high
    assert not tg.retry_queue


@pytest.mark.asyncio
async def test_failed_websocket_callback_clears_dedup_for_retry():
    from websocket_manager import TimeframeStream

    calls = 0

    async def callback(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError('boom')

    stream = TimeframeStream('5m', callback, {'BTCUSDT': 'BTC/USDT:USDT'})
    data = {'symbol': 'BTCUSDT'}
    kline = {'close_price': '100', 'kline_start_time': '12345', 'high_price': '101', 'low_price': '99'}

    await stream.handle_closed_candle(data, kline)
    await asyncio.gather(*list(stream._pending_tasks))
    assert ('BTC/USDT:USDT', '5m', 12345) not in stream._seen_candles

    await stream.handle_closed_candle(data, kline)
    await asyncio.gather(*list(stream._pending_tasks))

    assert calls == 2
    assert ('BTC/USDT:USDT', '5m', 12345) in stream._seen_candles


@pytest.mark.asyncio
async def test_websocket_backpressure_acquires_before_creating_task():
    from websocket_manager import TimeframeStream

    async def callback(*args):
        return None

    stream = TimeframeStream('5m', callback, {'BTCUSDT': 'BTC/USDT:USDT'})
    stream._callback_semaphore = asyncio.Semaphore(0)
    blocked = asyncio.create_task(stream.handle_closed_candle(
        {'symbol': 'BTCUSDT'},
        {'close_price': '100', 'kline_start_time': '12345'},
    ))
    await asyncio.sleep(0)

    assert not blocked.done()
    assert len(stream._pending_tasks) == 0

    stream._callback_semaphore.release()
    await blocked
    await asyncio.gather(*list(stream._pending_tasks))
    assert stream.callback_backpressure_events == 1


@pytest.mark.asyncio
async def test_stop_and_drain_cancels_backpressure_waiters():
    from websocket_manager import TimeframeStream

    stream = TimeframeStream('5m', lambda *args: None, {'BTCUSDT': 'BTC/USDT:USDT'})
    stream._callback_semaphore = asyncio.Semaphore(0)
    blocked = asyncio.create_task(stream.handle_closed_candle(
        {'symbol': 'BTCUSDT'},
        {'close_price': '100', 'kline_start_time': '12345'},
    ))
    await asyncio.sleep(0)
    assert blocked in stream._pending_acquires

    await stream.stop_and_drain(timeout=0.01)
    assert blocked.cancelled()
    assert not stream._pending_acquires
    assert not stream._pending_tasks


@pytest.mark.asyncio
async def test_callback_metrics_record_successful_processing_only():
    from websocket_manager import TimeframeStream

    async def callback(*args):
        return None

    stream = TimeframeStream('5m', callback, {'BTCUSDT': 'BTC/USDT:USDT'})
    await stream.handle_closed_candle(
        {'symbol': 'BTCUSDT'},
        {'close_price': '100', 'kline_start_time': '12345'},
    )
    await asyncio.gather(*list(stream._pending_tasks))

    assert stream.last_processed_candle_monotonic is not None
    assert stream.pending_callbacks_high_watermark == 1


@pytest.mark.asyncio
async def test_stop_and_drain_waits_for_pending_callbacks():
    from websocket_manager import TimeframeStream

    started = asyncio.Event()
    release = asyncio.Event()
    finished = False

    async def callback(*args):
        nonlocal finished
        started.set()
        await release.wait()
        finished = True

    stream = TimeframeStream('5m', callback, {'BTCUSDT': 'BTC/USDT:USDT'})
    await stream.handle_closed_candle(
        {'symbol': 'BTCUSDT'},
        {'close_price': '100', 'kline_start_time': '12345'},
    )
    await started.wait()
    drain_task = asyncio.create_task(stream.stop_and_drain(timeout=1))
    await asyncio.sleep(0)

    assert not drain_task.done()

    release.set()
    await drain_task

    assert finished is True
    assert not stream._pending_tasks
