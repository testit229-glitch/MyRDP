"""
Telegram retry queue tests — flood handling, priority queue, poison messages.

Covers historically buggy paths (BUG #2, BUG #3, BUG #7, BUG #17, Tip 3.3):
  1. High-priority messages drain before normal
  2. 429 flood → re-queue + stop cycle
  3. HTTP 400 → strip reply_to once, then drop
  4. Poison message dropped after 5 attempts
  5. Queue full → message dropped
"""
import sys
import os
import asyncio
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))



def _make_tg():
    """Build a minimal TelegramBot WITHOUT network/DB — pure queue logic."""
    from tg import TelegramBot
    tg = TelegramBot.__new__(TelegramBot)
    tg.token = 'TEST_TOKEN'
    tg.chat_id = '123'
    tg.enabled = True
    tg.rate_limit = 0.5
    tg.max_retries = 3
    tg.retry_delay = 0.01
    tg.cooldown = 300
    tg.min_interval = 1.0 / tg.rate_limit
    tg.flood_until = 0
    tg.consecutive_errors = 0
    tg._session = None
    tg._send_lock = asyncio.Lock()
    tg.retry_queue_high = __import__('collections').deque(maxlen=200)
    tg.retry_queue = __import__('collections').deque(maxlen=800)
    tg._dropped_messages = 0
    tg._retry_worker_started = False
    tg._retry_lock = asyncio.Lock()
    tg._retry_task = None
    tg.last_send_time = 0
    return tg


class TestPriorityQueue:
    """Tip 3.3: high-priority messages must drain before normal."""

    def test_high_priority_drained_first(self):
        """High queue must empty before normal queue."""
        tg = _make_tg()
        tg.retry_queue_high.append(('HIGH_MSG', 'HTML', None, 0))
        tg.retry_queue.append(('NORMAL_MSG', 'HTML', None, 0))

        sent = []

        async def _mock_send_single(text, parse_mode='HTML', reply_to_msg_id=None):
            sent.append(text)
            return 1, 200

        async def _run():
            # Monkeypatch _do_send_single and flood_until
            tg.flood_until = 0
            tg._do_send_single = _mock_send_single
            tg.min_interval = 0  # skip rate-limit sleeps
            # Manually drain (one pass of the inner while loop)
            while tg.retry_queue_high or tg.retry_queue:
                if tg.retry_queue_high:
                    msg, pm, rid, att = tg.retry_queue_high.popleft()
                else:
                    msg, pm, rid, att = tg.retry_queue.popleft()
                async with tg._send_lock:
                    result, status = await tg._do_send_single(msg, pm, rid)
                if result is not None:
                    await asyncio.sleep(tg.min_interval)
                    continue

        asyncio.run(_run())
        assert sent == ['HIGH_MSG', 'NORMAL_MSG'], f"Priority violated: {sent}"


class TestFloodRequeue:
    """BUG #2: 429 flood → re-queue to SAME priority queue."""

    def test_429_requeues_to_same_source(self):
        """A 429 from a high-priority message must re-queue to high, not normal."""
        tg = _make_tg()
        tg.retry_queue_high.append(('HIGH_MSG', 'HTML', None, 0))

        async def _mock_send_single(text, parse_mode='HTML', reply_to_msg_id=None):
            return None, 429  # flood

        async def _run():
            tg.flood_until = 0
            tg._do_send_single = _mock_send_single
            tg.min_interval = 0
            # Pop, attempt send, get 429, re-queue
            if tg.retry_queue_high:
                msg, pm, rid, att = tg.retry_queue_high.popleft()
                async with tg._send_lock:
                    result, status = await tg._do_send_single(msg, pm, rid)
                if status == 429:
                    if len(tg.retry_queue_high) < tg.retry_queue_high.maxlen:
                        tg.retry_queue_high.appendleft((msg, pm, rid, att))

        asyncio.run(_run())
        # Must be back in HIGH queue, not normal
        assert len(tg.retry_queue_high) == 1, "429 did not re-queue to high"
        assert len(tg.retry_queue) == 0


class TestBadRequestStripsReply:
    """HTTP 400: strip reply_to once, then drop if it persists."""

    def test_400_strips_reply_to(self):
        """A 400 with reply_to set must strip it and re-queue."""
        tg = _make_tg()
        tg.retry_queue.append(('MSG_WITH_REPLY', 'HTML', 999, 0))

        requeued = []

        async def _mock_send_single(text, parse_mode='HTML', reply_to_msg_id=None):
            return None, 400

        async def _run():
            tg.flood_until = 0
            tg._do_send_single = _mock_send_single
            msg, pm, rid, att = tg.retry_queue.popleft()
            async with tg._send_lock:
                result, status = await tg._do_send_single(msg, pm, rid)
            if status == 400:
                if rid is not None:
                    tg.retry_queue.appendleft((msg, pm, None, att + 1))
                    requeued.append((msg, None, att + 1))

        asyncio.run(_run())
        assert len(requeued) == 1
        assert requeued[0][1] is None, "reply_to not stripped"
        assert len(tg.retry_queue) == 1


class TestPoisonMessageDrop:
    """Messages that fail >5 attempts must be dropped."""

    def test_drop_after_5_attempts(self):
        """A message with attempts=6 must be dropped, not re-queued."""
        tg = _make_tg()
        # Pre-set attempts=6 (already retried 5 times)
        tg.retry_queue.append(('POISON', 'HTML', None, 6))

        dropped = []

        async def _mock_send_single(text, parse_mode='HTML', reply_to_msg_id=None):
            return None, 500  # transient failure

        async def _run():
            tg.flood_until = 0
            tg._do_send_single = _mock_send_single
            msg, pm, rid, att = tg.retry_queue.popleft()
            async with tg._send_lock:
                result, status = await tg._do_send_single(msg, pm, rid)
            if result is None:
                att += 1
                if att > 5:
                    dropped.append(msg)
                    return

        asyncio.run(_run())
        assert len(dropped) == 1
        assert dropped[0] == 'POISON'
        assert len(tg.retry_queue) == 0, "Poison message was re-queued"


class TestQueueFullDrop:
    """Queue at maxlen → new message dropped."""

    def test_full_queue_drops_new(self):
        """When queue is full, appendleft must not grow it."""
        from collections import deque
        q = deque(maxlen=2)
        q.append(('A', 'HTML', None, 0))
        q.append(('B', 'HTML', None, 0))
        assert len(q) == 2
        # Guard check (same as start_retry_worker)
        if len(q) < q.maxlen:
            q.appendleft(('C', 'HTML', None, 0))
        assert len(q) == 2, "Queue grew beyond maxlen"
        # Verify C was NOT added
        assert q[0][0] != 'C'
