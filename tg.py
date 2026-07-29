# ============================================
# TELEGRAM MODULE - With Backpressure & Retry
# ============================================

import asyncio
import aiohttp
import time
import logging
from collections import deque

from config import TELEGRAM_CONFIG, ALERT_CONFIG, TIMEFRAMES, TRADE_CONFIG, LOGIC_CONFIG

logger = logging.getLogger(__name__)


class _TokenRedactionFilter(logging.Filter):
    """BUG #13 FIX: redact the bot token from any log record so a token that
    leaks into a message, URL, or exception trace is never written to logs."""
    def __init__(self, token):
        super().__init__()
        self._token = token or ""

    def filter(self, record):
        if self._token:
            msg = record.getMessage()
            if self._token in msg:
                # GLMbug L6: don't clear record.args — that breaks structured
                # logging and %-formatting on the already-substituted message.
                # Instead, replace msg with the redacted text and empty args
                # only when args were already consumed by getMessage().
                record.msg = msg.replace(self._token, "<REDACTED>")
                record.args = ()
        return True


class TelegramBot:
    """Telegram alerts with exponential backoff, flood protection, and retry queue"""

    MAX_MSG_LENGTH = 4096
    # BUG #13 FIX: token is never stored in a URL attribute; URL built per-call.
    _API_URL_TEMPLATE = "https://api.telegram.org/bot{token}/{method}"
    # BUG #5 FIX: track redacted tokens so each unique token (ARM + TRIGGER bots)
    # gets its own filter. The previous single boolean flag only installed
    # redaction for the FIRST bot constructed, leaking the second bot's token.
    _redacted_tokens = set()

    @staticmethod
    def _split_message(text):
        """Split message into chunks under 4096 chars, respecting newline boundaries."""
        if len(text) <= TelegramBot.MAX_MSG_LENGTH:
            return [text]
        chunks = []
        while len(text) > TelegramBot.MAX_MSG_LENGTH:
            split_at = text.rfind('\n', 0, TelegramBot.MAX_MSG_LENGTH)
            if split_at == -1:
                split_at = TelegramBot.MAX_MSG_LENGTH
            chunks.append(text[:split_at])
            text = text[split_at:].lstrip('\n')
        if text:
            chunks.append(text)
        return chunks

    def __init__(self, token=None, chat_id=None):
        self.token = token if token else TELEGRAM_CONFIG['bot_token']
        # BUG #5 FIX: install redaction filter PER UNIQUE TOKEN. With separate
        # ARM/TRIGGER bots, each token needs its own filter — the old single-flag
        # gate redacted only the first constructed bot's token, leaking the second.
        if self.token and self.token not in TelegramBot._redacted_tokens:
            _filt = _TokenRedactionFilter(self.token)
            logger.addFilter(_filt)                          # tg.py module records
            for _h in logging.getLogger().handlers:          # all records reaching root handlers
                _h.addFilter(_filt)
            TelegramBot._redacted_tokens.add(self.token)
        self.chat_id = chat_id if chat_id else TELEGRAM_CONFIG['chat_id']
        self.enabled = TELEGRAM_CONFIG['enabled']
        self.rate_limit = TELEGRAM_CONFIG['rate_limit']
        self.max_retries = TELEGRAM_CONFIG['max_retries']
        self.retry_delay = TELEGRAM_CONFIG['retry_delay']
        self.cooldown = TELEGRAM_CONFIG['cooldown_after_flood']

        # Rate limiting
        self.last_send_time = 0
        self.min_interval = 1.0 / self.rate_limit

        # Flood protection
        self.flood_until = 0
        self.consecutive_errors = 0

        # BUG #13 FIX: token kept only in self.token; request URL built per-call from _API_URL_TEMPLATE (no base_url attribute).

        # Shared session (created lazily)
        self._session = None

        # FIX #10: Async lock to prevent rate-limit bypass by concurrent coroutines
        self._send_lock = asyncio.Lock()

        # FIX #11: Retry queue for messages dropped during flood cooldown
        # Tip 3.3: Two-priority queue — TRIGGER/SL-close jump ahead of ARM/heartbeat/report
        self.retry_queue_high = deque(maxlen=200)
        self.retry_queue = deque(maxlen=800)
        self._dropped_messages = 0
        # BUG #3 FIX: retry worker started lazily but guarded against
        # double-start by an instance flag + asyncio.Lock. send_message calls
        # _ensure_retry_worker() so the worker is running before any flood.
        self._retry_worker_started = False
        self._retry_lock = asyncio.Lock()
        self._retry_task = None

    def ensure_retry_worker(self):
        """BUG #3 FIX: public lazy-start for callers outside tg.py (e.g. main.py
        startup). Best-effort sync: schedules the worker only if a loop is
        already running and it isn't started. send_message guarantees start via
        the async _ensure_retry_worker(). Safe to call before the loop runs."""
        if self._retry_worker_started and self._retry_task is not None and not self._retry_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return  # no running loop yet; send_message will start it
        if self._retry_task is None or self._retry_task.done():
            self._retry_task = loop.create_task(self.start_retry_worker())
            self._retry_worker_started = True

    async def _ensure_retry_worker(self):
        """BUG #3 FIX: authoritative single-start, guarded by flag + asyncio.Lock.
        Called from send_message so the retry worker is running before the first
        flood queues anything."""
        if self._retry_worker_started and self._retry_task is not None and not self._retry_task.done():
            return
        async with self._retry_lock:
            if self._retry_worker_started and self._retry_task is not None and not self._retry_task.done():
                return
            self._retry_task = asyncio.create_task(self.start_retry_worker())
            self._retry_worker_started = True

    async def _get_session(self):
        """Get or create shared aiohttp session.

        Always use ThreadedResolver (OS DNS). If aiodns is installed, aiohttp
        defaults to AsyncResolver which on Windows often fails with
        "Could not contact DNS servers" even when system DNS works — same bug
        that broke Binance market load.
        """
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(
                resolver=aiohttp.ThreadedResolver(),
                limit=10,
                ttl_dns_cache=300,
            )
            self._session = aiohttp.ClientSession(
                connector=connector,
                timeout=aiohttp.ClientTimeout(total=10)
            )
        return self._session

    async def start_retry_worker(self):
        """Background task to drain retry_queue after flood cooldown lifts"""
        while True:
            try:
                await asyncio.sleep(10)  # Check every 10s

                # Only drain if cooldown has passed and queue has items
                if time.monotonic() < self.flood_until or (not self.retry_queue_high and not self.retry_queue):
                    continue

                # Tip 3.3: Drain high-priority queue first, then normal
                _consecutive_failures = 0
                while self.retry_queue_high or self.retry_queue:
                    if time.monotonic() < self.flood_until:
                        break

                    # Pop from high-priority if available, else normal.
                    # Track the SOURCE queue so failures re-queue to the SAME
                    # priority (old code referenced undefined `priority` var).
                    if self.retry_queue_high:
                        msg, parse_mode, reply_id, attempts = self.retry_queue_high.popleft()
                        _source_queue = self.retry_queue_high
                    else:
                        msg, parse_mode, reply_id, attempts = self.retry_queue.popleft()
                        _source_queue = self.retry_queue

                    # Send runs for BOTH branches (old indentation nested it
                    # under else, dropping high-priority messages silently).
                    async with self._send_lock:
                        result, status = await self._do_send_single(msg, parse_mode, reply_id)

                    if result is not None:
                        _consecutive_failures = 0
                        await asyncio.sleep(self.min_interval)
                        continue

                    # --- Failure: classify by HTTP status (BUG #2) ---
                    _consecutive_failures += 1
                    attempts += 1

                    # Drop poison messages after 5 attempts
                    if attempts > 5:
                        logger.error(f"[TG] Dropping message after {attempts} attempts (status={status}): {msg[:80]}")
                        await asyncio.sleep(self.min_interval)
                        continue

                    # HTTP 400 (permanent): strip reply_to once, then drop if it persists
                    if status == 400:
                        if reply_id is not None:
                            logger.warning(f"[TG] HTTP 400: stripping reply_to and re-queueing (attempt {attempts})")
                            _source_queue.appendleft((msg, parse_mode, None, attempts))
                        else:
                            logger.error(f"[TG] HTTP 400 (permanent, no reply_to to strip): dropping message: {msg[:80]}")
                        await asyncio.sleep(self.min_interval)
                        continue

                    # HTTP 429 (transient flood): re-queue and stop draining this cycle
                    if status == 429:
                        if len(_source_queue) < _source_queue.maxlen:
                            _source_queue.appendleft((msg, parse_mode, reply_id, attempts))
                        break

                    # Transient 5xx / timeout / exception: re-queue
                    if _consecutive_failures > 10:
                        logger.warning(f"[TG] Retry worker: {_consecutive_failures} consecutive failures, pausing until next cycle")
                        if len(_source_queue) < _source_queue.maxlen:
                            _source_queue.appendleft((msg, parse_mode, reply_id, attempts))
                        break
                    if len(_source_queue) < _source_queue.maxlen:
                        _source_queue.append((msg, parse_mode, reply_id, attempts))
                    else:
                        logger.error("[TG] Retry queue full, message dropped permanently")
                    await asyncio.sleep(self.min_interval)

            except asyncio.CancelledError:
                break
            except Exception as e:
                # BUG #17 FIX: WARNING + exc_info so operator sees real crashes.
                logger.warning(f"[TG] Retry worker error: {e}", exc_info=True)

    async def close(self, drain_timeout=30):
        """Close shared session and stop retry worker.
        GLMbug M3: accept drain_timeout so callers can bound shutdown time.
        aiohttp's connector may hang indefinitely waiting for pending TLS
        handshakes without a timeout."""
        # Drain retry queues before shutdown (bounded by drain_timeout). High
        # priority drains first so trigger/close alerts do not sit behind reports.
        queued_high = len(self.retry_queue_high)
        queued_normal = len(self.retry_queue)
        if queued_high or queued_normal:
            logger.info(
                f"[TG] Draining {queued_high} high-priority and {queued_normal} normal "
                "queued messages before shutdown..."
            )
            deadline = time.monotonic() + drain_timeout
            while (self.retry_queue_high or self.retry_queue) and time.monotonic() < deadline:
                if time.monotonic() < self.flood_until:
                    await asyncio.sleep(1)
                    continue
                if self.retry_queue_high:
                    msg, parse_mode, reply_id, _attempts = self.retry_queue_high.popleft()
                else:
                    msg, parse_mode, reply_id, _attempts = self.retry_queue.popleft()
                async with self._send_lock:
                    _result, _status = await self._do_send_single(msg, parse_mode, reply_id)
                await asyncio.sleep(self.min_interval)
            if self.retry_queue_high or self.retry_queue:
                logger.warning(
                    f"[TG] Drain timeout reached; {len(self.retry_queue_high)} high-priority "
                    f"and {len(self.retry_queue)} normal messages dropped"
                )

        if self._retry_task and not self._retry_task.done():
            self._retry_task.cancel()
            try:
                await self._retry_task
            except asyncio.CancelledError:
                pass

        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    async def send_message(self, text, parse_mode="HTML", reply_to_msg_id=None, priority='normal'):
        """Send message with retry and backpressure (thread-safe)
        Returns message_id (int) on success, None on failure or queued.
        BUG #7 FIX: Return None instead of False to avoid isinstance(False, int) == True in Python.
        Tip 3.3: priority='high' for TRIGGER/SL-close messages (jump ahead of ARM/heartbeat).
        """
        if not self.enabled:
            logger.debug(f"[TG DISABLED] {text[:50]}...")
            return None

        if not self.token or self.token == '':
            logger.warning("[TG] Bot token not configured!")
            return None

        # BUG #3 FIX: ensure the retry worker is running before we may need to queue.
        await self._ensure_retry_worker()

        # Auto-split long messages (Telegram 4096 char limit)
        # BUG #7 FIX: previous reply-chain logic broke on partial chunk failure.
        # If chunk N failed, chunk N+1 silently fell back to the original
        # reply_to_msg_id (or nothing), producing broken/orphan chains.
        # Now: track the LAST SUCCESSFUL message id; abort the whole batch on
        # first failure (callers can retry the full message). Also: returning
        # the first chunk's id (not the last) gives _close_trade etc. a stable
        # anchor that future replies can attach to.
        if len(text) > self.MAX_MSG_LENGTH:
            chunks = self._split_message(text)
            first_id = None
            prev_id = None
            for chunk in chunks:
                reply_id = reply_to_msg_id if prev_id is None else prev_id
                # Preserve priority so multi-chunk TRIGGER/SL messages stay high-pri.
                sent_id = await self.send_message(chunk, parse_mode, reply_id, priority=priority)
                if sent_id is None:
                    # Any failed chunk breaks the chain — bail out so caller
                    # sees a clean failure rather than an orphan partial post.
                    return None
                if first_id is None:
                    first_id = sent_id
                prev_id = sent_id
            return first_id

        # Queue during flood cooldown (no lock needed for this check).
        # Tip 3.3: honour priority so TRIGGER/SL-close jump ahead of ARM/heartbeat.
        def _enqueue_for_retry(msg_text, pmode, rid, attempts=0):
            target = self.retry_queue_high if priority == 'high' else self.retry_queue
            if len(target) >= target.maxlen:
                self._dropped_messages += 1
                if self._dropped_messages % 10 == 1:
                    logger.warning(
                        f"[TG] Retry queue full! Dropped {self._dropped_messages} messages so far"
                    )
                return False
            target.append((msg_text, pmode, rid, attempts))
            return True

        now = time.monotonic()
        if now < self.flood_until:
            remaining = self.flood_until - now
            _enqueue_for_retry(text, parse_mode, reply_to_msg_id, 0)
            qlen = len(self.retry_queue_high) + len(self.retry_queue)
            logger.warning(
                f"[TG] Flood cooldown: {remaining:.0f}s remaining, queuing message "
                f"(priority={priority}, queue: {qlen})"
            )
            return None

        # BUG FIX: Lock per attempt, not per retry cycle.
        # Lock is released between retry attempts so retry worker can drain queue.
        current_reply_id = reply_to_msg_id
        stripped_reply = False
        original_reply_id = reply_to_msg_id
        for attempt in range(self.max_retries):
            async with self._send_lock:
                # Re-check flood after acquiring lock (another coroutine may have set it)
                if time.monotonic() < self.flood_until:
                    _enqueue_for_retry(text, parse_mode, current_reply_id, attempt)
                    return None
                # Rate limiting
                elapsed = time.monotonic() - self.last_send_time
                if elapsed < self.min_interval:
                    await asyncio.sleep(self.min_interval - elapsed)
                result, status = await self._do_send_single(text, parse_mode, current_reply_id)
            # Lock released here — retry worker can process queued messages

            if result is not None:
                return result
            if status == 400 and current_reply_id is not None and not stripped_reply:
                logger.warning("[TG] HTTP 400: retrying once without reply_to")
                current_reply_id = None
                stripped_reply = True
                continue
            if status == 429:
                _enqueue_for_retry(text, parse_mode, original_reply_id, attempt + 1)
                return None
            # Backoff between retries (outside lock)
            if attempt < self.max_retries - 1:
                wait = self.retry_delay * (2 ** attempt)
                await asyncio.sleep(min(wait, 60))

        # All retries exhausted — queue for background retry instead of dropping
        _enqueue_for_retry(text, parse_mode, original_reply_id, self.max_retries)
        logger.warning(f"[TG] All {self.max_retries} retries failed, queued for background retry: {text[:60]}")
        return None


    async def _do_send_single(self, text, parse_mode="HTML", reply_to_msg_id=None):
        """Single HTTP send attempt (no retries). Caller must hold _send_lock.
        BUG #2 FIX: returns (message_id, status) — message_id is int on success
        else None; status is the HTTP status int (or None on timeout/exception)
        so callers can classify permanent (400) vs transient (429/5xx) failures.
        On 429: sets flood_until, does NOT re-queue (caller's responsibility).
        BUG #13 FIX: URL built per-call from _API_URL_TEMPLATE (no base_url attr)."""
        status = None
        try:
            session = await self._get_session()
            url = self._API_URL_TEMPLATE.format(token=self.token, method='sendMessage')
            payload = {
                'chat_id': self.chat_id,
                'text': text,
                'parse_mode': parse_mode
            }
            if reply_to_msg_id is not None:
                payload['reply_to_message_id'] = reply_to_msg_id

            async with session.post(url, json=payload) as resp:
                self.last_send_time = time.monotonic()
                status = resp.status

                if resp.status == 200:
                    self.consecutive_errors = 0
                    data = await resp.json()
                    return data.get('result', {}).get('message_id'), 200

                data = await resp.json()

                # Flood control (429)
                if resp.status == 429:
                    retry_after = data.get('parameters', {}).get('retry_after', 30)
                    logger.warning(f"[TG] Flood limit! Cooldown for {retry_after}s")
                    self.flood_until = time.monotonic() + retry_after + 5  # Small buffer
                    return None, 429

                # Other errors (incl. 400 permanent)
                logger.error(f"[TG] Error {resp.status}: {data.get('description', 'Unknown')}")
                self.consecutive_errors += 1

                if self.consecutive_errors >= 5:
                    logger.error("[TG] Too many errors - pausing for 5 minutes")
                    self.flood_until = time.monotonic() + 300

                return None, resp.status

        except asyncio.TimeoutError:
            logger.warning("[TG] Timeout")
        except Exception as e:
            logger.error(f"[TG] Error: {e}", exc_info=True)

        return None, status

    # ==========================================
    # ALERT FORMATTING
    # ==========================================

    def format_armed_long(self, symbol, avg_rsi, rsi_values):
        if not ALERT_CONFIG['armed_long']:
            return None

        msg = "🟢 <b>ARMED FOR LONG</b>\n"
        msg += "━━━━━━━━━━━━━━━━━\n"
        msg += f"📊 <b>{symbol}</b>\n"
        msg += f"📈 Avg RSI: <b>{avg_rsi:.2f}</b>\n"

        if ALERT_CONFIG['show_rsi_values']:
            msg += "\n⏱️ RSI by Timeframe:\n"
            for tf in TIMEFRAMES:
                val = rsi_values.get(tf)
                if val is not None:
                    msg += f"  • {tf}: {val:.2f}\n"

        msg += f"\n⚠️ Waiting for trigger (all RSI ≥ {LOGIC_CONFIG['trigger_oversold']:.0f})"
        return msg

    def format_armed_short(self, symbol, avg_rsi, rsi_values):
        if not ALERT_CONFIG['armed_short']:
            return None

        msg = "🔴 <b>ARMED FOR SHORT</b>\n"
        msg += "━━━━━━━━━━━━━━━━━\n"
        msg += f"📊 <b>{symbol}</b>\n"
        msg += f"📉 Avg RSI: <b>{avg_rsi:.2f}</b>\n"

        if ALERT_CONFIG['show_rsi_values']:
            msg += "\n⏱️ RSI by Timeframe:\n"
            for tf in TIMEFRAMES:
                val = rsi_values.get(tf)
                if val is not None:
                    msg += f"  • {tf}: {val:.2f}\n"

        msg += f"\n⚠️ Waiting for trigger (all RSI ≤ {LOGIC_CONFIG['trigger_overbought']:.0f})"
        return msg

    def format_trigger_long(self, symbol, avg_rsi, rsi_values, close_price, entry_price=None):
        if not ALERT_CONFIG['trigger_long']:
            return None

        entry = entry_price if entry_price is not None else close_price
        sl_pct = TRADE_CONFIG['stoploss_pct'] / 100
        stoploss = entry * (1 - sl_pct)

        msg = "🚀 <b>LONG TRIGGERED!</b>\n"
        msg += "━━━━━━━━━━━━━━━━━\n"
        msg += f"📊 <b>{symbol}</b>\n"
        msg += f"💰 Entry: <b>{entry:.8f}</b>\n"
        msg += f"🛑 Stoploss: <b>{stoploss:.8f}</b> (-{TRADE_CONFIG['stoploss_pct']}%)\n"
        msg += f"📈 Avg RSI: <b>{avg_rsi:.2f}</b>\n"

        if ALERT_CONFIG['show_rsi_values']:
            msg += "\n⏱️ RSI by Timeframe:\n"
            for tf in TIMEFRAMES:
                val = rsi_values.get(tf)
                if val is not None:
                    msg += f"  • {tf}: {val:.2f} ✅\n"

        msg += f"\n🎯 All RSI ≥ {LOGIC_CONFIG['trigger_oversold']:.0f} - Entry signal!"
        return msg

    def format_trigger_short(self, symbol, avg_rsi, rsi_values, close_price, entry_price=None):
        if not ALERT_CONFIG['trigger_short']:
            return None

        entry = entry_price if entry_price is not None else close_price
        sl_pct = TRADE_CONFIG['stoploss_pct'] / 100
        stoploss = entry * (1 + sl_pct)

        msg = "💀 <b>SHORT TRIGGERED!</b>\n"
        msg += "━━━━━━━━━━━━━━━━━\n"
        msg += f"📊 <b>{symbol}</b>\n"
        msg += f"💰 Entry: <b>{entry:.8f}</b>\n"
        msg += f"🛑 Stoploss: <b>{stoploss:.8f}</b> (+{TRADE_CONFIG['stoploss_pct']}%)\n"
        msg += f"📉 Avg RSI: <b>{avg_rsi:.2f}</b>\n"

        if ALERT_CONFIG['show_rsi_values']:
            msg += "\n⏱️ RSI by Timeframe:\n"
            for tf in TIMEFRAMES:
                val = rsi_values.get(tf)
                if val is not None:
                    msg += f"  • {tf}: {val:.2f} ✅\n"

        msg += f"\n🎯 All RSI ≤ {LOGIC_CONFIG['trigger_overbought']:.0f} - Entry signal!"
        return msg

    # ==========================================
    # ALERT SENDING
    # ==========================================

    async def alert_armed_long(self, symbol, avg_rsi, rsi_values):
        msg = self.format_armed_long(symbol, avg_rsi, rsi_values)
        if msg:
            await self.send_message(msg)

    async def alert_armed_short(self, symbol, avg_rsi, rsi_values):
        msg = self.format_armed_short(symbol, avg_rsi, rsi_values)
        if msg:
            await self.send_message(msg)

    async def alert_trigger_long(self, symbol, avg_rsi, rsi_values, close_price, entry_price=None):
        """Send trigger alert and return message_id for reply linking"""
        msg = self.format_trigger_long(symbol, avg_rsi, rsi_values, close_price, entry_price)
        if msg:
            return await self.send_message(msg, priority='high')
        return None

    async def alert_trigger_short(self, symbol, avg_rsi, rsi_values, close_price, entry_price=None):
        """Send trigger alert and return message_id for reply linking"""
        msg = self.format_trigger_short(symbol, avg_rsi, rsi_values, close_price, entry_price)
        if msg:
            return await self.send_message(msg, priority='high')
        return None


# ==========================================
# TEST
# ==========================================
async def test_telegram():
    """Quick test"""
    tg = TelegramBot()
    try:
        result = await tg.send_message("🤖 RSI Bot Test Message!")
        print(f"Test result: {'✅ Success' if result else '❌ Failed'}")
    finally:
        await tg.close()

if __name__ == "__main__":
    asyncio.run(test_telegram())
