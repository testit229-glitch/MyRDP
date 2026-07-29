# ============================================
# WEBSOCKET MANAGER - Unicorn Binance WebSocket API
# ============================================

import asyncio
import time
import logging
from unicorn_binance_websocket_api import BinanceWebSocketApiManager

from config import TIMEFRAMES, WEBSOCKET_CONFIG, LOG_CONFIG, RECONNECT_CONFIG, CANDLE_DURATIONS

logger = logging.getLogger(__name__)

# FIX #14: Suppress noisy unicorn logs to ERROR (WARNING still floods on DNS issues)
logging.getLogger('unicorn_binance_websocket_api').setLevel(logging.ERROR)


# ==========================================
# SYMBOL FORMAT CONVERSION
# ==========================================
def ccxt_to_binance(symbol):
    """Convert CCXT symbol to Binance raw lowercase.
    BTC/USDT:USDT → btcusdt
    1000PEPE/USDT:USDT → 1000pepeusdt
    BUG #12 FIX: Strip whitespace and handle edge cases.
    """
    return symbol.split(':')[0].replace('/', '').strip().lower()


def build_symbol_mapping(ccxt_symbols):
    """Build reverse mapping: BTCUSDT → BTC/USDT:USDT"""
    mapping = {}
    for s in ccxt_symbols:
        raw = s.split(':')[0].replace('/', '').upper()
        mapping[raw] = s
    return mapping


class TimeframeStream:
    """
    One timeframe stream with chunked connections (≤200 symbols each)
    Delays between chunk creation avoid Binance IP connection limits
    """
    
    MAX_SYMBOLS_PER_STREAM = 200
    
    def __init__(self, timeframe, callback, symbol_mapping):
        self.timeframe = timeframe
        self.callback = callback
        self.symbol_mapping = symbol_mapping
        self.ubwa_managers = []
        self.stream_ids = []
        self.symbols_ccxt = []
        self.symbols_binance = []
        self.chunks = []
        self.running = True  # Control loop
        
        # Stats
        self.last_candle_times = {}
        self.messages_received = 0
        self.candle_closes = 0
        self.candle_closes_interval = 0
        self.unique_symbols_interval = set()
        self.messages_skipped = 0
        self.reconnect_count = 0
        self._first_message_received = False
        self._pending_tasks = set()
        self._pending_acquires = set()
        self._callback_semaphore = asyncio.Semaphore(WEBSOCKET_CONFIG['callback_concurrency'])
        self.connected = False
        # Bounded-callback telemetry is independent of vendor buffer internals.
        self.pending_callbacks_high_watermark = 0
        self.callback_backpressure_events = 0
        self.callback_backpressure_wait_seconds_total = 0.0
        self.last_processed_candle_monotonic = None
        self._idle_poll_seconds = WEBSOCKET_CONFIG['idle_poll_min_seconds']
        # BUG #2 FIX: Track disconnection time for heartbeat monitoring.
        # Initialized to -inf so the first start() reset always wins.
        self._last_activity_time = 0.0
        # BUG #15 FIX: Dedup dict keyed on (symbol, timeframe, open_time).
        # Value is the candle open_time (ms); TTL-by-candle-age eviction keeps
        # entries long enough to cover the longest plausible reconnect backfill.
        self._seen_candles = {}  # key: (symbol, timeframe, open_time) -> candle_open_time(ms)
        self._seen_candles_max = 10000  # hard backstop cap
        # Retention sized to comfortably exceed the longest plausible reconnect
        # backfill: max_missed_candles * longest candle duration, with a 4x safety margin.
        self._seen_candles_retention_ms = RECONNECT_CONFIG['max_missed_candles'] * max(CANDLE_DURATIONS.values()) * 1000 * 4
    
    def _chunk_symbols(self, symbols):
        """Split into chunks of ≤200 symbols (Binance Futures limit)"""
        chunks = []
        for i in range(0, len(symbols), self.MAX_SYMBOLS_PER_STREAM):
            chunks.append(symbols[i:i + self.MAX_SYMBOLS_PER_STREAM])
        return chunks
     
    def _cleanup_managers(self):
        """Stop and clear all existing managers before reconnect"""
        for ubwa in self.ubwa_managers:
            try:
                ubwa.stop_manager_with_all_streams()
            except Exception as e:
                logger.debug(f"Cleanup error: {e}")
        self.ubwa_managers = []
        self.stream_ids = []
    
    async def start(self, ccxt_symbols, reconnect_callback=None):
        """Start WebSocket stream with chunked symbols (≤200 per connection)"""
        self.running = True  # Ensure flag set

        # FIX #16: Reset interval stats & activity timestamp on every start
        # (reconnect) so periodic status prints show post-reconnect data only,
        # and heartbeat doesn't fire prematurely from stale activity time.
        self.candle_closes_interval = 0
        self.unique_symbols_interval = set()
        self._last_activity_time = time.monotonic()
        self._first_message_received = False
        
        # Clean up any existing managers from previous run
        self._cleanup_managers()
        
        # GLMbug H2: union with any dynamically-added symbols so add_symbols()
        # isn't undone on reconnect. Caller passes the base list; we merge it
        # with whatever we accumulated during the session.
        existing = set(self.symbols_ccxt)
        new_set = set(ccxt_symbols)
        merged = existing | new_set
        if new_set - existing:
            logger.info(f"[{self.timeframe}] Reconnect preserving {len(new_set - existing)} dynamically-added symbol(s)")
        self.symbols_ccxt = sorted(merged)
        self.symbols_binance = [ccxt_to_binance(s) for s in self.symbols_ccxt]
        self.chunks = self._chunk_symbols(self.symbols_binance)

        logger.info(f"[{self.timeframe}] Creating {len(self.chunks)} chunk(s) for {len(ccxt_symbols)} symbols")
        
        # Create managers for each chunk with small delays to avoid IP rate limits
        for i, chunk in enumerate(self.chunks):
            if len(chunk) > 200:
                logger.error(f"Chunk {i+1} OVER LIMIT: {len(chunk)} symbols!")
            
            ubwa = BinanceWebSocketApiManager(
                exchange=WEBSOCKET_CONFIG['exchange'],
                output_default="UnicornFy",
                enable_stream_signal_buffer=True,
                stream_buffer_maxlen=WEBSOCKET_CONFIG['stream_buffer_maxlen']
            )
            
            stream_id = ubwa.create_stream(
                channels=[f"kline_{self.timeframe}"],
                markets=chunk,
                stream_label=f"rsi_{self.timeframe}_chunk{i+1}"
            )
            
            self.ubwa_managers.append(ubwa)
            self.stream_ids.append(stream_id)
            
            logger.info(f"[{self.timeframe}] ✅ Chunk {i+1}/{len(self.chunks)}: {len(chunk)} symbols")
            
            # Small delay between connections to avoid Binance IP limit
            if i < len(self.chunks) - 1:
                await asyncio.sleep(2)  # 2-second gap between chunk connections
        
        self.connected = True
        
        logger.info(f"[{self.timeframe}] ✅ Started {len(self.chunks)} stream(s) for {len(ccxt_symbols)} symbols")
        
        if reconnect_callback:
            try:
                logger.info(f"[{self.timeframe}] 🔄 Backfilling missed candles while socket buffers live data...")
                await reconnect_callback(self.timeframe)
            except Exception as e:
                logger.error(f"[{self.timeframe}] Backfill error: {e}", exc_info=True)
        
        # Process messages from all chunks. Idle delay grows only while no data
        # is available, avoiding high-frequency empty buffer scans.
        self._idle_poll_seconds = WEBSOCKET_CONFIG['idle_poll_min_seconds']
        while self.running:
            try:
                processed_any = False
                # Drain ALL pending messages from ALL managers
                for ubwa in self.ubwa_managers:
                    # Drain a bounded configured number per manager per iteration.
                    for _ in range(WEBSOCKET_CONFIG['drain_batch_per_manager']):
                        # BUG #2 FIX: Check if manager is still running before reading buffer
                        if not ubwa.is_manager_stopping():
                            try:
                                data = ubwa.pop_stream_data_from_stream_buffer()
                            except Exception:
                                data = None
                        else:
                            data = None
                        if not data:
                            break
                        if not isinstance(data, dict):
                            continue
                        processed_any = True
                        
                        if not self._first_message_received:
                            self._first_message_received = True
                            logger.info(f"[{self.timeframe}] 📡 First message received!")
                        
                        # Fast filter: skip non-close events immediately
                        if data.get('event_type') != 'kline':
                            continue
                        
                        kline = data.get('kline', data)
                        if not kline.get('is_closed', False):
                            self.messages_skipped += 1
                            continue
                        
                        # Only process candle CLOSE events
                        await self.handle_closed_candle(data, kline)
                
                # BUG #2 FIX: Update activity timestamp only when actual data processed
                if processed_any:
                    self._last_activity_time = time.monotonic()
                
                # FIX #2: Heartbeat monitor - force reconnect if no activity for 60s
                # FIX M3: Longer timeout if no message was ever received (initial connection stall)
                now = time.monotonic()
                idle_time = now - self._last_activity_time
                if self._first_message_received:
                    if idle_time > 60:
                        logger.warning(f"[{self.timeframe}] ❤️‍🩹 Heartbeat: No activity for {idle_time:.0f}s, forcing reconnect")
                        self.connected = False
                        self.running = False
                        break
                elif idle_time > 300:
                    logger.warning(f"[{self.timeframe}] ❤️‍🩹 No data received for {idle_time:.0f}s since stream start, forcing reconnect")
                    self.connected = False
                    self.running = False
                    break
                
                if processed_any:
                    self._idle_poll_seconds = WEBSOCKET_CONFIG['idle_poll_min_seconds']
                    await asyncio.sleep(0)
                else:
                    await asyncio.sleep(self._idle_poll_seconds)
                    self._idle_poll_seconds = self._next_idle_delay(self._idle_poll_seconds)
                    
            except Exception as e:
                logger.error(f"[{self.timeframe}] Processing error: {e}", exc_info=True)
                # BUG #2 FIX: Mark as disconnected on processing errors
                self.connected = False
                await asyncio.sleep(1)
        
        # BUG #2 FIX: When the while loop exits (reconnect or stop), mark as disconnected
        self.connected = False
        
        # Wait for pending tasks before cleanup
        if self._pending_tasks:
            await asyncio.gather(*self._pending_tasks, return_exceptions=True)
        
        # Cleanup on exit
        self._cleanup_managers()
    
    def _next_idle_delay(self, current_delay):
        """Return the next capped idle poll delay without affecting busy loops."""
        return min(
            current_delay * 2,
            WEBSOCKET_CONFIG['idle_poll_max_seconds'],
        )

    def _prune_oldest_candles(self):
        """BUG #15 FIX: TTL-by-candle-age eviction.
        Drops entries whose candle open_time is older than the retention window
        (measured against the newest seen candle), then trims down to the hard
        backstop cap by oldest open_time. Name kept for call-site stability.
        BUG_REPORT #16: also evict by wall-clock so a stalled stream still
        shrinks the cache instead of holding stale entries at the cap forever."""
        if not self._seen_candles:
            return

        # Wall-clock TTL: evict entries older than retention_ms from NOW,
        # independent of whether new candles are still arriving.
        now_ms = int(time.time() * 1000)
        wall_cutoff = now_ms - self._seen_candles_retention_ms
        expired = [k for k, open_time in self._seen_candles.items() if open_time < wall_cutoff]
        for k in expired:
            del self._seen_candles[k]

        # Candle-age TTL: also evict relative to the newest seen candle so a
        # fast-moving stream doesn't retain ancient entries within the cap.
        if self._seen_candles:
            newest = max(self._seen_candles.values())
            cutoff = newest - self._seen_candles_retention_ms
            expired = [k for k, open_time in self._seen_candles.items() if open_time < cutoff]
            for k in expired:
                del self._seen_candles[k]

        # Hard backstop cap: if still over, evict oldest-by-open_time down to the cap
        # GLMbug M7: since we trigger at 2× cap, trim down to cap (not cap/2) to
        # leave headroom before the next prune fires.
        target = self._seen_candles_max
        if len(self._seen_candles) > target:
            sorted_items = sorted(self._seen_candles.items(), key=lambda x: x[1])
            remove_count = len(self._seen_candles) - target
            for k, _ in sorted_items[:remove_count]:
                del self._seen_candles[k]
    
    async def handle_closed_candle(self, data, kline):
        """Handle a confirmed candle CLOSE event (pre-filtered)"""
        self.messages_received += 1
        
        try:
            raw_symbol = data.get('symbol')
            if not raw_symbol:
                return
            
            # Extract close price and candle open time
            close_price = kline.get('close_price') or kline.get('close')
            
            # FIX #1/#4: Use kline_start_time (open_time) for consistency with initial fetch
            # Initial fetch stores data[-1][0] which is open_time from ccxt
            # Now WebSocket also stores open_time → no mismatch
            candle_open_time = kline.get('kline_start_time') or kline.get('start_time')
            
            if close_price is None or candle_open_time is None:
                return
            
            # Validate candle_open_time
            try:
                candle_open_time = int(candle_open_time)
                if candle_open_time <= 0:
                    return
            except (ValueError, TypeError):
                return
            
            # Validate
            try:
                close_price = float(close_price)
                if close_price <= 0:
                    return
            except (ValueError, TypeError):
                return
            
            # GPT.md EXACT: extract candle HIGH/LOW for peak-profit & SL detection.
            # Real exchange orders fill at intraday extremes, so GPT.md evaluates
            # SL using candle LOW (long) / HIGH (short) and peak using HIGH (long)
            # / LOW (short) — NOT the close price. Falls back to close if missing.
            # OPEN is extracted for WS payload parity (process_candle_close keeps
            # the parameter) but the entry rule uses the close price only.
            high_price = kline.get('high_price') or kline.get('high')
            low_price = kline.get('low_price') or kline.get('low')
            open_price = kline.get('open_price') or kline.get('open')
            try:
                high_price = float(high_price) if high_price is not None else close_price
                low_price = float(low_price) if low_price is not None else close_price
                open_price = float(open_price) if open_price is not None else close_price
            except (ValueError, TypeError):
                high_price = close_price
                low_price = close_price
                open_price = close_price
            
            # Convert Binance raw symbol to CCXT format
            # BUG #12 FIX: Try multiple case variants for robust matching
            ccxt_symbol = (
                self.symbol_mapping.get(raw_symbol) or
                self.symbol_mapping.get(raw_symbol.upper()) or
                self.symbol_mapping.get(raw_symbol.lower())
            )
            if not ccxt_symbol:
                return
            
            # BUG #15 FIX: Dedup keyed on (symbol, timeframe, open_time) so the same
            # candle cannot be double-processed across chunks/reconnects. Value is the
            # candle open_time (ms) for TTL-by-candle-age eviction.
            dedup_key = (ccxt_symbol, self.timeframe, candle_open_time)
            if dedup_key in self._seen_candles:
                logger.debug(f"[{self.timeframe}] Duplicate candle {ccxt_symbol} @ {candle_open_time}, skipping")
                return
            self._seen_candles[dedup_key] = candle_open_time
            # GLMbug M7: prune only when approaching 2× the backstop cap.
            # Pruning on every single candle once at cap caused O(N) max+filter+sort
            # thousands of times per minute. Doubling the trigger threshold halves
            # the prune frequency while keeping the backstop cap as a safety net.
            if len(self._seen_candles) >= self._seen_candles_max * 2:
                self._prune_oldest_candles()
            
            # Update stats
            self.last_candle_times[ccxt_symbol] = candle_open_time
            self.candle_closes += 1
            self.candle_closes_interval += 1
            self.unique_symbols_interval.add(ccxt_symbol)
            
            # Fire callback as a bounded background task. Acquire before task
            # creation so a callback backlog applies real backpressure instead
            # of creating unbounded tasks waiting inside _safe_callback.
            acquire_started = time.monotonic()
            if self._callback_semaphore.locked():
                self.callback_backpressure_events += 1
            acquire_task = asyncio.current_task()
            if acquire_task is not None:
                self._pending_acquires.add(acquire_task)
            try:
                await self._callback_semaphore.acquire()
            finally:
                if acquire_task is not None:
                    self._pending_acquires.discard(acquire_task)
            self.callback_backpressure_wait_seconds_total += time.monotonic() - acquire_started
            if not self.running:
                self._callback_semaphore.release()
                return
            task = asyncio.create_task(
                self._safe_callback(
                    dedup_key, ccxt_symbol, close_price, candle_open_time, high_price, low_price, open_price
                )
            )
            self._pending_tasks.add(task)
            self.pending_callbacks_high_watermark = max(
                self.pending_callbacks_high_watermark, len(self._pending_tasks)
            )
            task.add_done_callback(self._pending_tasks.discard)

            if LOG_CONFIG.get('show_ws_messages'):
                logger.debug(f"[{self.timeframe}] {ccxt_symbol} closed @ {close_price} O={open_price} H={high_price} L={low_price}")
        except Exception as e:
            logger.error(f"[{self.timeframe}] Message error: {e}", exc_info=True)

    async def _safe_callback(self, dedup_key, ccxt_symbol, close_price, candle_open_time, high_price=None, low_price=None, open_price=None):
        """Execute callback; failed callbacks may be retried by a later duplicate."""
        try:
            await self.callback(ccxt_symbol, self.timeframe, close_price, candle_open_time, high_price, low_price, open_price)
            self.last_processed_candle_monotonic = time.monotonic()
        except Exception as e:
            self._seen_candles.pop(dedup_key, None)
            logger.error(f"[{self.timeframe}] Callback error {ccxt_symbol}: {e}", exc_info=True)
        finally:
            self._callback_semaphore.release()

    
    async def add_symbols(self, new_ccxt_symbols):
        """
        Dynamically add new symbols WITHOUT restarting existing streams.
        Creates a brand-new UBWA manager + stream chunk for just the new symbols.
        Existing chunks keep running uninterrupted.
        """
        if not new_ccxt_symbols:
            return
        
        # Only add symbols that aren't already tracked
        new_binance = []
        new_ccxt = []
        for s in new_ccxt_symbols:
            b = ccxt_to_binance(s)
            if b not in self.symbols_binance:
                new_binance.append(b)
                new_ccxt.append(s)
        
        if not new_binance:
            return
        
        # Create a NEW chunk for these symbols (existing chunks untouched)
        chunk_idx = len(self.ubwa_managers) + 1
        ubwa = BinanceWebSocketApiManager(
            exchange=WEBSOCKET_CONFIG['exchange'],
            output_default="UnicornFy",
            enable_stream_signal_buffer=True,
            stream_buffer_maxlen=WEBSOCKET_CONFIG['stream_buffer_maxlen']
        )
        
        stream_id = ubwa.create_stream(
            channels=[f"kline_{self.timeframe}"],
            markets=new_binance,
            stream_label=f"rsi_{self.timeframe}_dynamic_{chunk_idx}"
        )
        
        self.ubwa_managers.append(ubwa)
        self.stream_ids.append(stream_id)
        self.symbols_ccxt.extend(new_ccxt)
        self.symbols_binance.extend(new_binance)
        
        logger.info(f"[{self.timeframe}] ✅ Dynamically added {len(new_binance)} new symbols to chunk {chunk_idx} (existing {len(self.symbols_binance) - len(new_binance)} symbols continue running)")
    
    async def remove_symbols(self, ccxt_symbols_to_remove):
        """
        Remove symbols from tracking lists WITHOUT stopping streams.
        Stream chunks keep running but callbacks skip removed symbols
        (WebSocketManager.symbol_mapping won't have them, so handle_closed_candle returns early).
        Stream chunks are cleaned up on next natural reconnect.
        """
        if not ccxt_symbols_to_remove:
            return
        
        remove_set = set(ccxt_symbols_to_remove)
        binance_set = set(ccxt_to_binance(s) for s in ccxt_symbols_to_remove)
        
        # Remove from tracking lists
        self.symbols_ccxt = [s for s in self.symbols_ccxt if s not in remove_set]
        self.symbols_binance = [s for s in self.symbols_binance if s not in binance_set]
        
        # Clean up seen candles cache for removed symbols
        keys_to_remove = [k for k in self._seen_candles if k[0] in remove_set]
        for k in keys_to_remove:
            del self._seen_candles[k]
        
        # Clean up last_candle_times
        for sym in list(self.last_candle_times.keys()):
            if sym in remove_set:
                del self.last_candle_times[sym]
        
        logger.info(f"[{self.timeframe}] 🗑️ Removed {len(ccxt_symbols_to_remove)} symbols from tracking (streams continue running)")
    
    def stop(self):
        """Stop all streams and managers"""
        self.running = False
        self.connected = False
        # Cancel any pending callback tasks to prevent "Task was destroyed but it is pending!" warnings
        for task in list(self._pending_acquires) + list(self._pending_tasks):
            task.cancel()
        self._pending_acquires.clear()
        self._pending_tasks.clear()
        self._cleanup_managers()

    async def stop_and_drain(self, timeout=10):
        """Stop streams and give in-flight callbacks a bounded chance to finish."""
        self.running = False
        self.connected = False
        self._cleanup_managers()
        tasks = set(self._pending_acquires) | set(self._pending_tasks)
        if not tasks:
            return
        done, pending = await asyncio.wait(tasks, timeout=timeout)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._pending_acquires.difference_update(done | pending)
        self._pending_tasks.difference_update(done | pending)



class WebSocketManager:
    """
    Manages 4 timeframe streams
    """
    
    def __init__(self, candle_close_callback, symbol_mapping=None, reconnect_callback=None,
                 on_permanent_stop=None):
        self.callback = candle_close_callback
        self.symbol_mapping = symbol_mapping or {}
        self.streams = {}
        self.running = False
        # FIX #7: Callback to backfill missed candles after WebSocket reconnect
        self.reconnect_callback = reconnect_callback
        # BUG #8 FIX: callback for when a timeframe permanently stops after
        # exceeding sliding-window reconnect limit. main.py uses this to alert.
        self.on_permanent_stop = on_permanent_stop
        # FIX #16: Per-timeframe reconnect lock so 5m/15m/1h/4h can backfill in
        # parallel. Each timeframe writes independent candle data & RSI objects;
        # DB operations are already protected by _db_lock in main.py.
        self._reconnect_locks = {tf: asyncio.Lock() for tf in TIMEFRAMES}
        # Completion events make a 5m boundary strategy snapshot wait for the
        # matching 15m/1h/4h RSI updates, independent of socket arrival order.
        self._boundary_events = {}
        self._boundary_event_created = {}
        self._boundary_event_ttl_seconds = 300
        self._boundary_event_max = 10_000
        
        for tf in TIMEFRAMES:
            self.streams[tf] = TimeframeStream(
                tf, self._wrap_callback(tf), self.symbol_mapping
            )
    
    async def add_symbols(self, new_ccxt_symbols):
        """
        Dynamically add new symbols to all timeframe streams WITHOUT restarting
        existing connections. Creates new stream chunks for the new symbols only.
        All 450+ existing symbols continue receiving data uninterrupted.
        """
        if not new_ccxt_symbols:
            return
        
        # Update symbol mapping for WebSocket callback lookup
        for s in new_ccxt_symbols:
            raw = s.split(':')[0].replace('/', '').upper()
            self.symbol_mapping[raw] = s
        
        # Add to each timeframe stream (creates new chunk, existing streams keep running)
        for tf in TIMEFRAMES:
            await self.streams[tf].add_symbols(new_ccxt_symbols)
        
        logger.info(f"🌐 Dynamically added {len(new_ccxt_symbols)} symbols across all timeframes (no restart)")
    
    async def remove_symbols(self, ccxt_symbols_to_remove):
        """
        Remove symbols from all timeframe tracking WITHOUT restarting streams.
        Symbols are removed from mapping + tracking lists so callbacks skip them.
        Actual stream chunks continue running (they'll be cleaned on next reconnect).
        """
        if not ccxt_symbols_to_remove:
            return
        
        # Remove from symbol mapping so WebSocket callbacks skip these symbols
        binance_raws = set()
        for s in ccxt_symbols_to_remove:
            raw = s.split(':')[0].replace('/', '').upper()
            binance_raws.add(raw)
            self.symbol_mapping.pop(raw, None)
        
        # Remove from each timeframe stream's tracking
        for tf in TIMEFRAMES:
            await self.streams[tf].remove_symbols(ccxt_symbols_to_remove)
        
        logger.info(f"🌐 Dynamically removed {len(ccxt_symbols_to_remove)} symbols from tracking (no restart)")
    
    def _boundary_key(self, symbol, timeframe, close_time_ms):
        return symbol, timeframe, close_time_ms

    def _completion_event(self, symbol, timeframe, close_time_ms):
        key = self._boundary_key(symbol, timeframe, close_time_ms)
        event = self._boundary_events.get(key)
        if event is None:
            event = asyncio.Event()
            self._boundary_events[key] = event
            self._boundary_event_created[key] = time.monotonic()
        return event

    def _prune_boundary_events(self):
        """Bound coordination memory when matching callbacks never arrive."""
        now = time.monotonic()
        stale = [
            key for key, created in self._boundary_event_created.items()
            if now - created > self._boundary_event_ttl_seconds
        ]
        if len(self._boundary_events) - len(stale) > self._boundary_event_max:
            remaining = sorted(
                (created, key) for key, created in self._boundary_event_created.items()
                if key not in stale
            )
            stale.extend(key for _, key in remaining[:len(self._boundary_events) - len(stale) - self._boundary_event_max])
        for key in stale:
            self._boundary_events.pop(key, None)
            self._boundary_event_created.pop(key, None)

    @staticmethod
    def _required_higher_timeframes(close_time_ms):
        required = []
        for timeframe in TIMEFRAMES:
            if timeframe == '5m':
                continue
            if close_time_ms % (CANDLE_DURATIONS[timeframe] * 1000) == 0:
                required.append(timeframe)
        return required

    async def _await_boundary_callbacks(self, symbol, close_time_ms, required):
        events = [
            (timeframe, self._completion_event(symbol, timeframe, close_time_ms))
            for timeframe in required
        ]
        try:
            await asyncio.wait_for(
                asyncio.gather(*(event.wait() for _, event in events)),
                timeout=WEBSOCKET_CONFIG['boundary_callback_timeout_seconds'],
            )
        except asyncio.TimeoutError:
            missing = [timeframe for timeframe, event in events if not event.is_set()]
            logger.warning(
                "[boundary] %s @ %s: proceeding after %.1fs without %s",
                symbol,
                close_time_ms,
                WEBSOCKET_CONFIG['boundary_callback_timeout_seconds'],
                ', '.join(missing),
            )
        finally:
            # The current 5m strategy evaluation consumes this boundary. A late
            # higher-TF callback still updates RSI but cannot trigger a replay.
            for timeframe, _ in events:
                key = self._boundary_key(symbol, timeframe, close_time_ms)
                self._boundary_events.pop(key, None)
                self._boundary_event_created.pop(key, None)

    async def _dispatch_callback(self, symbol, timeframe, close_price, candle_open_time,
                                 high_price=None, low_price=None, open_price=None):
        """Forward callbacks with deterministic higher-TF boundary ordering."""
        try:
            close_time_ms = int(candle_open_time) + CANDLE_DURATIONS[timeframe] * 1000
        except (KeyError, TypeError, ValueError):
            await self.callback(symbol, timeframe, close_price, candle_open_time, high_price, low_price, open_price)
            return

        self._prune_boundary_events()
        if timeframe == '5m':
            required = self._required_higher_timeframes(close_time_ms)
            if required:
                await self._await_boundary_callbacks(symbol, close_time_ms, required)
            await self.callback(symbol, timeframe, close_price, candle_open_time, high_price, low_price, open_price)
            return

        await self.callback(symbol, timeframe, close_price, candle_open_time, high_price, low_price, open_price)
        self._completion_event(symbol, timeframe, close_time_ms).set()

    def _wrap_callback(self, timeframe):
        """Bind a stream callback to manager-level boundary coordination."""
        async def callback(symbol, tf, close_price, candle_open_time, high_price=None, low_price=None, open_price=None):
            await self._dispatch_callback(
                symbol, tf, close_price, candle_open_time, high_price, low_price, open_price
            )
        return callback
    
    async def start(self, symbols_by_tf):
        """Start all streams"""
        self.running = True
        
        tasks = []
        for tf in TIMEFRAMES:
            stream = self.streams[tf]
            symbols = symbols_by_tf.get(tf, [])
            tasks.append(self._run_with_reconnect(stream, symbols))
        
        await asyncio.gather(*tasks)
    
    async def _do_reconnect(self, timeframe):
        if self.reconnect_callback:
            async with self._reconnect_locks[timeframe]:
                try:
                    logger.info(f"[{timeframe}] 🔄 Backfilling missed candles after reconnect...")
                    await self.reconnect_callback(timeframe)
                except Exception as e:
                    logger.error(f"[{timeframe}] Backfill error: {e}", exc_info=True)

    async def _run_with_reconnect(self, stream, symbols):
        """Run stream with auto-reconnect and backoff reset.
        BUG #4 FIX: Use asyncio.Lock to prevent concurrent smart_reconnect_fetch calls.

        BUG #8 FIX: previous logic used a monotonic reconnect counter that only
        reset when a single session lasted > 60s. On a flaky network where every
        session ran 30–55s, the counter steadily climbed and the stream got
        permanently stopped with no alert. Replaced with a sliding-window
        counter — N failures within a window indicates a real problem. Also:
        invoke optional on_permanent_stop callback so main.py can Telegram-alert
        instead of silently dropping a timeframe.
        """
        from collections import deque as _deque
        delay = WEBSOCKET_CONFIG['reconnect_delay']
        max_reconnects = WEBSOCKET_CONFIG.get('max_reconnect_attempts', 10)
        window_seconds = WEBSOCKET_CONFIG.get('reconnect_window_seconds', 1800)  # 30 min

        # Sliding-window timestamps of recent reconnect attempts
        recent_reconnects = _deque()
        is_reconnect = False
        while self.running:
            start_time = time.monotonic()
            try:
                cb = self._do_reconnect if is_reconnect else None
                await stream.start(symbols, reconnect_callback=cb)
            except Exception as e:
                logger.error(f"[{stream.timeframe}] Stream error: {e}", exc_info=True)
            
            if not self.running:
                break
            
            is_reconnect = True
            stream.reconnect_count += 1

            # Update sliding window (drop timestamps older than the window)
            now_t = time.monotonic()
            recent_reconnects.append(now_t)
            cutoff = now_t - window_seconds
            while recent_reconnects and recent_reconnects[0] < cutoff:
                recent_reconnects.popleft()

            # Sliding-window check: too many failures in the window
            if len(recent_reconnects) > max_reconnects:
                logger.error(
                    f"[{stream.timeframe}] Exceeded {max_reconnects} reconnects "
                    f"within {window_seconds}s window — stopping stream"
                )
                # Notify upstream (main.py) so it can Telegram-alert
                on_stop = getattr(self, 'on_permanent_stop', None)
                if on_stop:
                    try:
                        await on_stop(stream.timeframe, len(recent_reconnects), window_seconds)
                    except Exception as e:
                        logger.error(f"[{stream.timeframe}] on_permanent_stop error: {e}")
                break

            # Reset backoff (NOT the lifetime counter) when a session was healthy (> 60s).
            # The sliding-window check above is the real safety net.
            # Use monotonic consistently with start_time (wall-clock mix broke backoff).
            elapsed = time.monotonic() - start_time
            if elapsed > 60:
                delay = WEBSOCKET_CONFIG['reconnect_delay']
            
            logger.info(
                f"[{stream.timeframe}] Reconnecting in {delay}s "
                f"(window={len(recent_reconnects)}/{max_reconnects}, lifetime=#{stream.reconnect_count})"
            )
            await asyncio.sleep(delay)
            
            # Exponential backoff (capped)
            delay = min(delay * 2, WEBSOCKET_CONFIG['max_reconnect_delay'])
    
    def stop(self):
        """Stop all streams"""
        self.running = False
        for stream in self.streams.values():
            stream.stop()
        logger.info("WebSocket manager stopped")

    async def stop_and_drain(self, timeout=10):
        """Stop all streams and drain in-flight callbacks before final snapshots."""
        self.running = False
        await asyncio.gather(
            *(stream.stop_and_drain(timeout=timeout) for stream in self.streams.values()),
            return_exceptions=True,
        )
        logger.info("WebSocket manager stopped after draining callbacks")
    
    def get_stats(self, reset_interval=True):
        """Get statistics for all streams. Resets interval counters."""
        stats = {}
        for tf, stream in self.streams.items():
            stats[tf] = {
                'connected': stream.connected,
                'messages': stream.messages_received,
                'candle_closes_total': stream.candle_closes,
                'candle_closes_interval': stream.candle_closes_interval,
                'unique_symbols_interval': len(stream.unique_symbols_interval),
                'reconnects': stream.reconnect_count,
                'tracked_symbols': len(stream.last_candle_times),
                'first_message_received': stream._first_message_received,
                'last_activity_monotonic': stream._last_activity_time,
                'last_processed_candle_monotonic': stream.last_processed_candle_monotonic,
                'pending_callbacks': len(stream._pending_tasks),
                'pending_callbacks_high_watermark': stream.pending_callbacks_high_watermark,
                'callback_backpressure_events': stream.callback_backpressure_events,
                'callback_backpressure_wait_seconds_total': round(stream.callback_backpressure_wait_seconds_total, 6),
                'idle_poll_seconds': stream._idle_poll_seconds,
            }
            if reset_interval:
                stream.candle_closes_interval = 0
                stream.unique_symbols_interval = set()
        return stats
    
    def get_tracked_symbols(self):
        """BUG #20 FIX: Renamed from get_missed_data — returns all tracked symbols per timeframe."""
        return {tf: set(stream.last_candle_times.keys()) for tf, stream in self.streams.items()}
    
    # Backward compatibility alias
    def get_missed_data(self):
        """DEPRECATED: Use get_tracked_symbols() instead."""
        return self.get_tracked_symbols()
