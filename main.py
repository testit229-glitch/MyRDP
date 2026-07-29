import asyncio
import ccxt.async_support as ccxt
import os
import sys
import tempfile
import time
import signal
import logging
from datetime import datetime, timedelta, timezone
from collections import defaultdict
from logging.handlers import RotatingFileHandler

from bot import Trade, IncrementalRSI, SymbolState, DatabaseManager
from bot.utils import format_duration
from config import (
    BINANCE_CONFIG, SYMBOL_FILTER, TIMEFRAMES,
    RSI_CONFIG, LOGIC_CONFIG, FETCH_CONFIG,
    DATABASE_CONFIG, LOG_CONFIG, CANDLE_DURATIONS,
    RECONNECT_CONFIG, validate_config,
    TELEGRAM_ARM_TOKEN, TELEGRAM_TRIGGER_TOKEN, TELEGRAM_CLOSE_TOKEN,
    TELEGRAM_ARM_CHAT_ID, TELEGRAM_TRIGGER_CHAT_ID, TELEGRAM_CLOSE_CHAT_ID,
    TRADE_CONFIG
)
from tg import TelegramBot
from tg_report import ReportGenerator, create_trade_results_table, save_trade_result
from websocket_manager import WebSocketManager, build_symbol_mapping

# BUG #13 FIX: cross-platform health file path.
# Linux/Docker keeps /tmp/bot_health (matches docker-compose healthcheck path).
# Windows falls back to %TEMP%/bot_health so local dev runs don't silently fail.
HEALTH_FILE_PATH = '/tmp/bot_health' if os.path.isdir('/tmp') else os.path.join(tempfile.gettempdir(), 'bot_health')

# ==========================================
# LOGGING - Console + File (Rotating)
# ==========================================
log_level = getattr(logging, LOG_CONFIG['level'])
_use_json = LOG_CONFIG.get('format', 'text').lower() == 'json'

if _use_json:
    import json as _json
    class _JsonFormatter(logging.Formatter):
        """Structured JSON logs for Grafana/Loki (Tip 7.2)."""
        def format(self, record):
            log_entry = {
                'ts': self.formatTime(record, '%Y-%m-%dT%H:%M:%S%z'),
                'level': record.levelname,
                'logger': record.name,
                'msg': record.getMessage(),
                'file': record.filename,
                'line': record.lineno,
            }
            if record.exc_info:
                log_entry['exc'] = self.formatException(record.exc_info)
            return _json.dumps(log_entry, ensure_ascii=False)
    _formatter_cls = _JsonFormatter
else:
    _formatter_cls_text = logging.Formatter(
        '%(asctime)s [%(levelname)-8s] %(name)s: %(message)s',
        datefmt='%H:%M:%S'
    )
    _formatter_cls_file = logging.Formatter(
        '%(asctime)s [%(levelname)-8s] %(name)s [%(filename)s:%(lineno)d] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

# Console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(log_level)
if _use_json:
    console_handler.setFormatter(_formatter_cls())
else:
    console_handler.setFormatter(_formatter_cls_text)

# File handler with rotation
file_handler = RotatingFileHandler(
    'bot.log',
    maxBytes=5*1024*1024,  # 5 MB
    backupCount=3,
    encoding='utf-8'
)
file_handler.setLevel(log_level)
if _use_json:
    file_handler.setFormatter(_formatter_cls())
else:
    file_handler.setFormatter(_formatter_cls_file)

# Root logger
logging.basicConfig(
    level=log_level,
    handlers=[console_handler, file_handler],
    force=True
)
logger = logging.getLogger(__name__)





# ==========================================
# MAIN BOT
# ==========================================
class RSITrackerBot:
    def __init__(self):
        self.exchange = None
        self._exchange_session = None  # aiohttp session owned by us (ThreadedResolver)
        # ARM bot → armed alerts, TRIGGER bot → trigger/close alerts, CLOSE bot → SL/Win close messages
        self.tg_arm = TelegramBot(token=TELEGRAM_ARM_TOKEN, chat_id=TELEGRAM_ARM_CHAT_ID)
        self.tg_trigger = TelegramBot(token=TELEGRAM_TRIGGER_TOKEN, chat_id=TELEGRAM_TRIGGER_CHAT_ID)
        # FALLBACK: if no separate CLOSE token, reuse TRIGGER bot instance
        # (avoids duplicate rate limiters and aiohttp sessions on the same token).
        _close_tok = TELEGRAM_CLOSE_TOKEN or TELEGRAM_TRIGGER_TOKEN
        _close_cid = TELEGRAM_CLOSE_CHAT_ID or TELEGRAM_TRIGGER_CHAT_ID
        if _close_tok == TELEGRAM_TRIGGER_TOKEN and _close_cid == TELEGRAM_TRIGGER_CHAT_ID:
            self.tg_close = self.tg_trigger
        else:
            self.tg_close = TelegramBot(token=_close_tok, chat_id=_close_cid)
        self.symbols = {}
        self.all_symbols = []
        self.ws_manager = None
        self._stats_server = None  # aiohttp /health + /stats endpoint (Tip 7.3)
        # Database manager (required before init() calls self.db.connect())
        self.db = DatabaseManager()

        # Thread-safe batch save (Single DB lock pattern — Tip 1.3 pragmatic)
        # _db_lock serializes ALL DB writes (states, signals, timestamps, trades).
        # Old _ts_lock + save_lock merged into _db_lock to cut lock contention
        # and eliminate lock-ordering risk, without the complexity of a Queue writer.
        self.pending_updates = []
        self.batch_counter = 0
        self.BATCH_SIZE = DATABASE_CONFIG.get('batch_size', 100)

        # Active trades tracker: {symbol: TradeState}
        self.active_trades = {}
        # Symbols whose in-memory peak/last-price state must be batch-persisted.
        self._dirty_trades = set()
        # Fire-and-forget trigger alerts are tracked so failures are observed and
        # shutdown can drain them before Telegram sessions are closed.
        self._notification_tasks = set()
        # Lock for trade updates
        self._trade_lock = asyncio.Lock()

        # Per-symbol locks to prevent concurrent RSI mutation
        self._symbol_locks = defaultdict(asyncio.Lock)
        # Single DB write lock (replaces old _db_lock + _ts_lock + save_lock)
        self._db_lock = asyncio.Lock()

        # Auto enlist/delist support
        self._ws_should_restart = False
        self._shutting_down = False
        self._last_enlist_check_date = None

        # Partial-fetch retry queue: {symbol: set(missing_timeframes)}
        # Symbols that failed 1-3 TFs during initial/reconnect fetch are kept here
        # and retried in the periodic task instead of being dropped for the session.
        self._partial_retry = defaultdict(set)
        self._partial_lock = asyncio.Lock()

        # --- FIX #5: Reduced RSI save interval from 30 min → 5 min ---
        # Cuts data loss window on crash from 30 min to 5 min.
        self._rsi_state_save_interval = 300  # seconds (5 min)
        # Use monotonic for intervals so NTP/wall-clock jumps don't skew timers.
        self._last_rsi_state_save = time.monotonic()

        # --- FIX #6: Health monitoring trackers ---
        # Tracks the last time ANY candle close was processed.
        # If > 5 min, bot is stalled (alerts sent to Telegram).
        # MUST use monotonic consistently (compare with time.monotonic() in periodic/health).
        self._last_candle_time = time.monotonic()
        self._health_phase = 'starting'
        self._last_heartbeat_time = time.monotonic()  # for periodic "I'm alive" msg
        self._last_prune_date = None  # FIX #7: prune signal_history once per day, not every 5 min

        # --- FIX #4: LOCK ORDERING RULE (MUST follow in every code path) ---
        # Acquire locks ONLY in this sequence to prevent deadlocks:
        # 1. _partial_lock (partial retry queue)
        # 2. _symbol_locks[x] (per-symbol RSI state) → acquire only ONE at a time!
        # 3. _trade_lock (active trades dict)
        # 4. _db_lock (ALL DB writes: timestamps, rsi_states, signals, trade_results)
        # Never hold _symbol_locks while waiting for _db_lock (deadlock risk).
        # If you need both, snapshot inside _symbol_locks, release, then use _db_lock.

        # Tip 3.1: ARM alert dedup — per-symbol cooldown to avoid spamming
        # multiple ARM alerts within a short window for the same symbol.
        self._arm_alert_cooldown = 300  # seconds
        self._last_arm_alert = {}  # {symbol: monotonic_ts}
    
    async def init(self):
        """Initialize all components"""
        validate_config()
        
        # Connect exchange.
        # Windows: aiohttp auto-picks aiodns (if installed) which often fails with
        # "Could not contact DNS servers" even when system DNS works. Force the
        # threaded system resolver so load_markets / OHLCV use OS DNS (reliable).
        import aiohttp
        self._exchange_session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(
                resolver=aiohttp.ThreadedResolver(),
                limit=100,
                ttl_dns_cache=300,
            ),
            timeout=aiohttp.ClientTimeout(total=30, connect=10),
        )
        self.exchange = ccxt.binance({
            'enableRateLimit': BINANCE_CONFIG['enableRateLimit'],
            'rateLimit': BINANCE_CONFIG['rateLimit'],
            'options': {'defaultType': BINANCE_CONFIG['defaultType']},
            'session': self._exchange_session,
        })
        
        for attempt in range(3):
            try:
                await self.exchange.load_markets()
                logger.info("✅ Exchange connected!")
                break
            except Exception as e:
                if attempt < 2:
                    wait = (attempt + 1) * 30
                    logger.warning(
                        f"⚠️ Market load failed ({type(e).__name__}: {e}), "
                        f"retry in {wait}s..."
                    )
                    await asyncio.sleep(wait)
                else:
                    raise
        
        await self.db.connect()
        # Create trade_results table for reports
        await create_trade_results_table(self.db.db)
        # Initialize report generator
        self.reporter = ReportGenerator(self.db, self.tg_trigger)
        await self.reporter.load_metadata()
        await self.fetch_symbols()
        # Start /health + /stats HTTP endpoint (Tip 7.3)
        from bot.server import HealthServer
        self._stats_server = HealthServer(self)
        try:
            await self._stats_server.start()
            logger.info(f"📊 Stats server: http://{self._stats_server.host}:{self._stats_server.port}/health")
        except Exception as e:
            logger.warning(f"Stats server failed to start (non-fatal): {e}")
            self._stats_server = None
    
    async def fetch_symbols(self):
        """Fetch all USDT Futures symbols with volume filter from tickers"""
        # Reload markets to pick up new Binance listings
        try:
            await self.exchange.load_markets(reload=True)
        except Exception as e:
            logger.warning(f"Failed to reload markets: {e}, using cached")
        markets = self.exchange.markets
        min_volume = SYMBOL_FILTER.get('min_volume_24h', 0)
        
        candidate_symbols = [
            symbol for symbol, market in markets.items()
            if market.get('linear') and market.get('active') and symbol.endswith('/USDT:USDT')
        ]
        
        tickers = None
        try:
            tickers = await asyncio.wait_for(
                self.exchange.fetch_tickers(candidate_symbols),
                timeout=30.0
            )
        except asyncio.TimeoutError:
            logger.warning("fetch_tickers timed out after 30s. Skipping volume filter entirely.")
        except Exception as e:
            logger.warning(f"Failed to fetch tickers: {e}. Skipping volume filter entirely.")
        
        self.all_symbols = []
        for symbol in candidate_symbols:
            if min_volume > 0 and tickers is not None:
                ticker = tickers.get(symbol, {})
                volume = ticker.get('quoteVolume', 0) or 0
                try:
                    if float(volume) < min_volume:
                        continue
                except (ValueError, TypeError):
                    pass
            self.all_symbols.append(symbol)
        
        for sym in self.all_symbols:
            if sym not in self._symbol_locks:
                self._symbol_locks[sym] = asyncio.Lock()
        
        logger.info(f"📊 Found {len(self.all_symbols)} symbols (min volume: {min_volume:,} USDT)")
        await self._apply_manual_exclusions()
        return self.all_symbols

    async def _apply_manual_exclusions(self):
        """remove.py exclusion filter — applied right after every fetch_symbols()
        so excluded coins are filtered out at startup AND at every daily symbol
        check. Imported lazily so the bot runs fine without remove.py."""
        try:
            from remove import filter_symbols, excluded_from
            removed = excluded_from(self.all_symbols)
            if removed:
                self.all_symbols = filter_symbols(self.all_symbols)
                names = [s.split('/')[0] for s in removed]
                logger.info(
                    f"[remove.py] Excluded {len(removed)} coins from tracking: "
                    f"{names[:15]}{'...' if len(names) > 15 else ''} "
                    f"({len(self.all_symbols)} symbols remain)"
                )
        except ImportError:
            logger.debug("[remove.py] not found — no manual exclusions applied")
        except Exception as e:
            logger.error(f"[remove.py] exclusion filter error (ignored): {e}")
    
    async def fetch_ohlcv(self, symbol, timeframe, semaphore, limit=500, since=None, drop_last=True):
        """Fetch OHLCV data with rate limiting via semaphore"""
        async with semaphore:
            try:
                data = await self.exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
                if not data:
                    return symbol, timeframe, None, None, None, None, None
                
                duration_ms = CANDLE_DURATIONS[timeframe] * 1000
                now_ms = int(time.time() * 1000)
                
                if drop_last:
                    last_close = data[-1][0] + duration_ms
                    if last_close > now_ms:
                        data = data[:-1]
                        if not data:
                            return symbol, timeframe, None, None, None, None, None
                
                closes = [candle[4] for candle in data]
                highs = [candle[2] for candle in data]
                lows = [candle[3] for candle in data]
                open_times = [candle[0] for candle in data]
                last_candle_open_time = data[-1][0]
                return symbol, timeframe, closes, last_candle_open_time, open_times, highs, lows
            except Exception as e:
                logger.debug(f"Fetch error {symbol} {timeframe}: {e}")
                return symbol, timeframe, None, None, None, None, None
    
    async def initial_fetch(self):
        """Fetch initial 500 candles for accurate RSI calculation.
        Uses configurable timeout to prevent infinite hang.
        BUG #6 FIX: previous cleanup logic compared self.symbols vs self.all_symbols,
        but every symbol in self.symbols originated from self.all_symbols, so the
        condition was never true → dead code. Now we drop symbols whose RSI failed
        to initialize for ANY timeframe (partial-init memory leak on timeout).
        """
        timeout = FETCH_CONFIG.get('initial_fetch_timeout', 600)
        try:
            return await asyncio.wait_for(self._initial_fetch_impl(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.error("⚠️ Initial fetch timed out! Continuing with initialized "
                         "symbols and queueing the rest for background retry (BUG-05).")
            # Queue every symbol that did not finish all timeframe RSI states,
            # including never-started symbols that never reached self.symbols.
            incomplete = []
            async with self._partial_lock:
                for s in self.all_symbols:
                    st = self.symbols.get(s)
                    if st is None:
                        missing = set(TIMEFRAMES)
                    else:
                        missing = {tf for tf in TIMEFRAMES
                                   if st.rsi[tf].avg_gain is None or st.rsi[tf].avg_loss is None}
                    if missing:
                        incomplete.append(s)
                        self._partial_retry[s] |= missing
            for s in incomplete:
                if s in self.symbols:
                    del self.symbols[s]
                self._symbol_locks.pop(s, None)
            if incomplete:
                logger.warning(f"⚠️ Queued {len(incomplete)} incomplete/never-started "
                               f"symbols for background retry")
            return
    
    async def _initial_fetch_impl(self):
        """Internal implementation of initial_fetch (extracted for timeout support)"""
        semaphore = asyncio.Semaphore(FETCH_CONFIG['max_concurrent'])
        total = len(self.all_symbols) * len(TIMEFRAMES)
        logger.info(f"📥 Fetching {total} candle sets (per-TF limits: {FETCH_CONFIG.get('candle_limits', {})}...")
        
        start_time = time.monotonic()
        completed = 0
        success = 0
        updates_to_save = []
        batch_size = FETCH_CONFIG.get('batch_size', 100)
        candle_limits = FETCH_CONFIG.get('candle_limits', {})
        
        symbol_tf_success = defaultdict(set)
        _tmp_candle_data = defaultdict(lambda: defaultdict(dict))
        
        first_response_logged = False
        num_batches = (len(self.all_symbols) + batch_size - 1) // batch_size
        for i in range(0, len(self.all_symbols), batch_size):
            batch_symbols = self.all_symbols[i:i+batch_size]
            batch_num = i // batch_size + 1
            logger.info(f"   Batch {batch_num}/{num_batches}: fetching {len(batch_symbols)} symbols × {len(TIMEFRAMES)} TFs...")
            tasks = []
            
            for symbol in batch_symbols:
                for tf in TIMEFRAMES:
                    limit = candle_limits.get(tf, FETCH_CONFIG['candle_limit'])
                    tasks.append(self.fetch_ohlcv(symbol, tf, semaphore, limit))
            
            for coro in asyncio.as_completed(tasks):
                symbol, timeframe, closes, last_ts, open_times, _highs, _lows = await coro
                completed += 1
                
                if not first_response_logged:
                    first_response_logged = True
                    logger.info(f"   ✓ First response received ({symbol} {timeframe})")
                
                if closes is None:
                    continue
                
                success += 1
                symbol_tf_success[symbol].add(timeframe)
                _tmp_candle_data[symbol][timeframe] = (closes, open_times)
                
                if symbol not in self.symbols:
                    self.symbols[symbol] = SymbolState(symbol)
                
                rsi_init = self.symbols[symbol].rsi[timeframe].initialize_from_candles(closes)
                if rsi_init is None:
                    logger.debug(f"Failed to initialize RSI for {symbol} {timeframe} (insufficient candles)")
                
                if last_ts is not None:
                    updates_to_save.append((symbol, timeframe, last_ts))
                
                if completed % 50 == 0:
                    elapsed = time.monotonic() - start_time
                    rate = completed / elapsed if elapsed > 0 else 0
                    eta = (total - completed) / rate if rate > 0 else 0
                    logger.info(f"   Progress: {completed}/{total} ({completed/total*100:.0f}%) - {rate:.1f} req/s - ETA: {eta:.0f}s")
        
        # Symbols that don't have all 4 timeframes (partial fetch failure).
        # FIX: Instead of dropping them for the whole session, keep them in a
        # retry queue (_partial_retry) so the periodic task re-fetches only the
        # missing TFs. A temporary network glitch no longer loses a coin.
        incomplete_symbols = []
        for symbol in list(self.symbols.keys()):
            success_tfs = symbol_tf_success.get(symbol, set())
            if len(success_tfs) < len(TIMEFRAMES):
                missing = set(TIMEFRAMES) - success_tfs
                incomplete_symbols.append(symbol)
                del self.symbols[symbol]
                self._symbol_locks.pop(symbol, None)
                # Queue for background retry (keep symbol in tracking list)
                async with self._partial_lock:
                    self._partial_retry[symbol] |= missing
        
        if incomplete_symbols:
            logger.warning(f"⚠️ {len(incomplete_symbols)} symbols had partial fetch failure (queued for retry): {[s.split('/')[0] for s in incomplete_symbols[:5]]}{'...' if len(incomplete_symbols) > 5 else ''}")
        
        # Pre-arm symbols via chronological bar-by-bar replay (Pine Script parity).
        # Snapshot-scan only saw the LAST avg RSI → missed coins where RSI dipped
        # into armed territory mid-history then recovered without triggering.
        # Replay walks 5m-indexed history, snaps slower TFs, applies arming + trigger
        # logic per bar, and carries forward ONLY the final armed state. Past
        # triggers in history are silently consumed (no TG flood at startup).
        logger.info("🔍 Replaying historical data for pre-armed symbols (chronological scan)...")
        hist_armed_long = 0
        hist_armed_short = 0

        for symbol in list(self.symbols.keys()):
            tmp_data = _tmp_candle_data.get(symbol)
            if not tmp_data:
                continue
            missing_tf = [tf for tf in TIMEFRAMES if tf not in tmp_data]
            if missing_tf:
                continue

            # Convert (closes, open_times) tuples into the dict shape the replay expects.
            replay_data = {tf: {'closes': tmp_data[tf][0], 'open_times': tmp_data[tf][1]}
                           for tf in TIMEFRAMES}
            armed_long, armed_short = self._replay_armed_state(symbol, replay_data)

            state = self.symbols[symbol]
            if armed_long:
                state.ready_for_long = True
                state.ready_for_short = False
                hist_armed_long += 1
                avg_rsi = state.get_avg_rsi()
                logger.info(f"🟢 {symbol} PRE-ARMED FOR LONG (history replay) | Avg RSI: {avg_rsi:.2f}" if avg_rsi else f"🟢 {symbol} PRE-ARMED FOR LONG (history replay)")
            elif armed_short:
                state.ready_for_short = True
                state.ready_for_long = False
                hist_armed_short += 1
                avg_rsi = state.get_avg_rsi()
                logger.info(f"🔴 {symbol} PRE-ARMED FOR SHORT (history replay) | Avg RSI: {avg_rsi:.2f}" if avg_rsi else f"🔴 {symbol} PRE-ARMED FOR SHORT (history replay)")

        if hist_armed_long or hist_armed_short:
            logger.info(f"✅ Historical replay: {hist_armed_long} pre-armed long, {hist_armed_short} pre-armed short")
        else:
            logger.info("✅ Historical replay: No pre-armed symbols found")

        
        elapsed = time.monotonic() - start_time
        logger.info(f"✅ Initial fetch complete! {success}/{total} successful in {elapsed:.1f}s ({len(self.symbols)} symbols ready)")
        
        # Batch save all states to DB (single commit)
        # BUG #2 FIX: Use list snapshot to prevent dict mutation during iteration
        logger.info("💾 Saving states to database...")
        async with self._db_lock:
            for symbol, state in list(self.symbols.items()):
                await self.db.save_symbol_state(state, commit=False)
            await self.db.db.commit()
        logger.info("✅ States saved!")
        
        if updates_to_save:
            async with self._db_lock:
                await self.db.save_candle_timestamps_batch(updates_to_save)
            logger.info(f"✅ Saved {len(updates_to_save)} candle timestamps for smart reconnect")
        
        del _tmp_candle_data
    
    async def load_saved_states(self):
        """Load previously saved states from DB.
        Only load states for symbols in current all_symbols list.
        """
        saved = await self.db.load_all_states()
        if not saved:
            logger.info("No saved states found")
            return
        
        loaded = 0
        armed_long = 0
        armed_short = 0
        skipped = 0
        current_symbols = set(self.all_symbols)
        
        for symbol, tf_states in saved.items():
            if current_symbols and symbol not in current_symbols:
                skipped += 1
                continue
            
            if symbol not in self.symbols:
                self.symbols[symbol] = SymbolState(symbol)
            
            for tf, state in tf_states.items():
                if state['avg_gain'] is not None:
                    self.symbols[symbol].rsi[tf].load_state({
                        'avg_gain': state['avg_gain'],
                        'avg_loss': state['avg_loss'],
                        'prev_close': state['prev_close'],
                        'count': state['count'],
                        'prev_rsi': state.get('prev_rsi')
                    })
                    loaded += 1
            
            # GLMbug M8: read armed flags from any successfully-loaded TF row.
            # save_symbol_state writes identical flags to every TF row, so
            # majority-vote is over-engineered and a 2-2 tie drops both flags.
            for tf, s in tf_states.items():
                if s.get('avg_gain') is not None:
                    self.symbols[symbol].ready_for_long = bool(s.get('ready_for_long'))
                    self.symbols[symbol].ready_for_short = bool(s.get('ready_for_short'))
                    break
            if self.symbols[symbol].ready_for_long:
                armed_long += 1
            if self.symbols[symbol].ready_for_short:
                armed_short += 1
        
        if skipped:
            logger.info(f"📂 Skipped {skipped} stale symbols not in current list")
        logger.info(f"📂 Loaded {loaded} RSI states | Armed LONG: {armed_long} | Armed SHORT: {armed_short}")
    
    async def smart_reconnect_fetch(self, timeframe=None):
        """Fetch only missed candles after disconnect.
        FIX #3: Accept optional timeframe param to only backfill that specific timeframe.
        Uses configurable timeout to prevent hang on network issues.
        """
        timeout = FETCH_CONFIG.get('initial_fetch_timeout', 600)
        try:
            return await asyncio.wait_for(self._smart_reconnect_fetch_impl(timeframe), timeout=timeout)
        except asyncio.TimeoutError:
            logger.error("⚠️ Smart reconnect fetch timed out! Proceeding with available data.")
            return
     
    async def _smart_reconnect_fetch_impl(self, timeframe=None):
        """Internal implementation of smart_reconnect_fetch
        FIX #3: If timeframe is specified, only backfill that single timeframe.
        """
        timestamps = await self.db.load_candle_timestamps()
        
        if not timestamps:
            logger.info("No timestamps in DB, doing full initial fetch")
            await self.initial_fetch()
            return
        
        # FIX #3: If timeframe is specified, only backfill that timeframe
        timeframes_to_backfill = [timeframe] if timeframe else TIMEFRAMES
        
        total_ts = sum(len(v) for v in timestamps.values())
        logger.info(f"🔄 Smart reconnect: Loaded {total_ts} timestamps from DB (backfilling: {timeframes_to_backfill})")
        
        logger.info("🔄 Smart reconnect: Fetching missed candles...")
        
        semaphore = asyncio.Semaphore(FETCH_CONFIG['max_concurrent'])
        tasks = []
        full_reinit = set()
        found_count = 0
        missing_count = 0
        
        for tf in timeframes_to_backfill:
            candle_ms = CANDLE_DURATIONS[tf] * 1000
            for symbol in self.all_symbols:
                last_time = timestamps.get(tf, {}).get(symbol)
                if last_time is None:
                    missing_count += 1
                    full_reinit.add((symbol, tf))
                    tasks.append(self.fetch_ohlcv(symbol, tf, semaphore, FETCH_CONFIG['candle_limit']))
                else:
                    found_count += 1
                    now = int(time.time() * 1000)
                    elapsed = now - last_time
                    missed = elapsed // candle_ms
                    
                    if missed > 0:
                        fetch_since = last_time + 1
                        
                        if missed > RECONNECT_CONFIG['max_missed_candles']:
                            logger.info(f"[{tf}] {symbol}: {missed} missed > {RECONNECT_CONFIG['max_missed_candles']}, full re-init")
                            full_reinit.add((symbol, tf))
                            tasks.append(self.fetch_ohlcv(symbol, tf, semaphore, FETCH_CONFIG['candle_limit']))
                        else:
                            limit = missed + RECONNECT_CONFIG['safety_buffer_candles']
                            tasks.append(self.fetch_ohlcv(symbol, tf, semaphore, limit, since=fetch_since))
        
        if not tasks:
            if not self.all_symbols:
                logger.warning("⚠️ No symbols to track (all_symbols is empty). Skipping reconnect fetch.")
            else:
                logger.info("✅ No missed data - all up to date!")
            return
        
        logger.info(f"   Fetching {len(tasks)} symbols with missed candles...")
        
        completed = 0
        updates_to_save = []
        symbol_full_reinit_count = defaultdict(int)
        # Bug #12: stash EVERY backfilled 5m candle (open_time, close, high, low)
        # per symbol so the post-loop SL recheck can replay the whole disconnect
        # gap chronologically — an SL hit on an EARLIER missed candle must close
        # the trade there, not get masked by a recovered last candle.
        backfilled_5m = {}
        # H2 FIX: collect freshly-fetched candle data per symbol so we can
        # replay the disconnect gap and decide the TRUE armed state:
        #   armed-only during gap  → lock armed, await trigger live
        #   armed+trigger in gap   → skip (opportunity passed, no gambling)
        # Only symbols with a FULL re-init (all 4 TFs fetched fresh, 502 candles)
        # have enough history for _replay_armed_state to bootstrap.
        full_reinit_data = {}

        # BUG #2 FIX: don't shadow the `timeframe` parameter inside the loop —
        # otherwise the post-loop 5m SL recheck reads a random coroutine's tf.
        for coro in asyncio.as_completed(tasks):
            sym_done, tf_done, closes, last_ts, open_times, highs, lows = await coro
            completed += 1
            
            if closes is None:
                continue
            
            # Bug #12: stash backfilled 5m candles (chronological SL replay)
            if tf_done == '5m' and closes and highs and lows and len(highs) == len(closes) == len(lows) == len(open_times):
                backfilled_5m[sym_done] = list(zip(open_times, closes, highs, lows))
            
            # BUG #1 FIX: _seen_candles dedup key must match handle_closed_candle:
            #   key   = (ccxt_symbol, timeframe, candle_open_time)  [3-tuple]
            #   value = candle_open_time (ms epoch int)             [used for TTL-by-age eviction]
            # Old code used 2-tuple + time.time() seconds → backfilled candles
            # were never deduped against the live stream and eviction math broke.
            if self.ws_manager and tf_done in self.ws_manager.streams:
                stream = self.ws_manager.streams[tf_done]
                for ot in open_times:
                    try:
                        ot_int = int(ot)
                    except (TypeError, ValueError):
                        continue
                    stream._seen_candles[(sym_done, tf_done, ot_int)] = ot_int
            
            async with self._symbol_locks[sym_done]:
                if sym_done not in self.symbols:
                    self.symbols[sym_done] = SymbolState(sym_done)
                
                state = self.symbols[sym_done]
                if (sym_done, tf_done) in full_reinit:
                    state.rsi[tf_done] = IncrementalRSI(RSI_CONFIG['period'])
                    rsi_init = state.rsi[tf_done].initialize_from_candles(closes)
                    if rsi_init is None:
                        logger.debug(f"Failed to re-initialize RSI for {sym_done} {tf_done}")
                    full_reinit.discard((sym_done, tf_done))
                    symbol_full_reinit_count[sym_done] += 1
                else:
                    current_rsi = state.rsi[tf_done]
                    candles_to_process = closes
                    
                    if current_rsi.prev_close is not None and len(candles_to_process) > 0:
                        for close in candles_to_process:
                            current_rsi.update(close)
                    else:
                        logger.debug(f"[{tf_done}] {sym_done}: Insufficient data for incremental, full re-init")
                        state.rsi[tf_done] = IncrementalRSI(RSI_CONFIG['period'])
                        state.rsi[tf_done].initialize_from_candles(closes)
                        symbol_full_reinit_count[sym_done] += 1
            
            # H2 FIX: stash the full candle history for symbols that fetched
            # >= period+1 closes. Used post-loop to replay the gap and decide
            # the TRUE final armed state:
            #   armed-only during gap  -> lock armed, await trigger live
            #   armed+trigger in gap   -> skip (opportunity passed, no gambling)
            if len(closes) >= RSI_CONFIG['period'] + 1:
                if sym_done not in full_reinit_data:
                    full_reinit_data[sym_done] = {}
                full_reinit_data[sym_done][tf_done] = {'closes': closes, 'open_times': open_times}
            
            if last_ts is not None:
                updates_to_save.append((sym_done, tf_done, last_ts))
        
        for symbol, reinit_count in symbol_full_reinit_count.items():
            if reinit_count >= len(TIMEFRAMES):
                state = self.symbols.get(symbol)
                if state:
                    state.ready_for_long = False
                    state.ready_for_short = False
        
        logger.info(f"✅ Smart reconnect complete! Processed {completed} symbols")

        # 5m disconnect safety-net: replay EVERY backfilled 5m candle in
        # chronological order so an SL that hit during the gap is caught at the
        # candle where it actually occurred. Checking only the last candle (old
        # behaviour) missed SLs that a later recovery candle masked.
        # candle_open_time is passed through so the trigger-candle look-ahead
        # guard in _check_active_trades applies to backfilled candles too.
        # BUG #2 FIX: include `None` (full backfill) since that path also refreshes 5m.
        if timeframe is None or timeframe == '5m':
            for symbol in list(self.active_trades.keys()):
                candles = backfilled_5m.get(symbol)
                if not candles:
                    continue
                for ot, close, high, low in candles:
                    if symbol not in self.active_trades:
                        break  # closed mid-replay (SL hit on an earlier candle)
                    try:
                        await self._check_active_trades(symbol, close, high, low, ot)
                    except Exception as e:
                        logger.debug(f"[reconnect SL recheck] {symbol} @ {ot}: {e}")
        
        # H2 FIX: Gap-aware arming via chronological replay (_replay_armed_state).
        # Your rule (no gambling):
        #   - armed-only during gap  → lock armed, await trigger live
        #   - armed+trigger in gap   → skip (opportunity passed; trigger can't be trusted post-gap)
        # _replay_armed_state already returns exactly this:
        #   (True, False)  = ended armed-long (no trigger consumed it)
        #   (False, False) = either never armed, or armed+trigger already happened
        # So we only lock armed when replay says armed-only.
        for symbol, candle_data in full_reinit_data.items():
            state = self.symbols.get(symbol)
            if state is None:
                continue
            # Need all 4 TFs of history to bootstrap a replay
            if not all(tf in candle_data for tf in TIMEFRAMES):
                continue
            try:
                armed_long, armed_short = self._replay_armed_state(symbol, candle_data)
            except Exception as e:
                logger.debug(f"[reconnect replay] {symbol}: {e}")
                continue
            async with self._symbol_locks[symbol]:
                if armed_long and not state.ready_for_long:
                    state.ready_for_long = True
                    state.ready_for_short = False
                    logger.info(f"🔄 {symbol} ARMED LONG (post-reconnect replay) — awaiting trigger live")
                elif armed_short and not state.ready_for_short:
                    state.ready_for_short = True
                    state.ready_for_long = False
                    logger.info(f"🔄 {symbol} ARMED SHORT (post-reconnect replay) — awaiting trigger live")
                # else: armed+trigger already happened in the gap → skip (no gambling)
        
        # BUG #2 FIX: Use list snapshot to prevent dict mutation during iteration
        async with self._db_lock:
            for symbol, state in list(self.symbols.items()):
                await self.db.save_symbol_state(state, commit=False)
            await self.db.db.commit()
        
        if updates_to_save:
            async with self._db_lock:
                await self.db.save_candle_timestamps_batch(updates_to_save)
    
    def _replay_armed_state(self, symbol, candle_data):
        """Chronological bar-by-bar replay of historical candles to reconstruct
        the EXACT armed state (Pine Script parity). Past triggers in history
        are silently consumed — only the FINAL armed flags are carried forward.

        Why: the simple snapshot scan (initial_fetch pre-arm) only looks at the
        LAST avg RSI value. If RSI dipped into armed territory mid-history and
        then recovered (but never triggered), the snapshot scan misses it and
        the bot loses the trigger opportunity. This replay catches those cases.

        Safety rule: this method NEVER sends Telegram alerts — it only returns
        the final armed flags. check_startup_arming() later sends ONE
        consolidated alert for the final state, no flood.

        Returns: (armed_long: bool, armed_short: bool)
        """
        closes_5m = candle_data.get('5m', {}).get('closes', [])
        open_times_5m = candle_data.get('5m', {}).get('open_times', [])
        if not closes_5m or not open_times_5m:
            return False, False

        period = RSI_CONFIG['period']
        temp_rsis = {tf: IncrementalRSI(period) for tf in TIMEFRAMES}

        # Bootstrap each TF with its oldest `period+1` candles (Wilder's initial
        # simple average). update() raises RuntimeError on an uninitialized RSI
        # (Bug #10 guard), so we MUST seed avg_gain/avg_loss before replaying.
        consumed = {}  # next candle index to feed via update() per TF
        for tf in TIMEFRAMES:
            closes_tf = candle_data.get(tf, {}).get('closes', [])
            if len(closes_tf) < period + 1:
                # Insufficient history to initialize this TF — cannot replay.
                return False, False
            temp_rsis[tf].initialize_from_candles(closes_tf[:period + 1])
            consumed[tf] = period + 1

        last_armed_long = False
        last_armed_short = False

        for i, close_5m in enumerate(closes_5m):
            ot_5m = open_times_5m[i]

            # Advance each slower TF whose candle has CLOSED by this 5m bar's
            # open time. Compare against the CLOSE time (open + duration), NOT
            # the open time: a 4h candle opening at 08:00 is unknowable at
            # 08:05 — feeding it then is look-ahead that corrupts the pre-armed
            # state. (5m duration is the unit step, so its own close time can
            # never be <= a 5m open time — the guard skips it naturally.)
            for tf in TIMEFRAMES:
                times_tf = candle_data.get(tf, {}).get('open_times', [])
                closes_tf = candle_data.get(tf, {}).get('closes', [])
                close_time_ms = CANDLE_DURATIONS[tf] * 1000
                while consumed[tf] < len(times_tf) and times_tf[consumed[tf]] + close_time_ms <= ot_5m:
                    temp_rsis[tf].update(closes_tf[consumed[tf]])
                    consumed[tf] += 1

            # 5m drives the decision step. Skip the bootstrapped prefix
            # (candles 0..period were already folded into the seed average).
            if i < period + 1:
                continue
            temp_rsis['5m'].update(close_5m)
            consumed['5m'] = i + 1

            # avg RSI across all TFs; skip the step if any TF is in flat market
            # (get_rsi() returns None when avg_gain+avg_loss == 0).
            vals = [temp_rsis[tf].get_rsi() for tf in TIMEFRAMES]
            if any(v is None for v in vals):
                continue
            avg = sum(vals) / len(vals)

            # Pine-exact arming logic (mirror SymbolState.update_logic order:
            # arm first, then trigger — same bar).
            if avg <= LOGIC_CONFIG['armed_long_threshold']:
                last_armed_long = True
                last_armed_short = False
            if avg >= LOGIC_CONFIG['armed_short_threshold']:
                last_armed_short = True
                last_armed_long = False

            # Trigger clears the armed flag (signal consumed) — silently.
            # Uses trigger_oversold/trigger_overbought (25/75) — matches live path.
            if last_armed_long and all(v >= LOGIC_CONFIG['trigger_oversold'] for v in vals):
                last_armed_long = False
            if last_armed_short and all(v <= LOGIC_CONFIG['trigger_overbought'] for v in vals):
                last_armed_short = False

        return last_armed_long, last_armed_short

    async def check_startup_arming(self):
        """Send Telegram alerts for symbols already armed after data load."""
        armed_long_count = 0
        armed_short_count = 0
        
        for symbol in list(self.symbols.keys()):
            # Startup Fix 3: Read state under lock, send alerts OUTSIDE lock to avoid
            # blocking WebSocket live data processing during the 1s sleep per alert.
            state = self.symbols.get(symbol)
            if state is None:
                continue

            _alert_long = None
            _alert_short = None

            async with self._symbol_locks[symbol]:
                if state.ready_for_long:
                    armed_long_count += 1
                    avg_rsi = state.get_avg_rsi()
                    rsi_values = state.get_all_rsi()
                    if avg_rsi is not None:
                        _alert_long = (symbol, avg_rsi, rsi_values)
                if state.ready_for_short:
                    armed_short_count += 1
                    avg_rsi = state.get_avg_rsi()
                    rsi_values = state.get_all_rsi()
                    if avg_rsi is not None:
                        _alert_short = (symbol, avg_rsi, rsi_values)

            # Network calls (Telegram) and sleeps run OUTSIDE the symbol lock.
            if _alert_long:
                await self.tg_arm.alert_armed_long(*_alert_long)
                await asyncio.sleep(1)
            if _alert_short:
                await self.tg_arm.alert_armed_short(*_alert_short)
                await asyncio.sleep(1)
        
        if armed_long_count or armed_short_count:
            logger.info(f"🔍 Startup armed: {armed_long_count} LONG, {armed_short_count} SHORT (alerts sent)")
        else:
            logger.info("🔍 No pre-armed symbols at startup")
    

    @staticmethod
    def _safe_msg_id(msg_id):
        """GLMbug L1: centralized Telegram message-ID validation.
        Rejects None, bools, and non-positive ints."""
        if isinstance(msg_id, int) and not isinstance(msg_id, bool) and msg_id > 0:
            return msg_id
        return None
    
    async def _save_active_trade(self, trade):
        try:
            async with self._db_lock:
                await self.db.db.execute('''
                    INSERT OR REPLACE INTO active_trades
                    (symbol, direction, entry_price, stoploss, profit_target, peak_price,
                     peak_profit_pct, profit_achieved, start_time, tp_time, peak_time,
                     trigger_msg_id, last_price, trigger_candle_open_time)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    trade['symbol'], trade['direction'], trade['entry_price'],
                    trade['stoploss'], trade['profit_target'], trade['peak_price'],
                    trade['peak_profit_pct'], 1 if trade['profit_achieved'] else 0,
                    trade['start_time'], trade['tp_time'] or 0.0, trade['peak_time'] or 0.0,
                    trade['trigger_msg_id'] or -1, trade.get('last_price', trade['entry_price']),
                    trade.get('trigger_candle_open_time')
                ))
                await self.db.db.commit()
            return True
        except Exception as e:
            logger.warning(f"Save active trade error: {e}")
            return False

    async def _update_active_trade(self, trade):
        """Persist one active trade immediately when durability is required.

        Peak/last-price updates use _flush_dirty_trades() instead; this method is
        retained for exceptional immediate state changes only.
        """
        try:
            async with self._db_lock:
                await self.db.db.execute('''
                    UPDATE active_trades SET
                        direction=?, entry_price=?, stoploss=?, profit_target=?,
                        peak_price=?, peak_profit_pct=?, profit_achieved=?,
                        start_time=?, tp_time=?, peak_time=?, trigger_msg_id=?, last_price=?,
                        trigger_candle_open_time=?
                    WHERE symbol=?
                ''', (
                    trade['direction'], trade['entry_price'], trade['stoploss'], trade['profit_target'],
                    trade['peak_price'], trade['peak_profit_pct'], 1 if trade['profit_achieved'] else 0,
                    trade['start_time'], trade['tp_time'] or 0.0, trade['peak_time'] or 0.0,
                    trade['trigger_msg_id'] or -1, trade.get('last_price', trade['entry_price']),
                    trade.get('trigger_candle_open_time'),
                    trade['symbol']
                ))
                await self.db.db.commit()
        except Exception as e:
            logger.warning(f"Update active trade error: {e}")

    async def _update_trigger_message_id(self, symbol, start_time, message_id):
        """Attach a trigger Telegram ID without resurrecting a closed trade."""
        try:
            async with self._db_lock:
                await self.db.db.execute('''
                    UPDATE active_trades
                    SET trigger_msg_id = ?
                    WHERE symbol = ? AND start_time = ?
                ''', (message_id, symbol, start_time))
                await self.db.db.commit()
        except Exception as e:
            logger.warning(f"Update trigger message ID error: {e}")

    async def _flush_dirty_trades(self):
        """Batch-persist peak and last-price changes outside the trade lock."""
        if not getattr(self, '_dirty_trades', None):
            return

        async with self._trade_lock:
            dirty_symbols = set(self._dirty_trades)
            self._dirty_trades.difference_update(dirty_symbols)
            rows = []
            for symbol in dirty_symbols:
                trade = self.active_trades.get(symbol)
                if trade is None:
                    continue
                rows.append((
                    trade['direction'], trade['entry_price'], trade['stoploss'], trade['profit_target'],
                    trade['peak_price'], trade['peak_profit_pct'], 1 if trade['profit_achieved'] else 0,
                    trade['start_time'], trade['tp_time'] or 0.0, trade['peak_time'] or 0.0,
                    trade['trigger_msg_id'] or -1, trade.get('last_price', trade['entry_price']),
                    trade.get('trigger_candle_open_time'),
                    trade['symbol'], trade['start_time']
                ))

        if not rows:
            return

        try:
            async with self._db_lock:
                await self.db.db.executemany('''
                    UPDATE active_trades SET
                        direction=?, entry_price=?, stoploss=?, profit_target=?,
                        peak_price=?, peak_profit_pct=?, profit_achieved=?,
                        start_time=?, tp_time=?, peak_time=?, trigger_msg_id=?, last_price=?,
                        trigger_candle_open_time=?
                    WHERE symbol=? AND start_time=?
                ''', rows)
                await self.db.db.commit()
        except Exception as e:
            # Preserve the retry signal when a transient SQLite failure occurs.
            async with self._trade_lock:
                self._dirty_trades.update(dirty_symbols)
            logger.warning(f"Batch trade save error: {e}")


    async def load_active_trades(self):
        try:
            async with self._db_lock:
                cursor = await self.db.db.execute('SELECT * FROM active_trades')
                rows = await cursor.fetchall()
                for r in rows:
                    rd = dict(r)
                    sym = rd['symbol']
                    # BUG #3 FIX: last_price column was added via ALTER TABLE; old rows have NULL.
                    # rd.get('last_price', 0) returns None (key exists) and None > 0 raises TypeError.
                    lp = rd.get('last_price')
                    last_price_val = lp if (lp is not None and lp > 0) else rd['entry_price']
                    self.active_trades[sym] = Trade(
                        symbol=sym,
                        direction=rd['direction'],
                        entry_price=rd['entry_price'],
                        stoploss=rd['stoploss'],
                        profit_target=rd['profit_target'],
                        peak_price=rd['peak_price'],
                        peak_profit_pct=rd['peak_profit_pct'],
                        profit_achieved=bool(rd['profit_achieved']),
                        start_time=rd['start_time'],
                        tp_time=rd['tp_time'] if rd['tp_time'] and rd['tp_time'] > 0 else None,
                        peak_time=rd['peak_time'] if rd['peak_time'] and rd['peak_time'] > 0 else None,
                        trigger_msg_id=rd['trigger_msg_id'] if rd['trigger_msg_id'] and rd['trigger_msg_id'] != -1 else None,
                        last_price=last_price_val,
                        trigger_candle_open_time=rd.get('trigger_candle_open_time'),
                    )
                if self.active_trades:
                    logger.info(f"🔄 Restored {len(self.active_trades)} active trades from database")
        except Exception as e:
            logger.error(f"Load active trades error: {e}", exc_info=True)

    async def _start_trade(self, symbol, signal, entry_price, trigger_msg_id=None, trigger_candle_open_time=None):
        """Start tracking a new trade silently (no extra alert).

        trigger_candle_open_time (ms epoch): the candle whose close fired the
        trigger. _check_active_trades skips SL/peak evaluation for this candle —
        its high/low formed BEFORE the signal was knowable (look-ahead bias).
        """
        sl_pct = TRADE_CONFIG['stoploss_pct'] / 100
        tp_pct = TRADE_CONFIG['profit_target_pct'] / 100
        now = time.time()
        trade = Trade(
            symbol=symbol,
            direction=signal,
            entry_price=entry_price,
            stoploss=entry_price * (1 - sl_pct) if signal == 'trigger_long' else entry_price * (1 + sl_pct),
            profit_target=entry_price * (1 + tp_pct) if signal == 'trigger_long' else entry_price * (1 - tp_pct),
            peak_price=entry_price,
            peak_profit_pct=0.0,
            profit_achieved=False,
            start_time=now,
            trigger_msg_id=trigger_msg_id,
            last_price=entry_price,
            trigger_candle_open_time=trigger_candle_open_time,
        )
        self.active_trades[symbol] = trade
        logger.info(f"📝 Started tracking {symbol} {signal} @ {entry_price:.8f}")
        saved = await self._save_active_trade(trade)
        if saved is False:
            # Do not emit an externally visible trigger for state that cannot be
            # recovered after restart. `None` remains accepted for legacy test
            # doubles that predate the explicit success return value.
            if self.active_trades.get(symbol) is trade:
                self.active_trades.pop(symbol, None)
            return None
        return trade
    
    async def _close_trade_locked(self, symbol, reason, exit_price=None):
        """Close a tracked trade — dict/DB mutation + message build only.

        BUG-06: MUST be called under _trade_lock. Returns (trade, msg, reply_id)
        so the caller can send the Telegram notification OUTSIDE the lock
        (via _send_trade_close_notification). A slow Telegram API under the
        lock blocks _check_active_trades for every symbol.

        Durability: the active_trades DELETE and the trade_results INSERT run
        in ONE transaction (single _db_lock section below). The old split —
        DELETE committed first, INSERT later — resurrected the trade on a crash
        between the two: restart reloaded it from active_trades, half-closed.

        GPT.md EXACT:
          - exit_price is the SL price for stoploss closes (passed from
            _check_active_trades). For direction_change/re_entry it is the trigger
            candle's close price.
          - WIN is determined by profit_achieved (peak >= peak_win_pct), which is
            independent of the close reason — a stoploss close can still be a WIN
            if peak_win_pct was touched earlier in the trade.
        """
        trade = self.active_trades.pop(symbol, None)
        if not trade:
            return None
        dirty_trades = getattr(self, '_dirty_trades', None)
        if dirty_trades is not None:
            dirty_trades.discard(symbol)
        
        now = time.time()
        now_str = datetime.now(timezone.utc).isoformat()
        entry = trade['entry_price']
        is_long = trade['direction'] == 'trigger_long'
        peak = trade['peak_price']
        peak_win = TRADE_CONFIG.get('peak_win_pct', 1.0)
        if exit_price is None:
            exit_price = peak
        
        # Calculate profit %
        if is_long:
            exit_pnl_pct = ((exit_price - entry) / entry) * 100
            peak_profit_pct = ((peak - entry) / entry) * 100
        else:
            exit_pnl_pct = ((entry - exit_price) / entry) * 100
            peak_profit_pct = ((entry - peak) / entry) * 100
        
        # Determine result (GPT.md: WIN = peak reached peak_win_pct anytime, SL ke baad bhi)
        is_win = trade['profit_achieved']
        
        if is_win:
            result_icon = "🏆 WIN ✅"
        else:
            result_icon = "📉 LOSS ❌"
        
        # Calculate timing
        total_duration = now - trade['start_time']
        tp_duration = (trade['tp_time'] - trade['start_time']) if trade['tp_time'] else None
        peak_duration = (trade['peak_time'] - trade['start_time']) if trade['peak_time'] else None
        
        tp_str = format_duration(tp_duration) if tp_duration else "-"
        peak_str = format_duration(peak_duration) if peak_duration else "-"
        total_str = format_duration(total_duration)
        
        # Format message
        symbol_short = symbol.split('/')[0]
        msg = f"📊 <b>{symbol_short}/USDT - TRADE CLOSED</b>\n"
        msg += "━━━━━━━━━━━━━━━━━\n"
        msg += f"💰 Entry: <b>{entry:.8f}</b>\n"
        msg += f"🛑 Stoploss: <b>{trade['stoploss']:.8f}</b>\n"
        msg += f"{result_icon}\n"
        
        if is_win:
            # WIN: 1%+ touch kiya → Peak Profit dikhao (GPT.md peak tracking)
            msg += f"\n📈 Peak Profit: <b>+{peak_profit_pct:.2f}%</b>"
            if is_long:
                msg += f" (Price reached {peak:.8f})\n"
            else:
                msg += f" (Price reached {peak:.8f})\n"
            if tp_duration:
                msg += f"⏱️ {peak_win:g}% Win in: <b>{tp_str}</b>\n"
            if peak_duration and abs(peak_duration - (tp_duration or 0)) > 1:
                msg += f"⏱️ Peak in: <b>{peak_str}</b>\n"
        
        msg += f"\n⏱️ Trade Duration: <b>{total_str}</b>\n"
        
        if reason == 'stoploss':
            if is_win:
                msg += f"💀 Reason: Stoploss Hit (After Peak Profit +{peak_profit_pct:.2f}%)\n"
            else:
                msg += f"💀 Reason: Stoploss Hit (Never touched {peak_win:g}%)\n"
        elif reason == 'direction_change':
            msg += "💡 Reason: Direction Change Trigger\n"
            msg += f"📉 Exit PnL: <b>{exit_pnl_pct:+.2f}%</b>\n"
        elif reason == 're_entry':
            msg += "🔄 Reason: Re-entry at new price\n"
            msg += f"📉 Exit PnL: <b>{exit_pnl_pct:+.2f}%</b>\n"
        
        logger.info(f"{result_icon} {symbol} trade closed | Exit PnL: {exit_pnl_pct:+.2f}% | Peak: +{peak_profit_pct:.2f}% | Duration: {total_str} | Reason: {reason}")
        
        # Atomic close: DELETE from active_trades + INSERT into trade_results in
        # one transaction. save_trade_result(commit=False) defers its commit so
        # both statements land together or not at all.
        try:
            result = 'win' if is_win else 'loss'
            start_str = datetime.fromtimestamp(trade['start_time'], tz=timezone.utc).isoformat()
            async with self._db_lock:
                await self.db.db.execute('DELETE FROM active_trades WHERE symbol = ?', (symbol,))
                await save_trade_result(self.db.db, {
                    'symbol': symbol,
                    'direction': trade['direction'],
                    'entry_price': entry,
                    'stoploss': trade['stoploss'],
                    'exit_price': exit_price,
                    'result': result,
                    'peak_profit_pct': peak_profit_pct,
                    'exit_pnl_pct': exit_pnl_pct,
                    'peak_price': peak,
                    'start_time': start_str,
                    'close_time': now_str,
                    'close_reason': reason,
                    'duration_seconds': int(total_duration),
                    'trigger_msg_id': trade.get('trigger_msg_id'),
                    'profit_achieved': trade.get('profit_achieved', False),
                }, commit=False)
                await self.db.db.commit()
        except Exception as e:
            logger.error(f"Atomic trade close failed for {symbol}: {e}", exc_info=True)
        
        # Reply to trigger message if we have its ID
        reply_id = self._safe_msg_id(trade.get('trigger_msg_id'))
        return trade, msg, reply_id

    def _track_notification_task(self, coroutine, label):
        """Run notification work asynchronously while observing every failure."""
        task = asyncio.create_task(coroutine, name=label)
        tasks = getattr(self, '_notification_tasks', None)
        if tasks is None:
            tasks = self._notification_tasks = set()
        tasks.add(task)

        def _complete(done_task):
            tasks.discard(done_task)
            if done_task.cancelled():
                return
            try:
                done_task.result()
            except Exception as e:
                logger.warning(f"Notification task {label} failed: {e}", exc_info=True)

        task.add_done_callback(_complete)
        return task

    async def _send_trigger_notification(self, symbol, signal, avg_rsi, rsi_values,
                                         close_price, entry_price,
                                         expected_start_time):
        """Send a trigger alert after trade persistence, then attach its reply ID."""
        if signal == 'trigger_long':
            msg_id = await self.tg_trigger.alert_trigger_long(
                symbol, avg_rsi, rsi_values, close_price, entry_price
            )
        else:
            msg_id = await self.tg_trigger.alert_trigger_short(
                symbol, avg_rsi, rsi_values, close_price, entry_price
            )
        safe_msg_id = self._safe_msg_id(msg_id)
        if safe_msg_id is None:
            return

        async with self._trade_lock:
            trade = self.active_trades.get(symbol)
            if trade is None or trade['start_time'] != expected_start_time:
                return
            trade['trigger_msg_id'] = safe_msg_id

        # The WHERE clause also protects against a close/re-entry between the
        # in-memory update and this durable update.
        await self._update_trigger_message_id(symbol, expected_start_time, safe_msg_id)

    async def _send_trade_close_notification(self, trade, msg, reply_id):
        """Send the trade-close Telegram message + serialized batch report check.

        This runs outside _trade_lock so a slow Telegram API never blocks trade
        checks. ReportGenerator serializes its completion pipeline across close
        notifications, preventing duplicate final reports.
        """
        await self.tg_close.send_message(msg, reply_to_msg_id=reply_id, priority='high')

        try:
            start_iso = datetime.fromtimestamp(trade['start_time'], tz=timezone.utc).isoformat()
            await self.reporter.process_trade_close(start_iso)
        except Exception as e:
            logger.debug(f"Signal-day/month check error: {e}")

    async def _close_trade(self, symbol, reason, exit_price=None):
        """Close a tracked trade and send final report.

        BUG-06: thin wrapper for callers that DON'T already hold _trade_lock.
        Acquires the lock for mutation, then sends the Telegram notification
        OUTSIDE the lock.
        """
        _should_delist = False
        async with self._trade_lock:
            result = await self._close_trade_locked(symbol, reason, exit_price)
            # BUG-16 + race fix: check delist eligibility INSIDE _trade_lock so a
            # concurrent _start_trade for the same symbol cannot sneak in between
            # the check and the removal (old code checked outside the lock).
            if (symbol not in self.symbols
                    and symbol not in self.active_trades
                    and symbol in self.all_symbols):
                self.all_symbols.remove(symbol)
                self._symbol_locks.pop(symbol, None)
                _should_delist = True
        if result is not None:
            await self._send_trade_close_notification(*result)
        if _should_delist:
            try:
                if self.ws_manager:
                    await self.ws_manager.remove_symbols([symbol])
                logger.info(f"🗑️ [delist] {symbol} fully removed after its trade closed")
            except Exception as e:
                logger.debug(f"[delist-cleanup] {symbol}: {e}")
    
    async def _check_active_trades(self, symbol, close_price, high_price=None, low_price=None, candle_open_time=None):
        """
        Check if any active trade needs to be updated/closed.

        GPT.md EXACT replication (Pine lines 159-196, "Peak Profit Tracking"):
          - Peak profit = trade's MAX favourable move from the candle's intraday
            extreme — HIGH for LONG, LOW for SHORT (NOT close price), because real
            exchange limit/stop orders fill at those extremes.
          - WIN = trade's peak reached >= peak_win_pct at ANY point during the trade,
            EVEN IF SL is hit afterwards (mutually-exclusive WIN check runs FIRST).
          - SL  = SL hit AND the trade NEVER reached peak_win_pct (pure loss).
          - SL price itself is the virtual SL (entry ± stoploss_pct), same as GPT.md.

        high_price/low_price fall back to close_price when absent (smart reconnect
        backfill path / older callers) so behaviour stays correct.

        candle_open_time (ms epoch): when it matches the trade's
        trigger_candle_open_time, SL/peak evaluation is SKIPPED — that candle's
        extremes predate the signal (look-ahead guard). last_price still updates.
        """
        # BUG_REPORT #8: guard against malformed high_price/low_price so a
        # non-numeric string from the WS payload doesn't kill candle processing.
        try:
            h = float(high_price) if high_price is not None else close_price
            low = float(low_price) if low_price is not None else close_price
        except (ValueError, TypeError):
            h = low = close_price

        sl_hit = False
        sl_exit_price = None  # GPT.md: SL exits at the SL price, not a random extreme
        async with self._trade_lock:
            trade = self.active_trades.get(symbol)
            if not trade:
                return

            # Look-ahead guard: the trigger candle's high/low formed BEFORE the
            # signal was knowable at its close. Evaluating SL/peak against those
            # extremes peeks at the past — anchor the trade at the trigger close
            # and resume full extreme-based tracking from the NEXT candle.
            if candle_open_time is not None and trade.get('trigger_candle_open_time') == candle_open_time:
                trade['last_price'] = close_price
                return

            is_long = trade['direction'] == 'trigger_long'
            dirty = False

            # Favourable extreme for THIS direction (GPT.md reality of order fills)
            fav = h if is_long else low
            unfav = low if is_long else h   # for SL detection

            # Update last_price for unrealized P&L tracking (in-memory only)
            trade['last_price'] = close_price

            # --- GPT.md STEP 3: update peak profit using favourable extreme ---
            if is_long:
                if fav > trade['peak_price']:
                    trade['peak_price'] = fav
                profit_pct = ((fav - trade['entry_price']) / trade['entry_price']) * 100
            else:
                if fav < trade['peak_price']:
                    trade['peak_price'] = fav
                profit_pct = ((trade['entry_price'] - fav) / trade['entry_price']) * 100

            if profit_pct > trade['peak_profit_pct']:
                trade['peak_profit_pct'] = profit_pct
                trade['peak_time'] = time.time()
                dirty = True

            # --- WIN determination (GPT.md: peak >= peak_win_pct => WIN, SL ke baad bhi) ---
            if not trade['profit_achieved']:
                peak_win = TRADE_CONFIG.get('peak_win_pct', 1.0)
                if trade['peak_profit_pct'] >= peak_win:
                    trade['profit_achieved'] = True
                    trade['tp_time'] = time.time()
                    dirty = True
                    logger.info(f"✅ {symbol} WIN locked! Peak profit {trade['peak_profit_pct']:.2f}% >= {peak_win}%")

            # Peak and last-price changes are checkpointed in the periodic batch
            # instead of committing SQLite once per favorable candle.
            dirty_trades = getattr(self, '_dirty_trades', None)
            if dirty_trades is None:
                dirty_trades = self._dirty_trades = set()
            dirty_trades.add(symbol)

            # --- SL detection using unfavourable extreme (GPT.md: low<=pkStop / high>=pkStop) ---
            # NOTE: WIN check already ran above, so even if SL hits this same candle,
            # a trade that touched peak_win_pct earlier is already marked WIN.
            if is_long and unfav <= trade['stoploss']:
                sl_hit = True
                sl_exit_price = trade['stoploss']
            elif not is_long and unfav >= trade['stoploss']:
                sl_hit = True
                sl_exit_price = trade['stoploss']

        # Send Telegram outside lock to avoid blocking all other trade checks
        if sl_hit:
            await self._close_trade(symbol, 'stoploss', sl_exit_price)
    
    async def process_candle_close(self, symbol, timeframe, close_price, candle_open_time, high_price=None, low_price=None, open_price=None):
        """
        Handle candle close from WebSocket.
        Per-symbol lock prevents concurrent RSI mutation.
        DB lock for signal/state saves.
        Snapshot thread-safe save pattern.

        GPT.md EXACT: high_price/low_price are the candle's intraday extremes.
        Used by _check_active_trades for SL & peak detection (reality of order fills),
        NOT the close price. Falls back to close_price if absent (older data paths).
        open_price: trigger candle's open (kept for WS payload parity; the entry
        rule uses the close price — see _pcc_handle_trade_signal).
        """
        # FIX #6: Track last candle time for health monitoring (monotonic — matches periodic/health checks)
        self._last_candle_time = time.monotonic()

        # BUG-02: delisted symbols with an ACTIVE trade are kept in the WS mapping
        if symbol not in self.symbols:
            await self._pcc_handle_delisted(symbol, timeframe, close_price, candle_open_time, high_price, low_price)
            return

        # BUG-03: partial DB state guard — queue for background retry
        state = self.symbols.get(symbol)
        if state is not None:
            rsi_obj = state.rsi.get(timeframe)
            if rsi_obj is not None and (rsi_obj.avg_gain is None or rsi_obj.avg_loss is None):
                async with self._partial_lock:
                    self._partial_retry[symbol].add(timeframe)
                return

        # RSI update + signal evaluation (under per-symbol lock)
        result = await self._pcc_update_rsi(symbol, timeframe, close_price, candle_open_time)
        if result is None:
            return
        signals, avg_rsi, rsi_values = result

        # Batched timestamp buffer save
        await self._pcc_buffer_timestamp(symbol, timeframe, candle_open_time)

        # Signal dispatch (armed/trigger)
        await self._pcc_handle_signals(symbol, close_price, signals, avg_rsi, rsi_values, candle_open_time, open_price, high_price, low_price)

        # Active trade SL/peak check (5m only) — Performance Fix 1 (Qwen):
        # Only run the heavy _check_active_trades logic if this symbol actually
        # has an open trade. Saves ~600 wasted calls per 5m cycle.
        if timeframe == '5m' and symbol in self.active_trades:
            await self._check_active_trades(symbol, close_price, high_price, low_price, candle_open_time)

    async def _pcc_buffer_timestamp(self, symbol, timeframe, candle_open_time):
        """Buffer candle timestamp for batch DB save (periodic task flushes every 5 min)."""
        self.pending_updates.append((symbol, timeframe, candle_open_time))

    async def _pcc_handle_delisted(self, symbol, timeframe, close_price, candle_open_time, high_price, low_price):
        """BUG-02: delisted symbol with active trade — run SL check."""
        if timeframe == '5m' and symbol in self.active_trades:
            await self._check_active_trades(symbol, close_price, high_price, low_price, candle_open_time)

    async def _pcc_update_rsi(self, symbol, timeframe, close_price, candle_open_time):
        """RSI update + logic evaluation under per-symbol lock.
        Returns (signals, avg_rsi, rsi_values) or None."""
        async with self._symbol_locks[symbol]:
            state = self.symbols.get(symbol)
            if state is None:
                return None
            rsi_value = state.rsi[timeframe].update(close_price)
            if rsi_value is None:
                return None

            rsi_obj = state.rsi[timeframe]
            rsi_state, _ = state.get_rsi_state(timeframe)
            cross_emoji = {2: "🟢↑", 1: "🟢", 0: "⚪", -1: "🔴", -2: "🔴↓"}.get(rsi_state, "❓")
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"✅ {symbol} {timeframe}: RSI={rsi_value:.2f} {cross_emoji} | Price={close_price:.4f} | CandleOpen={candle_open_time} | Count={rsi_obj.count}")

            # M2 FIX: Pine/TV parity — evaluate arm/trigger signals ONLY on 5m close.
            # Higher TFs (15m/1h/4h) only update their RSI smoothing; they must NOT
            # fire signals independently (would make the bot trigger early vs TradingView).
            # Performance Fix 2 (Qwen): update_logic() now returns (signals, avg_rsi, rsi_values)
            # in one pass, avoiding 3x iteration over the 4 TFs.
            # Qwen Issue 1 & 2: We no longer compute snapshot/to_save_dict every candle.
            # Qwen Issue 2: We skip avg_rsi/rsi_values computation for non-5m TFs to save CPU.
            if timeframe == '5m':
                signals, avg_rsi, rsi_values = state.update_logic()
                if signals is None:
                    signals = []
            else:
                signals = []
                avg_rsi = None
                rsi_values = None

            return signals, avg_rsi, rsi_values

    async def _pcc_handle_signals(self, symbol, close_price, signals, avg_rsi, rsi_values, candle_open_time=None, open_price=None, high_price=None, low_price=None):
        """Dispatch armed/trigger signals and save state once per candle."""
        for sig in signals:
            if sig == 'armed_long':
                await self._pcc_handle_armed(symbol, 'long', avg_rsi, rsi_values)
            elif sig == 'armed_short':
                await self._pcc_handle_armed(symbol, 'short', avg_rsi, rsi_values)
            elif sig == 'trigger_long':
                await self._pcc_handle_trade_signal(symbol, 'trigger_long', close_price, avg_rsi, rsi_values, candle_open_time)
            elif sig == 'trigger_short':
                await self._pcc_handle_trade_signal(symbol, 'trigger_short', close_price, avg_rsi, rsi_values, candle_open_time)

            async with self._db_lock:
                await self.db.save_signal(symbol, sig, avg_rsi, rsi_values, commit=False)

        # Single commit for all signals in this candle (was per-signal before)
        if signals:
            async with self._db_lock:
                await self.db.db.commit()

        # Qwen Issue 1: Per-candle snapshot DB save removed.
        # Saving RSI state on EVERY candle close (654 coins * 4 TFs = 2600 writes/5m)
        # was choking the DB lock. We now rely on the 5-min periodic task to save
        # RSI states in a fast batch. If bot crashes, the Super Smart Reconnect
        # (max_missed_candles=500) will fetch missed candles and incrementally
        # update RSI perfectly, so no data is lost.

    async def _pcc_handle_armed(self, symbol, direction, avg_rsi, rsi_values):
        """Send ARM alert with cooldown (Tip 3.1)."""
        _now = time.monotonic()
        _last = self._last_arm_alert.get(symbol)
        if _last is not None and (_now - _last) < self._arm_alert_cooldown:
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"ARM alert for {symbol} skipped (cooldown)")
            return
        self._last_arm_alert[symbol] = _now
        if direction == 'long':
            logger.info(f"🎯 {symbol} ARMED FOR LONG | Avg RSI: {avg_rsi:.2f}")
            await self.tg_arm.alert_armed_long(symbol, avg_rsi, rsi_values)
        else:
            logger.info(f"🎯 {symbol} ARMED FOR SHORT | Avg RSI: {avg_rsi:.2f}")
            await self.tg_arm.alert_armed_short(symbol, avg_rsi, rsi_values)

    async def _pcc_handle_trade_signal(self, symbol, signal, close_price, avg_rsi, rsi_values, candle_open_time=None):
        """Handle trigger_long/trigger_short: close opposite trade, open new.

        Entry = trigger candle's CLOSE. The old OC/2 rule ((C+L)/2 long,
        (C+H)/2 short on big candles) was a retrospective fill: after the close
        confirms the signal there is no guarantee price revisits the midpoint,
        so backtests filled at prices the live market never offered.
        """
        c = float(close_price)
        entry_price = c

        if signal == 'trigger_long':
            logger.info(f"🚀 {symbol} LONG TRIGGERED! | Entry: {entry_price:.8f} | Avg RSI: {avg_rsi:.2f}")
        else:
            logger.info(f"💀 {symbol} SHORT TRIGGERED! | Entry: {entry_price:.8f} | Avg RSI: {avg_rsi:.2f}")


        # Persist trade state before touching the external Telegram API. This keeps
        # lifecycle/SL tracking correct during Telegram retries or outages.
        _deferred_close = None
        async with self._trade_lock:
            existing = self.active_trades.get(symbol)
            if existing and existing['direction'] in ('trigger_short', 'trigger_long'):
                _close_reason = 'direction_change' if existing['direction'] != signal else 're_entry'
                _deferred_close = await self._close_trade_locked(symbol, _close_reason, close_price)
            trade = await self._start_trade(symbol, signal, entry_price, trigger_candle_open_time=candle_open_time)

        if _deferred_close is not None:
            self._track_notification_task(
                self._send_trade_close_notification(*_deferred_close),
                f"trade-close:{symbol}"
            )
        if trade is None:
            logger.error(f"{symbol}: trade persistence failed; trigger alert suppressed")
            return

        self._track_notification_task(
            self._send_trigger_notification(
                symbol, signal, avg_rsi, rsi_values, c, entry_price,
                trade['start_time']
            ),
            f"trigger-alert:{symbol}"
        )

    # ==========================================
    # AUTO ENLIST / DELIST
    # ==========================================

    async def _fetch_new_symbol(self, symbol):
        """Fetch OHLCV and initialize RSI for a single new symbol.
        Returns True on success, False on failure.
        """
        semaphore = asyncio.Semaphore(FETCH_CONFIG['max_concurrent'])
        tasks = [
            self.fetch_ohlcv(symbol, tf, semaphore, FETCH_CONFIG['candle_limit'])
            for tf in TIMEFRAMES
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        candle_data = {}
        for result in results:
            if isinstance(result, Exception):
                logger.warning(f"[enlist] {symbol}: fetch error: {result}")
                return False
            sym, tf, closes, last_ts, open_times, _highs, _lows = result
            if closes is None:
                logger.warning(f"[enlist] {symbol}: no data for {tf}")
                return False
            candle_data[tf] = (closes, open_times, last_ts)

        # Initialize RSI state
        state = SymbolState(symbol)
        for tf in TIMEFRAMES:
            closes, open_times, last_ts = candle_data[tf]
            state.rsi[tf].initialize_from_candles(closes)

        # Pine-exact chronological replay (same logic as initial_fetch):
        # reconstruct the exact armed state from the full history so coins
        # that armed mid-history but never triggered are NOT missed.
        replay_data = {tf: {'closes': candle_data[tf][0], 'open_times': candle_data[tf][1]}
                       for tf in TIMEFRAMES}
        armed_long, armed_short = self._replay_armed_state(symbol, replay_data)
        if armed_long:
            state.ready_for_long = True
            state.ready_for_short = False
            logger.info(f"🟢 [enlist] {symbol} PRE-ARMED FOR LONG (history replay)")
        elif armed_short:
            state.ready_for_short = True
            state.ready_for_long = False
            logger.info(f"🔴 [enlist] {symbol} PRE-ARMED FOR SHORT (history replay)")

        # BUG #15 FIX: install the symbol lock FIRST, then publish the state
        # under that lock. Otherwise a concurrent WS callback (which the caller
        # already updated symbol_mapping for) can read a half-initialised entry.
        if symbol not in self._symbol_locks:
            self._symbol_locks[symbol] = asyncio.Lock()
        async with self._symbol_locks[symbol]:
            self.symbols[symbol] = state

        # BUG-08: honour the documented lock order (was: unlocked writes whose
        # commit() could commit another coroutine's half-written batch).
        async with self._db_lock:
            await self.db.save_symbol_state(state)
        ts_updates = []
        for tf in TIMEFRAMES:
            _, _, last_ts = candle_data[tf]
            if last_ts is not None:
                ts_updates.append((symbol, tf, last_ts))
        if ts_updates:
            async with self._db_lock:
                await self.db.save_candle_timestamps_batch(ts_updates)

        logger.info(f"✅ [enlist] {symbol} initialized successfully")
        return True
    async def _retry_partial_symbols(self):
        """Retry fetching the missing timeframes for symbols in _partial_retry.
        Called from the periodic task. A successful retry activates the symbol;
        symbols that keep failing stay queued for the next cycle (not dropped).

        BUG-01 + BUG-09 (merged from bugfix_patches.py):
          - Fetch EVERY timeframe that is not currently initialized (all 4 for
            a deleted state), not just missing_tfs. Initial_fetch deletes the
            whole SymbolState on partial failure, losing successful TFs too.
          - Merge instead of wholesale replace so entries queued DURING this
            cycle (e.g. by the BUG-03 guard) are not silently dropped.
        """
        async with self._partial_lock:
            if not self._partial_retry:
                return
            queue = [(symbol, set(missing_tfs))
                     for symbol, missing_tfs in self._partial_retry.items()]

        semaphore = asyncio.Semaphore(FETCH_CONFIG['max_concurrent'])
        activated = []
        retry_results = {}

        for symbol, missing_tfs in queue:
            # BUG-01: fetch every TF that is not currently initialized.
            existing_state = self.symbols.get(symbol)
            if existing_state is None:
                tfs_to_fetch = set(TIMEFRAMES)
            else:
                tfs_to_fetch = {tf for tf in TIMEFRAMES
                                if (existing_state.rsi[tf].avg_gain is None
                                    or existing_state.rsi[tf].avg_loss is None)}
                tfs_to_fetch |= set(missing_tfs)
            if not tfs_to_fetch:
                activated.append(symbol)
                retry_results[symbol] = (set(), set(missing_tfs))
                continue

            tasks = [self.fetch_ohlcv(symbol, tf, semaphore, FETCH_CONFIG['candle_limit'])
                     for tf in tfs_to_fetch]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            success_tfs = set()
            new_candle_data = {}
            for result in results:
                if isinstance(result, Exception):
                    continue
                sym, tf, closes, last_ts, open_times, _highs, _lows = result
                if closes is None:
                    continue
                success_tfs.add(tf)
                new_candle_data[tf] = (closes, open_times)

            if success_tfs == tfs_to_fetch:
                # All target TFs now available — activate the symbol
                async with self._symbol_locks[symbol]:
                    if symbol not in self.symbols:
                        self.symbols[symbol] = SymbolState(symbol)
                    state = self.symbols[symbol]
                    for tf, (closes, _) in new_candle_data.items():
                        state.rsi[tf].initialize_from_candles(closes)
                    snapshot = state.to_save_dict()
                # BUG-01: persist immediately so a restart before the periodic
                # save doesn't lose the freshly-initialized state.
                async with self._db_lock:
                    await self.db.save_symbol_state(snapshot)
                ts_updates = [(symbol, tf, new_candle_data[tf][1][-1])
                              for tf in success_tfs if new_candle_data[tf][1]]
                if ts_updates:
                    async with self._db_lock:
                        await self.db.save_candle_timestamps_batch(ts_updates)
                activated.append(symbol)
            retry_results[symbol] = (set(tfs_to_fetch), success_tfs)

        async with self._partial_lock:
            # BUG-09: update only the TFs this retry actually proved successful.
            # Do not pop whole symbols blindly: another coroutine may have queued
            # extra TFs for the same symbol while this cycle was fetching.
            for sym, (attempted_tfs, success_tfs) in retry_results.items():
                remaining = set(self._partial_retry.get(sym, set()))
                remaining |= (attempted_tfs - success_tfs)
                remaining -= success_tfs
                if remaining:
                    self._partial_retry[sym] = remaining
                else:
                    self._partial_retry.pop(sym, None)

        if activated:
            logger.info(f"🔄 [retry] {len(activated)} symbols recovered from partial fetch: {[s.split('/')[0] for s in activated[:5]]}")
        still_missing_count = sum(
            1 for attempted_tfs, success_tfs in retry_results.values()
            if attempted_tfs - success_tfs
        )
        if still_missing_count:
            logger.debug(f"[retry] {still_missing_count} symbols still incomplete, will retry next cycle")

    async def _delist_symbol(self, symbol):
        """Clean up a delisted symbol. Returns True if had active trade."""
        has_active_trade = symbol in self.active_trades

        # Remove RSI state
        self.symbols.pop(symbol, None)

        # Delete from DB (under _db_lock — delete_symbol_state commits internally,
        # which could otherwise commit another coroutine's half-written batch)
        try:
            async with self._db_lock:
                await self.db.delete_symbol_state(symbol)
        except Exception as e:
            logger.warning(f"[delist] DB cleanup error for {symbol}: {e}")

        if has_active_trade:
            # Keep in all_symbols (preserving order) for price monitoring of active trade
            logger.warning(f"⚠️ [delist] {symbol} removed from tracking but has active trade - keeping for price monitoring")
        else:
            self._symbol_locks.pop(symbol, None)
            if symbol in self.all_symbols:
                self.all_symbols.remove(symbol)
            logger.info(f"🗑️ [delist] {symbol} removed from tracking")

        return has_active_trade

    async def check_symbol_changes(self):
        """Daily check for new/removed Binance Futures USDT pairs.
        Returns (enlisted, delisted, delisted_with_trades) symbol lists.
        """
        old_symbols = set(self.all_symbols)

        try:
            await self.fetch_symbols()
        except Exception as e:
            logger.error(f"[enlist] Failed to fetch symbols: {e}")
            return [], [], []

        # BUG-04: reject a suspicious shrink (>50%) — one bad API response must
        # not mass-delist every symbol and wipe their DB state.
        if old_symbols and len(self.all_symbols) < len(old_symbols) * 0.5:
            logger.error(
                f"🛑 [delist-guard] New symbol list ({len(self.all_symbols)}) is "
                f"<50% of previous ({len(old_symbols)}) — likely an API glitch. "
                f"Keeping the old list; will retry on the next daily cycle."
            )
            self.all_symbols = sorted(old_symbols)
            return [], [], []

        new_symbols_set = set(self.all_symbols) - old_symbols
        removed_symbols_set = old_symbols - set(self.all_symbols)

        if not new_symbols_set and not removed_symbols_set:
            logger.info("📋 No symbol changes detected")
            return [], [], []

        logger.info(f"📋 Symbol changes: +{len(new_symbols_set)} new, -{len(removed_symbols_set)} removed")

        # Process new symbols
        enlisted = []
        for symbol in sorted(new_symbols_set):
            try:
                success = await self._fetch_new_symbol(symbol)
                if success:
                    enlisted.append(symbol)
            except Exception as e:
                logger.error(f"[enlist] Failed to init {symbol}: {e}")

        # Process removed symbols
        delisted = []
        delisted_with_trades = []
        for symbol in sorted(removed_symbols_set):
            try:
                has_trade = await self._delist_symbol(symbol)
                delisted.append(symbol)
                if has_trade:
                    delisted_with_trades.append(symbol)
            except Exception as e:
                logger.error(f"[delist] Failed to cleanup {symbol}: {e}")

        if enlisted:
            logger.info(f"✅ Enlisted {len(enlisted)} symbols: {[s.split('/')[0] for s in enlisted]}")
        if delisted:
            logger.info(f"🗑️ Delisted {len(delisted)} symbols: {[s.split('/')[0] for s in delisted]}")

        return enlisted, delisted, delisted_with_trades

    async def _send_enlist_delist_notification(self, enlisted, delisted, delisted_with_trades):
        """Send Telegram summary of symbol changes."""
        if not enlisted and not delisted:
            return

        msg = "📋 <b>SYMBOL LIST UPDATE</b>\n"
        msg += "━━━━━━━━━━━━━━━━━━━\n"

        if enlisted:
            msg += f"\n✅ <b>Enlisted ({len(enlisted)}):</b>\n"
            for sym in enlisted:
                short = sym.split('/')[0]
                msg += f"  • {short}/USDT\n"

        if delisted:
            msg += f"\n❌ <b>Delisted ({len(delisted)}):</b>\n"
            for sym in delisted:
                short = sym.split('/')[0]
                trade_marker = " ⚠️ (active trade)" if sym in delisted_with_trades else ""
                msg += f"  • {short}/USDT{trade_marker}\n"

        if delisted_with_trades:
            msg += "\n⚠️ <b>Active trades on delisted symbols will continue to be monitored for stoploss.</b>\n"

        msg += "\n━━━━━━━━━━━━━━━━━━━\n"
        msg += f"⏰ {datetime.now(timezone.utc).strftime('%H:%M')} UTC\n"
        msg += f"📊 Total tracking: {len(self.symbols)} symbols"

        await self.tg_trigger.send_message(msg)

    def _request_ws_restart(self):
        """Signal the WebSocket loop to restart with current self.all_symbols.
        
        NOTE: Dynamic add_symbols/remove_symbols is now the primary mechanism
        for auto enlist/delist. This method remains as a manual/emergency
        fallback for full stream restart if dynamic addition fails.
        """
        self._ws_should_restart = True
        if self.ws_manager:
            self.ws_manager.stop()

    async def _on_ws_permanent_stop(self, timeframe, attempts, window_seconds):
        """BUG #8 FIX: Telegram alert when a timeframe stream gives up after
        too many reconnects in the sliding window. Without this, a flaky network
        could silently kill a timeframe and the bot would keep running blind.
        GLMbug M2: force a full WS restart so the dead timeframe is recreated
        instead of staying dead while the other 3 run on stale RSI data."""
        try:
            await self.tg_trigger.send_message(
                f"🚨 <b>WEBSOCKET STREAM STOPPED</b>\n"
                f"━━━━━━━━━━━━━━━━━━━\n"
                f"⏱️ Timeframe: <b>{timeframe}</b>\n"
                f"🔁 Reconnects: <b>{attempts}</b> in {window_seconds}s window\n"
                f"🔄 Triggering full WebSocket restart to recover...\n"
                f"━━━━━━━━━━━━━━━━━━━\n"
                f"⏰ {datetime.now(timezone.utc).strftime('%H:%M')} UTC"
            )
        except Exception as e:
            logger.error(f"Failed to send permanent-stop alert: {e}")
        # GLMbug M2: force full restart so the dead TF is recreated.
        self._ws_should_restart = True
        if self.ws_manager:
            self.ws_manager.stop()

    async def start_websocket(self):
        """Start WebSocket streams with automatic restart capability."""
        while True:
            logger.info("\n🌐 Starting WebSocket streams...")

            symbol_mapping = build_symbol_mapping(self.all_symbols)
            logger.info(f"📋 Symbol mapping built: {len(symbol_mapping)} symbols")

            self.ws_manager = WebSocketManager(
                self.process_candle_close, symbol_mapping,
                reconnect_callback=self.smart_reconnect_fetch,
                on_permanent_stop=self._on_ws_permanent_stop,
            )
            symbols_by_tf = {tf: self.all_symbols for tf in TIMEFRAMES}
            await self.ws_manager.start(symbols_by_tf)

            # ws_manager.start() returned — either stop was requested or streams died
            if self._ws_should_restart and not self._shutting_down:
                self._ws_should_restart = False
                logger.info("🔄 Restarting WebSocket with updated symbol list...")
                await asyncio.sleep(1)  # Brief pause for cleanup
                continue
            else:
                # Permanent stop (bot shutdown or fatal error)
                break
    
    def print_status(self):
        """Print current bot status"""
        armed_long = sum(1 for s in self.symbols.values() if s.ready_for_long)
        armed_short = sum(1 for s in self.symbols.values() if s.ready_for_short)
        
        logger.info(f"📊 Status: {len(self.symbols)} symbols | Armed LONG: {armed_long} | Armed SHORT: {armed_short}")
        
        if self.ws_manager:
            try:
                stats = self.ws_manager.get_stats(reset_interval=True)
                for tf, stat in stats.items():
                    interval = stat['candle_closes_interval']
                    if interval == 0:
                        continue
                    status = "🟢" if stat['connected'] else "🔴"
                    unique = stat['unique_symbols_interval']
                    logger.info(
                        f"   {status} {tf}: {interval} candles (last 5m) | "
                        f"{unique} unique symbols | "
                        f"{stat['reconnects']} reconnects"
                    )
            except Exception:
                pass  # ws_manager may be mid-restart
    
    async def close(self):
        """Cleanup all resources with individual error handling per step.

        BUG-10: stop/drain WebSocket before taking final RSI/timestamp snapshots
        so no late candle callback mutates in-memory state after the shutdown save.
        Snapshots are taken under per-symbol locks, then written under _db_lock
        only (documented lock-order rule).
        """
        self._shutting_down = True
        self._health_phase = 'stopping'

        # 0. Stop WebSocket first; await async drain support when available.
        try:
            if self.ws_manager:
                stop_and_drain = getattr(self.ws_manager, 'stop_and_drain', None)
                if stop_and_drain is not None:
                    await stop_and_drain()
                else:
                    self.ws_manager.stop()
        except Exception as e:
            logger.warning(f"Error stopping WebSocket: {e}")

        # 1. Save RSI states for zero-data-loss shutdowns (BUG-10).
        try:
            if self.db and self.db.db and self.symbols:
                snapshots = []
                for symbol in list(self.symbols.keys()):
                    state = self.symbols.get(symbol)
                    if state is None:
                        continue
                    async with self._symbol_locks[symbol]:
                        snapshots.append(state.to_save_dict())
                async with self._db_lock:
                    await self.db.save_symbol_states_batch(snapshots)
                logger.info(f"💾 [shutdown] Saved RSI states for {len(snapshots)} symbols")
        except Exception as e:
            logger.warning(f"[shutdown] RSI state save failed: {e}")
        # 1a. Flush noncritical active-trade peak/last-price checkpoints before
        # the database is closed. Opens/closes remain immediately durable.
        try:
            await self._flush_dirty_trades()
        except Exception as e:
            logger.warning(f"[shutdown] Active trade checkpoint failed: {e}")

        # 1b. Let already-started trigger/close notifications finish before their
        # Telegram sessions are closed; cancel only after a bounded wait.
        notification_tasks = set(getattr(self, '_notification_tasks', set()))
        if notification_tasks:
            done, pending = await asyncio.wait(notification_tasks, timeout=10)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                try:
                    task.result()
                except asyncio.CancelledError:
                    pass
                except Exception as e:
                    logger.warning(f"[shutdown] Notification task failed: {e}")

        # 0a. Stop stats HTTP server (Tip 7.3)
        try:
            if self._stats_server is not None:
                await self._stats_server.stop()
                self._stats_server = None
        except Exception as e:
            logger.debug(f"Error stopping stats server: {e}")
        # 2. Save pending updates (FIX #4: Acquire lock to prevent race condition)
        try:
            async with self._db_lock:
                if self.db and self.db.db and self.pending_updates:
                    await self.db.save_candle_timestamps_batch(self.pending_updates)
                    self.pending_updates.clear()
        except Exception as e:
            logger.debug(f"Error saving pending: {e}")
        
        # 3. WebSocket already stopped before final snapshots.
        
        # 4. Close both Telegram sessions
        try:
            await self.tg_arm.close()
        except Exception as e:
            logger.warning(f"Error closing ARM Telegram: {e}")
        try:
            await self.tg_trigger.close()
        except Exception as e:
            logger.warning(f"Error closing TRIGGER Telegram: {e}")
        if self.tg_close is not self.tg_trigger:
            try:
                await self.tg_close.close()
            except Exception as e:
                logger.warning(f"Error closing CLOSE Telegram: {e}")
        
        # 5. Close exchange (+ our custom aiohttp session if still open)
        try:
            if self.exchange:
                await self.exchange.close()
        except Exception as e:
            logger.warning(f"Error closing exchange: {e}")
        try:
            if self._exchange_session is not None and not self._exchange_session.closed:
                await self._exchange_session.close()
            self._exchange_session = None
        except Exception as e:
            logger.warning(f"Error closing exchange session: {e}")
        
        # 6. Close database
        try:
            if self.db:
                await self.db.close()
        except Exception as e:
            logger.warning(f"Error closing database: {e}")
        
        logger.info("✅ Bot shutdown complete!")


# ==========================================
# MAIN
# ==========================================
async def main():
    bot = RSITrackerBot()
    
    try:
        logger.info("🚀 Starting bot...")
        await bot.init()

        print(f"""
╔════════════════════════════════════════════════════════════╗
║           RSI TRACKER BOT - Binance Futures                ║
║           ─────────────────────────────────────            ║
║  • {len(bot.all_symbols)} Coins Tracking                                      ║
║  • 4 Timeframes: 5m, 15m, 1h, 4h                          ║
║  • Incremental RSI (Wilder's Method)                       ║
║  • Smart Reconnect (No full re-fetch)                      ║
║  • SQLite + WAL (Thread-Safe)                              ║
║  • Telegram Alerts (With Backpressure)                     ║
╚════════════════════════════════════════════════════════════╝
        """)
        
        bot._health_phase = 'syncing'
        await bot.load_saved_states()
        await bot.load_active_trades()
        
        timestamps = await bot.db.load_candle_timestamps()
        if timestamps:
            await bot.smart_reconnect_fetch()
        else:
            await bot.initial_fetch()
        
        # Check if any symbols already meet arming condition after historical data load
        await bot.check_startup_arming()
        bot._health_phase = 'ready'
        
        bot.print_status()
        
        # Prevent the first periodic cycle from immediately re-running symbol check
        bot._last_enlist_check_date = datetime.now(timezone.utc).strftime('%Y-%m-%d')
        
        logger.info("\n" + "="*50)
        logger.info("🌐 LIVE MODE - Monitoring candle closes...")
        logger.info("="*50 + "\n")
        
        async def periodic_tasks():
            while True:
                try:
                    await asyncio.sleep(300)
                except asyncio.CancelledError:
                    break

                # --- Job 1: Retry partial-fetch symbols ---
                try:
                    await bot._retry_partial_symbols()
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    logger.error(f"Periodic [partial_retry] failed: {e}", exc_info=True)

                # --- Job 2: Daily symbol enlist/delist check (UTC midnight) ---
                try:
                    today = datetime.now(timezone.utc).strftime('%Y-%m-%d')
                    if bot._last_enlist_check_date != today:
                        bot._last_enlist_check_date = today
                        enlisted, delisted, delisted_with_trades = await bot.check_symbol_changes()
                        if enlisted or delisted:
                            await bot._send_enlist_delist_notification(enlisted, delisted, delisted_with_trades)
                            # Dynamic addition: add new symbols WITHOUT restarting existing streams
                            # 450+ coins continue receiving data uninterrupted
                            if enlisted and bot.ws_manager:
                                await bot.ws_manager.add_symbols(enlisted)
                            # Remove delisted symbols from WebSocket tracking (skip those with active trades)
                            delisted_no_trades = [s for s in delisted if s not in delisted_with_trades]
                            if delisted_no_trades and bot.ws_manager:
                                await bot.ws_manager.remove_symbols(delisted_no_trades)
                            # Only fall back to full restart if delisted symbols have active trades
                            # (they need to stay in symbol_mapping for price monitoring)
                            if delisted_with_trades:
                                logger.info(f"🔄 {len(delisted_with_trades)} delisted symbols have active trades, keeping in tracking")
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    logger.error(f"Periodic [symbol_check] failed: {e}", exc_info=True)

                # --- Job 3: Print status ---
                try:
                    bot.print_status()
                except Exception as e:
                    logger.error(f"Periodic [print_status] failed: {e}", exc_info=True)

                # --- Job 4: Prune stale symbol locks ---
                # BUG-15: prune _symbol_locks for symbols that are no longer
                # tracked (not in self.symbols), not monitored (not in
                # all_symbols), and have no open trade. Prevents unbounded
                # defaultdict growth over long uptimes with many delistings.
                try:
                    if bot._symbol_locks:
                        keep = set(bot.symbols) | set(bot.all_symbols) | set(bot.active_trades)
                        stale = [s for s in bot._symbol_locks if s not in keep]
                        for s in stale:
                            bot._symbol_locks.pop(s, None)
                        if stale:
                            logger.debug(f"🧹 [prune] Removed {len(stale)} stale symbol locks")
                except Exception as e:
                    logger.error(f"Periodic [lock_prune] failed: {e}", exc_info=True)

                # --- Job 5: Flush pending candle timestamps ---
                # FIX (Point 8): clear ONLY the saved prefix AFTER the write
                # succeeds. Previously the list was cleared before the save, so
                # a failed write silently dropped the batch (no retry, and the
                # next reconnect re-fetched from stale timestamps). Removing by
                # count keeps entries appended by callbacks during the await.
                try:
                    async with bot._db_lock:
                        updates = bot.pending_updates.copy()
                        if updates:
                            await bot.db.save_candle_timestamps_batch(updates)
                            del bot.pending_updates[:len(updates)]
                            bot.batch_counter = 0
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    logger.error(f"Periodic [timestamp_flush] failed: {e}", exc_info=True)

                # --- Job 6: Batch save RSI states (every 5 min) ---
                # These are restart-recovery data — batched to cut DB writes.
                try:
                    now_t = time.monotonic()
                    if now_t - bot._last_rsi_state_save >= bot._rsi_state_save_interval:
                        bot._last_rsi_state_save = now_t
                        # GLMbug M1: snapshot under per-symbol locks FIRST, then do
                        # all DB writes under _db_lock only. Never hold _db_lock
                        # while waiting for _symbol_locks (documented lock-order rule).
                        snapshots = []
                        for symbol in list(bot.symbols.keys()):
                            state = bot.symbols.get(symbol)
                            if state is None:
                                continue
                            async with bot._symbol_locks[symbol]:
                                snapshots.append(state.to_save_dict())
                        async with bot._db_lock:
                            await bot.db.save_symbol_states_batch(snapshots)
                        logger.debug("💾 RSI states saved to DB (5-min snapshot)")
                        await bot._flush_dirty_trades()
                        # Tip 2.3: Periodic WAL checkpoint to keep WAL file bounded
                        try:
                            async with bot._db_lock:
                                await bot.db.db.execute("PRAGMA wal_checkpoint(PASSIVE)")
                        except Exception as e:
                            logger.debug(f"WAL checkpoint failed: {e}")
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    logger.error(f"Periodic [rsi_save] failed: {e}", exc_info=True)

                # --- Job 7: Reports (daily/weekly/monthly + retry pending) ---
                try:
                    await bot.reporter.check_and_send_reports()
                    await bot.reporter.retry_pending_batch_reports()
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    logger.error(f"Periodic [reports] failed: {e}", exc_info=True)

                # --- Job 8: Prune old signal_history (once per day) ---
                # FIX #7: Uses idx_signal_history_timestamp index for fast DELETE
                try:
                    today_prune = datetime.now(timezone.utc).strftime('%Y-%m-%d')
                    if bot._last_prune_date != today_prune:
                        bot._last_prune_date = today_prune
                        cutoff = (datetime.now(timezone.utc) - timedelta(days=90)).isoformat()
                        async with bot._db_lock:
                            await bot.db.db.execute('DELETE FROM signal_history WHERE timestamp < ?', (cutoff,))
                            await bot.db.db.commit()
                        logger.debug("🧹 Pruned signal_history older than 90 days")
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    logger.error(f"Periodic [signal_prune] failed: {e}", exc_info=True)

                # --- Job 9: Health monitoring (stall detection) ---
                # FIX #6: check if bot stalled (no candles for 5+ min)
                try:
                    now_health = time.monotonic()
                    idle_seconds = now_health - bot._last_candle_time
                    if idle_seconds > 300:  # 5 min no candles = STALLED
                        logger.error(f"🚨 BOT STALLED! No candle processed for {idle_seconds:.0f}s")
                        try:
                            await bot.tg_trigger.send_message(
                                f"🚨 <b>BOT HEALTH ALERT</b>\n"
                                f"━━━━━━━━━━━━━━━━━━━\n"
                                f"⏱️ No candles processed for <b>{idle_seconds:.0f}s</b>\n"
                                f"📊 Symbols tracked: <b>{len(bot.symbols)}</b>\n"
                                f"💀 Possible causes: WebSocket disconnect, rate limit, crash\n"
                                f"━━━━━━━━━━━━━━━━━━━\n"
                                f"⏰ {datetime.now(timezone.utc).strftime('%H:%M')} UTC"
                            )
                        except Exception:
                            pass
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    logger.error(f"Periodic [health] failed: {e}", exc_info=True)

                # --- Job 10: Heartbeat (every 6 hours) ---
                try:
                    now_hb = time.monotonic()
                    if now_hb - bot._last_heartbeat_time > 21600:  # 6 hours
                        armed_long = sum(1 for s in bot.symbols.values() if s.ready_for_long)
                        armed_short = sum(1 for s in bot.symbols.values() if s.ready_for_short)
                        active_count = len(bot.active_trades)
                        idle_s = now_hb - bot._last_candle_time
                        result = await bot.tg_arm.send_message(
                            f"💚 <b>BOT ALIVE</b>\n"
                            f"━━━━━━━━━━━━━━━━━━━\n"
                            f"📊 Tracking: <b>{len(bot.symbols)}</b> symbols\n"
                            f"🟢 Armed LONG: <b>{armed_long}</b>\n"
                            f"🔴 Armed SHORT: <b>{armed_short}</b>\n"
                            f"📈 Active Trades: <b>{active_count}</b>\n"
                            f"⏱️ Last candle: <b>{idle_s:.0f}s</b> ago\n"
                            f"━━━━━━━━━━━━━━━━━━━\n"
                            f"⏰ {datetime.now(timezone.utc).strftime('%H:%M')} UTC"
                        )
                        # Only advance timer on successful send (so we retry on failure)
                        if result is not None:
                            bot._last_heartbeat_time = now_hb
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    logger.error(f"Periodic [heartbeat] failed: {e}", exc_info=True)
        
        bot.tg_arm.ensure_retry_worker()
        bot.tg_trigger.ensure_retry_worker()
        bot.tg_close.ensure_retry_worker()

        # Bug #7: Graceful shutdown on SIGTERM/SIGINT
        loop = asyncio.get_running_loop()
        _shutdown = asyncio.Event()

        def _request_shutdown():
            if not _shutdown.is_set():
                logger.info("\n📥 Shutdown signal received, initiating graceful shutdown...")
                _shutdown.set()

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, _request_shutdown)
            except (NotImplementedError, RuntimeError):
                signal.signal(sig, lambda s, f: _request_shutdown())

        async def _wait_shutdown():
            await _shutdown.wait()

        ws_task = asyncio.create_task(bot.start_websocket())
        periodic_task = asyncio.create_task(periodic_tasks())
        shutdown_task = asyncio.create_task(_wait_shutdown())

        done, pending = await asyncio.wait(
            [ws_task, periodic_task, shutdown_task],
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        # Re-raise exception if a main task crashed (not shutdown_task)
        for task in done:
            if task is shutdown_task:
                continue
            if not task.cancelled():
                exc = task.exception()
                if exc:
                    raise exc
        
    except asyncio.CancelledError:
        logger.info("\n⏹️ Shutting down (cancelled)...")
    except KeyboardInterrupt:
        logger.info("\n⏹️ Shutting down...")
    except Exception as e:
        logger.error(f"❌ Fatal error: {e}", exc_info=True)
        sys.exit(1)
    finally:
        await bot.close()


if __name__ == "__main__":
    if sys.platform != 'win32':
        try:
            import uvloop
            uvloop.install()
        except ImportError:
            pass
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
