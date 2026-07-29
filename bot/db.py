# ============================================
# DATABASE MANAGER - aiosqlite (Thread-Safe Async)
# Extracted from main.py (Tip 5.1: pragmatic split)
# ============================================

import logging
import aiosqlite
from datetime import datetime, timezone
from collections import defaultdict

from config import DATABASE_CONFIG, TIMEFRAMES

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Async SQLite with WAL mode - Thread-safe"""

    def __init__(self, db_path=None):
        self.db_path = db_path or DATABASE_CONFIG['path']
        self.db = None

    async def connect(self):
        """Async connection with WAL mode"""
        self.db = await aiosqlite.connect(self.db_path)
        self.db.row_factory = aiosqlite.Row

        if DATABASE_CONFIG['wal_mode']:
            await self.db.execute("PRAGMA journal_mode=WAL")
            await self.db.execute("PRAGMA synchronous=NORMAL")
            await self.db.execute("PRAGMA cache_size=-10000")
            # Lightweight performance tuning (no external DB needed):
            # temp_store=MEMORY  -> temp tables/sorts in RAM, not disk
            # mmap_size=256MB    -> memory-mapped I/O for reads, far less disk hits
            await self.db.execute("PRAGMA temp_store=MEMORY")
            await self.db.execute("PRAGMA mmap_size=268435456")

        # Integrity check: catch corruption from power loss / disk errors early.
        # VACUUM only reclaims free space — it does NOT repair corrupt pages.
        # Trading on a corrupt DB silently loses trade state, so: back up the
        # file for forensics and refuse to start. The bot will re-init from
        # the exchange on the next clean start.
        cursor = await self.db.execute("PRAGMA integrity_check")
        row = await cursor.fetchone()
        if row and row[0] != 'ok':
            logger.error(f"⚠️ Database integrity check FAILED: {row[0]}")
            backup_path = f"{self.db_path}.corrupt.{int(datetime.now(timezone.utc).timestamp())}"
            try:
                await self.db.close()
                import shutil
                shutil.copy2(self.db_path, backup_path)
                logger.error(f"Corrupt database backed up to {backup_path}")
            except Exception as e:
                logger.error(f"Could not back up corrupt database: {e}")
            raise RuntimeError(
                f"Database {self.db_path} failed integrity check ({row[0]}). "
                f"Backed up to {backup_path}. Delete or restore it, then restart."
            )
        logger.debug("Database integrity check passed")

        # Create tables
        await self.db.execute('''
            CREATE TABLE IF NOT EXISTS rsi_states (
                symbol TEXT,
                timeframe TEXT,
                avg_gain REAL,
                avg_loss REAL,
                prev_close REAL,
                count INTEGER,
                ready_for_long INTEGER DEFAULT 0,
                ready_for_short INTEGER DEFAULT 0,
                total_gain REAL DEFAULT 0,
                total_loss REAL DEFAULT 0,
                prev_rsi REAL,
                last_update TEXT,
                PRIMARY KEY (symbol, timeframe)
            )
        ''')

        # Add columns if upgrading from old schema - check existence first
        # GLMbug L2: validate column names against an allowlist before interpolating.
        cursor = await self.db.execute("PRAGMA table_info(rsi_states)")
        existing_cols = {row[1] for row in await cursor.fetchall()}

        _RSI_ALLOWED_COLUMNS = {
            'total_gain': 'REAL DEFAULT 0',
            'total_loss': 'REAL DEFAULT 0',
            'prev_rsi': 'REAL',
        }
        for col, col_type in _RSI_ALLOWED_COLUMNS.items():
            if col not in existing_cols:
                await self.db.execute(f'ALTER TABLE rsi_states ADD COLUMN {col} {col_type}')

        await self.db.execute('''
            CREATE TABLE IF NOT EXISTS candle_timestamps (
                symbol TEXT,
                timeframe TEXT,
                last_candle_time INTEGER,
                last_update TEXT,
                PRIMARY KEY (symbol, timeframe)
            )
        ''')

        await self.db.execute('''
            CREATE TABLE IF NOT EXISTS signal_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT,
                signal_type TEXT,
                avg_rsi REAL,
                rsi_5m REAL,
                rsi_15m REAL,
                rsi_1h REAL,
                rsi_4h REAL,
                timestamp TEXT,
                signal_date TEXT
            )
        ''')

        # Migration: add signal_date column if upgrading from old schema
        cursor = await self.db.execute("PRAGMA table_info(signal_history)")
        existing_sh_cols = {row[1] for row in await cursor.fetchall()}
        if 'signal_date' not in existing_sh_cols:
            await self.db.execute('ALTER TABLE signal_history ADD COLUMN signal_date TEXT')
            # Backfill existing rows from timestamp prefix
            await self.db.execute("UPDATE signal_history SET signal_date = substr(timestamp, 1, 10) WHERE signal_date IS NULL")


        await self.db.execute('''
            CREATE TABLE IF NOT EXISTS active_trades (
                symbol TEXT PRIMARY KEY,
                direction TEXT,
                entry_price REAL,
                stoploss REAL,
                profit_target REAL,
                peak_price REAL,
                peak_profit_pct REAL,
                profit_achieved INTEGER,
                start_time REAL,
                tp_time REAL,
                peak_time REAL,
                trigger_msg_id INTEGER,
                last_price REAL DEFAULT 0,
                trigger_candle_open_time INTEGER
            )
        ''')

        # Migration: add last_price column if upgrading from old schema
        # GLMbug L2: validated against allowlist.
        cursor = await self.db.execute("PRAGMA table_info(active_trades)")
        existing_cols = {row[1] for row in await cursor.fetchall()}
        if 'last_price' not in existing_cols:
            await self.db.execute('ALTER TABLE active_trades ADD COLUMN last_price REAL DEFAULT 0')
        # Migration: trigger_candle_open_time (look-ahead guard). NULL on legacy
        # rows → live path treats NULL as "no skip", preserving old behaviour.
        if 'trigger_candle_open_time' not in existing_cols:
            await self.db.execute('ALTER TABLE active_trades ADD COLUMN trigger_candle_open_time INTEGER')

        # FIX #7: Index for efficient signal_history pruning (daily cleanup of >90 day old data)
        await self.db.execute('''
            CREATE INDEX IF NOT EXISTS idx_signal_history_timestamp
            ON signal_history(timestamp)
        ''')
        # Tip 2.1: Index on signal_date for fast day/month-batch report queries
        # (replaces slow substr() full-table scans in tg_report.py).
        await self.db.execute('''
            CREATE INDEX IF NOT EXISTS idx_signal_history_signal_date
            ON signal_history(signal_date)
        ''')

        await self.db.commit()
        logger.info(f"✅ Database connected: {self.db_path}")

    async def delete_symbol_state(self, symbol):
        """Delete all RSI state and candle timestamps for a symbol."""
        await self.db.execute('DELETE FROM rsi_states WHERE symbol = ?', (symbol,))
        await self.db.execute('DELETE FROM candle_timestamps WHERE symbol = ?', (symbol,))
        await self.db.commit()

    async def save_symbol_state(self, symbol_state, commit=True):
        """
        Save RSI + Armed state for symbol.
        Accepts either a SymbolState object or a snapshot dict (from to_save_dict()).
        """
        now = datetime.now(timezone.utc).isoformat()

        if isinstance(symbol_state, dict):
            # Snapshot dict mode (thread-safe, captured inside _symbol_locks[])
            symbol_name = symbol_state['symbol']
            ready_long = 1 if symbol_state['ready_for_long'] else 0
            ready_short = 1 if symbol_state['ready_for_short'] else 0
            for tf in TIMEFRAMES:
                state = symbol_state['rsi_states'].get(tf)
                if state and state['avg_gain'] is not None:
                    await self.db.execute('''
                        INSERT OR REPLACE INTO rsi_states
                        (symbol, timeframe, avg_gain, avg_loss, prev_close, count,
                         ready_for_long, ready_for_short, total_gain, total_loss, prev_rsi, last_update)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        symbol_name, tf,
                        state['avg_gain'], state['avg_loss'],
                        state['prev_close'], state['count'],
                        ready_long, ready_short,
                        state.get('total_gain', 0.0),
                        state.get('total_loss', 0.0),
                        state.get('prev_rsi'),
                        now
                    ))
        else:
            # SymbolState object mode (original, used in safe contexts)
            for tf in TIMEFRAMES:
                state = symbol_state.rsi[tf].get_state()
                if state['avg_gain'] is not None:
                    await self.db.execute('''
                        INSERT OR REPLACE INTO rsi_states
                        (symbol, timeframe, avg_gain, avg_loss, prev_close, count,
                         ready_for_long, ready_for_short, total_gain, total_loss, prev_rsi, last_update)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        symbol_state.symbol, tf,
                        state['avg_gain'], state['avg_loss'],
                        state['prev_close'], state['count'],
                        1 if symbol_state.ready_for_long else 0,
                        1 if symbol_state.ready_for_short else 0,
                        state.get('total_gain', 0.0),
                        state.get('total_loss', 0.0),
                        state.get('prev_rsi'),
                        now
                    ))
        if commit:
            await self.db.commit()

    async def save_symbol_states_batch(self, snapshots):
        """Batch save multiple symbol states using executemany (3-5x faster than individual saves)."""
        if not snapshots:
            return
        now = datetime.now(timezone.utc).isoformat()
        rows = []
        for snap in snapshots:
            symbol_name = snap['symbol']
            ready_long = 1 if snap['ready_for_long'] else 0
            ready_short = 1 if snap['ready_for_short'] else 0
            for tf in TIMEFRAMES:
                state = snap['rsi_states'].get(tf)
                if state and state['avg_gain'] is not None:
                    rows.append((
                        symbol_name, tf,
                        state['avg_gain'], state['avg_loss'],
                        state['prev_close'], state['count'],
                        ready_long, ready_short,
                        state.get('total_gain', 0.0),
                        state.get('total_loss', 0.0),
                        state.get('prev_rsi'),
                        now
                    ))
        if rows:
            await self.db.executemany('''
                INSERT OR REPLACE INTO rsi_states
                (symbol, timeframe, avg_gain, avg_loss, prev_close, count,
                 ready_for_long, ready_for_short, total_gain, total_loss, prev_rsi, last_update)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', rows)
            await self.db.commit()

    async def save_candle_timestamps_batch(self, updates):
        """Batch save candle timestamps without moving saved progress backwards."""
        if not updates:
            return
        now = datetime.now(timezone.utc).isoformat()
        await self.db.executemany(
            '''
            INSERT INTO candle_timestamps
            (symbol, timeframe, last_candle_time, last_update) VALUES (?, ?, ?, ?)
            ON CONFLICT(symbol, timeframe) DO UPDATE SET
                last_candle_time = CASE
                    WHEN candle_timestamps.last_candle_time IS NULL
                         OR excluded.last_candle_time > candle_timestamps.last_candle_time
                    THEN excluded.last_candle_time
                    ELSE candle_timestamps.last_candle_time
                END,
                last_update = CASE
                    WHEN candle_timestamps.last_candle_time IS NULL
                         OR excluded.last_candle_time >= candle_timestamps.last_candle_time
                    THEN excluded.last_update
                    ELSE candle_timestamps.last_update
                END
            ''',
            [(s, tf, ct, now) for s, tf, ct in updates]
        )
        await self.db.commit()


    async def save_signal(self, symbol, signal_type, avg_rsi, rsi_values, commit=True):
        """Save signal to history.
        GLMbug M4: bind raw RSI values (None → NULL) instead of `or 0` which
        turned legitimately-uninitialized timeframes into misleading 0."""
        now_iso = datetime.now(timezone.utc).isoformat()
        await self.db.execute('''
            INSERT INTO signal_history
            (symbol, signal_type, avg_rsi, rsi_5m, rsi_15m, rsi_1h, rsi_4h, timestamp, signal_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            symbol, signal_type, avg_rsi,
            rsi_values.get('5m'), rsi_values.get('15m'),
            rsi_values.get('1h'), rsi_values.get('4h'),
            now_iso, now_iso[:10]
        ))
        if commit:
            await self.db.commit()

    async def load_all_states(self):
        """Load all saved RSI states"""
        cursor = await self.db.execute('SELECT * FROM rsi_states')
        rows = await cursor.fetchall()
        states = defaultdict(dict)
        for row in rows:
            states[row['symbol']][row['timeframe']] = dict(row)
        return states

    async def load_candle_timestamps(self):
        """Load all candle timestamps"""
        cursor = await self.db.execute('SELECT * FROM candle_timestamps')
        rows = await cursor.fetchall()
        timestamps = defaultdict(dict)
        for row in rows:
            timestamps[row['timeframe']][row['symbol']] = row['last_candle_time']
        return timestamps

    async def close(self):
        """Close database connection"""
        if self.db:
            await self.db.close()
            logger.info("Database closed")
