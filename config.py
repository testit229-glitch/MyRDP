# ============================================
# RSI TRACKER BOT - CONFIGURATION
# ============================================
# Pydantic-based config (Tip 5.2). Each section is a typed model validated at
# import time. Module-level dicts (BINANCE_CONFIG, RSI_CONFIG, ...) are kept as
# .model_dump() exports so existing `BINANCE_CONFIG['rateLimit']` call sites and
# `from config import BINANCE_CONFIG` imports continue to work unchanged.
#
# Single strategy: RSI 20/80 (conservative). 3 Telegram bots: ARM/TRIGGER/CLOSE.

import math
import os
from dotenv import load_dotenv

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Load .env file (single file). Set ENV_FILE to override for tests.
_env_file = os.getenv('ENV_FILE', '.env')
load_dotenv(_env_file, override=False)


def _env_bool(name, default=True):
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in ('1', 'true', 'yes', 'on'):
        return True
    if normalized in ('0', 'false', 'no', 'off'):
        return False
    raise ValueError(f"{name} must be one of: true/false, 1/0, yes/no, on/off")


def _has_value(value):
    return bool(value and value.strip())


# --------------------------------------------
# Typed config models
# --------------------------------------------

class BinanceSettings(BaseModel):
    exchange: str = 'binance'
    defaultType: str = 'future'
    enableRateLimit: bool = True
    rateLimit: int = Field(default=100, gt=0)


class SymbolFilterSettings(BaseModel):
    quote_currency: str = 'USDT'
    min_volume_24h: float = Field(default=100_000, ge=0, allow_inf_nan=False)  # 100k USDT minimum volume


class RsiSettings(BaseModel):
    period: int = Field(default=14, gt=0)
    overbought: float = Field(default=70, gt=0, le=100, allow_inf_nan=False)
    oversold: float = Field(default=30, ge=0, lt=100, allow_inf_nan=False)


class LogicSettings(BaseModel):
    model_config = ConfigDict(validate_default=True)

    armed_long_threshold: float = Field(default=float(os.getenv('ARMED_LONG_THRESHOLD', '20')), ge=0, le=100)
    armed_short_threshold: float = Field(default=float(os.getenv('ARMED_SHORT_THRESHOLD', '80')), ge=0, le=100)
    # TRIGGER thresholds (separate from display oversold/overbought).
    # Postmortem found 25/75 beats 30/70: +1% win rate, +0.3% avg P&L/trade.
    # Trigger fires when ALL timeframe RSIs cross ABOVE trigger_oversold (long)
    # / BELOW trigger_overbought (short). Display state classification still uses
    # RSI_CONFIG['oversold']/['overbought'] (30/70) for the cross-up/down arrows.
    trigger_oversold: float = Field(default=float(os.getenv('TRIGGER_OVERSOLD', '25')), ge=0, le=100)
    trigger_overbought: float = Field(default=float(os.getenv('TRIGGER_OVERBOUGHT', '75')), ge=0, le=100)

    @field_validator('armed_long_threshold', 'armed_short_threshold', 'trigger_oversold', 'trigger_overbought')
    @classmethod
    def _must_be_finite(cls, value):
        if not math.isfinite(value):
            raise ValueError('threshold must be finite')
        return value

    @model_validator(mode='after')
    def _check_thresholds(self):
        if self.armed_long_threshold >= self.armed_short_threshold:
            raise ValueError('armed_long_threshold must be < armed_short_threshold')
        if self.trigger_oversold >= self.trigger_overbought:
            raise ValueError('trigger_oversold must be < trigger_overbought')
        return self


class FetchSettings(BaseModel):
    max_concurrent: int = Field(default=100, gt=0)
    candle_limit: int = Field(default=500, gt=0)  # default (used by reconnect/enlist)
    # Per-TF limits for initial fetch. 500 candles ensures Wilder's RSI fully
    # converges to match Binance/TradingView values exactly.
    # Weight: limit<=500 = weight 5 (vs old 502 = weight 10).
    candle_limits: dict = {'5m': 500, '15m': 500, '1h': 500, '4h': 500}
    batch_size: int = Field(default=100, gt=0)
    initial_fetch_timeout: int = Field(default=1800, gt=0)  # 30 min


class WebsocketSettings(BaseModel):
    exchange: str = 'binance.com-futures'
    reconnect_delay: float = Field(default=5, gt=0, allow_inf_nan=False)
    max_reconnect_delay: float = Field(default=60, gt=0, allow_inf_nan=False)
    max_reconnect_attempts: int = Field(default=10, gt=0)
    reconnect_window_seconds: int = Field(default=1800, gt=0)  # 30 min sliding window
    # Closed-candle processing needs bounded buffering/backpressure, not a large
    # in-memory retention of every interim kline update.
    stream_buffer_maxlen: int = Field(default=10_000, ge=1_000, le=100_000)
    callback_concurrency: int = Field(default=100, ge=1, le=1_000)
    drain_batch_per_manager: int = Field(default=500, ge=1, le=5_000)
    idle_poll_min_seconds: float = Field(default=0.01, gt=0, le=1, allow_inf_nan=False)
    idle_poll_max_seconds: float = Field(default=0.25, gt=0, le=5, allow_inf_nan=False)
    boundary_callback_timeout_seconds: float = Field(default=3, gt=0, le=30, allow_inf_nan=False)

    @model_validator(mode='after')
    def _check_idle_poll_range(self):
        if self.idle_poll_max_seconds < self.idle_poll_min_seconds:
            raise ValueError('idle_poll_max_seconds must be >= idle_poll_min_seconds')
        return self


class DatabaseSettings(BaseModel):
    path: str
    wal_mode: bool = True
    batch_size: int = Field(default=100, gt=0)


class TelegramSettings(BaseModel):
    bot_token: str = ''
    chat_id: str = ''
    enabled: bool = True
    rate_limit: float = Field(default=0.5, gt=0, allow_inf_nan=False)   # 0.5 msg/sec → 30/minute (Telegram limit)
    max_retries: int = Field(default=3, gt=0)
    retry_delay: float = Field(default=5, ge=0, allow_inf_nan=False)
    cooldown_after_flood: int = Field(default=300, ge=0)  # 5 min cooldown if flood error

class TradeSettings(BaseModel):
    model_config = ConfigDict(validate_default=True)

    stoploss_pct: float = Field(default=5, gt=0, le=100)       # slPerc — virtual SL % (5%)
    profit_target_pct: float = Field(default=1, gt=0)          # tpPerc — TP % (kept for parity with GPT.md backtest)
    peak_win_pct: float = Field(default=1.0, gt=0)             # peakWinPerc — min favourable move to mark WIN

    @field_validator('stoploss_pct', 'profit_target_pct', 'peak_win_pct')
    @classmethod
    def _must_be_finite(cls, value):
        if not math.isfinite(value):
            raise ValueError('trade setting must be finite')
        return value


class AlertSettings(BaseModel):
    armed_long: bool = True
    armed_short: bool = True
    trigger_long: bool = True
    trigger_short: bool = True
    show_rsi_values: bool = True


class LogSettings(BaseModel):
    level: str = 'INFO'
    format: str = 'text'  # 'text' (default) or 'json' (for Grafana/Loki)
    show_ws_messages: bool = False


class ReconnectSettings(BaseModel):
    max_missed_candles: int = 500  # Super Smart Reconnect: incremental up to ~42h gap; full re-init only if DB state is corrupt or >500 missed
    safety_buffer_candles: int = 2


# --------------------------------------------
# Instantiate + export as dicts (backward-compat)
# --------------------------------------------

_db_path = os.getenv('DATABASE_PATH', 'rsi_bot.db')
_db_abspath = os.path.abspath(_db_path) if not os.path.isabs(_db_path) else _db_path

# --- TIMEFRAMES (list, not a model) ---
TIMEFRAMES = ['5m', '15m', '1h', '4h']

# --- CANDLE DURATIONS (seconds) ---
CANDLE_DURATIONS = {
    '5m': 300,
    '15m': 900,
    '1h': 3600,
    '4h': 14400,
}

# Model instances (validated at import)
_binance = BinanceSettings()
_symbol_filter = SymbolFilterSettings()
_rsi = RsiSettings()
_logic = LogicSettings()
_fetch = FetchSettings()
_websocket = WebsocketSettings()
_database = DatabaseSettings(path=_db_abspath)
# _telegram is the shared fallback (single-bot mode). TELEGRAM_ENABLED controls
# whether Telegram alerts are required/sent at all.
_telegram = TelegramSettings(
    bot_token=os.getenv('TELEGRAM_BOT_TOKEN', ''),
    chat_id=os.getenv('TELEGRAM_CHAT_ID', ''),
    enabled=_env_bool('TELEGRAM_ENABLED', True),
)
_trade = TradeSettings()
_alert = AlertSettings()
_log = LogSettings(level=os.getenv('LOG_LEVEL', 'INFO'), format=os.getenv('LOG_FORMAT', 'text'))
_reconnect = ReconnectSettings()

# Backward-compatible dict exports
BINANCE_CONFIG = _binance.model_dump()
SYMBOL_FILTER = _symbol_filter.model_dump()
RSI_CONFIG = _rsi.model_dump()
LOGIC_CONFIG = _logic.model_dump()
FETCH_CONFIG = _fetch.model_dump()
WEBSOCKET_CONFIG = _websocket.model_dump()
DATABASE_CONFIG = _database.model_dump()
TELEGRAM_CONFIG = _telegram.model_dump()
TRADE_CONFIG = _trade.model_dump()
ALERT_CONFIG = _alert.model_dump()
LOG_CONFIG = _log.model_dump()
RECONNECT_CONFIG = _reconnect.model_dump()

# --- SEPARATE BOTS: ARM → ARM bot, TRIGGER → TRIGGER bot, CLOSE → CLOSE bot ---
# If any split Telegram var is set, ARM and TRIGGER token/chat vars are required.
# Otherwise all routes use TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID.
TELEGRAM_SPLIT_MODE = any(_has_value(os.getenv(name, '')) for name in (
    'TELEGRAM_ARM_TOKEN', 'TELEGRAM_TRIGGER_TOKEN', 'TELEGRAM_CLOSE_TOKEN',
    'TELEGRAM_ARM_CHAT_ID', 'TELEGRAM_TRIGGER_CHAT_ID', 'TELEGRAM_CLOSE_CHAT_ID',
))

if TELEGRAM_SPLIT_MODE:
    TELEGRAM_ARM_TOKEN = os.getenv('TELEGRAM_ARM_TOKEN', '')
    TELEGRAM_ARM_CHAT_ID = os.getenv('TELEGRAM_ARM_CHAT_ID', '')
    TELEGRAM_TRIGGER_TOKEN = os.getenv('TELEGRAM_TRIGGER_TOKEN', '')
    TELEGRAM_TRIGGER_CHAT_ID = os.getenv('TELEGRAM_TRIGGER_CHAT_ID', '')
    # CLOSE bot falls back to TRIGGER route if its own token is not set.
    TELEGRAM_CLOSE_TOKEN = os.getenv('TELEGRAM_CLOSE_TOKEN', '') or TELEGRAM_TRIGGER_TOKEN
    TELEGRAM_CLOSE_CHAT_ID = os.getenv('TELEGRAM_CLOSE_CHAT_ID', '') or TELEGRAM_TRIGGER_CHAT_ID
else:
    TELEGRAM_ARM_TOKEN = TELEGRAM_CONFIG['bot_token']
    TELEGRAM_ARM_CHAT_ID = TELEGRAM_CONFIG['chat_id']
    TELEGRAM_TRIGGER_TOKEN = TELEGRAM_CONFIG['bot_token']
    TELEGRAM_TRIGGER_CHAT_ID = TELEGRAM_CONFIG['chat_id']
    TELEGRAM_CLOSE_TOKEN = TELEGRAM_CONFIG['bot_token']
    TELEGRAM_CLOSE_CHAT_ID = TELEGRAM_CONFIG['chat_id']


# --------------------------------------------
# VALIDATION (runtime cross-section checks)
# --------------------------------------------
def validate_config():
    """Config validation on startup.
    Field-level validation is handled by Pydantic at import time; this function
    performs cross-section checks (token presence, threshold relationships,
    timeframe↔duration parity) that span multiple models."""
    errors = []

    if TELEGRAM_CONFIG.get('enabled', True):
        if TELEGRAM_SPLIT_MODE:
            if not _has_value(TELEGRAM_ARM_TOKEN) or not _has_value(TELEGRAM_TRIGGER_TOKEN):
                errors.append("Split Telegram routing requires both TELEGRAM_ARM_TOKEN and TELEGRAM_TRIGGER_TOKEN")
            if not _has_value(TELEGRAM_ARM_CHAT_ID) or not _has_value(TELEGRAM_TRIGGER_CHAT_ID):
                errors.append("Split Telegram routing requires both TELEGRAM_ARM_CHAT_ID and TELEGRAM_TRIGGER_CHAT_ID")
        else:
            if not _has_value(TELEGRAM_CONFIG['bot_token']):
                errors.append("TELEGRAM_BOT_TOKEN not set in .env (or set ARM/TRIGGER/CLOSE split tokens)")
            if not _has_value(TELEGRAM_CONFIG['chat_id']):
                errors.append("TELEGRAM_CHAT_ID not set in .env (or set ARM/TRIGGER/CLOSE split chats)")

    if LOGIC_CONFIG['armed_long_threshold'] >= RSI_CONFIG['oversold']:
        errors.append("armed_long_threshold must be < oversold (30)")

    if LOGIC_CONFIG['armed_short_threshold'] <= RSI_CONFIG['overbought']:
        errors.append("armed_short_threshold must be > overbought (70)")

    for tf in TIMEFRAMES:
        if tf not in CANDLE_DURATIONS:
            errors.append(f"TIMEFRAME '{tf}' missing from CANDLE_DURATIONS")

    if errors:
        raise ValueError("Config errors:\n" + "\n".join(f"  - {e}" for e in errors))

    return True
