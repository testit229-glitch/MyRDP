"""
Refactor safety tests: mass-delist guard (BUG-04), delisted symbol SL (BUG-02),
Trade dataclass dict-compat, Pydantic config validation.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest


# ==========================================
# Trade dataclass dict-compat (Tip 5.4)
# ==========================================
class TestTradeDataclassDictCompat:
    """Trade dataclass must support dict-style access for backward compat."""

    def test_getitem_access(self):
        from bot.trade import Trade
        t = Trade(
            symbol='BTC/USDT:USDT', direction='trigger_long',
            entry_price=50000.0, stoploss=47500.0, profit_target=50500.0,
            peak_price=50000.0,
        )
        assert t['symbol'] == 'BTC/USDT:USDT'
        assert t['direction'] == 'trigger_long'
        assert t['entry_price'] == 50000.0

    def test_setitem_access(self):
        from bot.trade import Trade
        t = Trade(
            symbol='ETH/USDT:USDT', direction='trigger_short',
            entry_price=3000.0, stoploss=3150.0, profit_target=2970.0,
            peak_price=3000.0,
        )
        t['peak_price'] = 2950.0
        assert t.peak_price == 2950.0

    def test_get_method_with_default(self):
        from bot.trade import Trade
        t = Trade(
            symbol='XRP/USDT:USDT', direction='trigger_long',
            entry_price=1.0, stoploss=0.95, profit_target=1.01, peak_price=1.0,
        )
        assert t.get('tp_time') is None
        # Dataclass fields always exist (default None), so get() returns the
        # field value, not the fallback. Only an *absent* key should hit fallback.
        assert t.get('nonexistent_key', 999) == 999

    def test_default_values(self):
        from bot.trade import Trade
        t = Trade(
            symbol='SOL/USDT:USDT', direction='trigger_long',
            entry_price=100.0, stoploss=95.0, profit_target=101.0, peak_price=100.0,
        )
        assert t.peak_profit_pct == 0.0
        assert t.profit_achieved is False
        assert t.start_time == 0.0
        assert t.tp_time is None
        assert t.peak_time is None
        assert t.trigger_msg_id is None
        assert t.last_price == 0.0


# ==========================================
# Pydantic config validation
# ==========================================
class TestPydanticConfig:
    """Pydantic config must produce backward-compat dicts."""

    def test_binance_config_is_dict(self):
        from config import BINANCE_CONFIG
        assert isinstance(BINANCE_CONFIG, dict)
        assert BINANCE_CONFIG['exchange'] == 'binance'
        assert BINANCE_CONFIG['defaultType'] == 'future'
        assert BINANCE_CONFIG['rateLimit'] == 100

    def test_rsi_config_values(self):
        from config import RSI_CONFIG
        assert RSI_CONFIG['period'] == 14
        assert RSI_CONFIG['overbought'] == 70
        assert RSI_CONFIG['oversold'] == 30

    def test_trade_config_values(self):
        from config import TRADE_CONFIG
        assert TRADE_CONFIG['stoploss_pct'] == 5
        assert TRADE_CONFIG['peak_win_pct'] == 1.0

    def test_timeframes_list(self):
        from config import TIMEFRAMES
        assert TIMEFRAMES == ['5m', '15m', '1h', '4h']

    def test_candle_durations_keys(self):
        from config import CANDLE_DURATIONS
        for tf in ['5m', '15m', '1h', '4h']:
            assert tf in CANDLE_DURATIONS
        assert CANDLE_DURATIONS['5m'] == 300
        assert CANDLE_DURATIONS['4h'] == 14400

    def test_logic_threshold_validation(self):
        """armed_long must be < oversold; armed_short must be > overbought."""
        from config import LOGIC_CONFIG, RSI_CONFIG
        assert LOGIC_CONFIG['armed_long_threshold'] < RSI_CONFIG['oversold']
        assert LOGIC_CONFIG['armed_short_threshold'] > RSI_CONFIG['overbought']

    @pytest.mark.parametrize(
        ('model_name', 'field', 'value'),
        [
            ('FetchSettings', 'max_concurrent', 0),
            ('FetchSettings', 'max_concurrent', -1),
            ('TelegramSettings', 'rate_limit', 0),
            ('TelegramSettings', 'rate_limit', -0.5),
            ('TradeSettings', 'stoploss_pct', 0),
            ('TradeSettings', 'profit_target_pct', -1),
            ('TradeSettings', 'peak_win_pct', 0),
            ('LogicSettings', 'armed_long_threshold', float('nan')),
        ],
    )
    def test_invalid_numeric_settings_are_rejected(self, model_name, field, value):
        """Invalid operational values must fail before they reach runtime paths."""
        from pydantic import ValidationError
        import config

        model = getattr(config, model_name)
        with pytest.raises(ValidationError):
            model(**{field: value})

    @pytest.mark.asyncio
    async def test_failed_trade_save_suppresses_trigger_alert(self):
        """A trigger must not be announced if its durable state write fails."""
        import asyncio
        from main import RSITrackerBot

        bot = RSITrackerBot.__new__(RSITrackerBot)
        bot.active_trades = {}
        bot._trade_lock = asyncio.Lock()
        bot._db_lock = asyncio.Lock()
        bot._dirty_trades = set()
        bot._notification_tasks = set()
        trigger_calls = []

        class TriggerBot:
            async def alert_trigger_long(self, *args, **kwargs):
                trigger_calls.append(args)
                return 123

        async def _failed_save(trade):
            return False

        bot.tg_trigger = TriggerBot()
        bot._save_active_trade = _failed_save

        await bot._pcc_handle_trade_signal('TEST', 'trigger_long', 100.0, 50.0, {})
        await asyncio.sleep(0)

        assert 'TEST' not in bot.active_trades
        assert trigger_calls == []
        assert not bot._notification_tasks

    def test_invalid_telegram_enabled_value_is_rejected(self, monkeypatch, tmp_path):
        """A typo must not silently disable all Telegram notifications."""
        import importlib
        import config

        monkeypatch.setenv('ENV_FILE', str(tmp_path / 'empty.env'))
        monkeypatch.setenv('TELEGRAM_ENABLED', 'treu')
        with pytest.raises(ValueError, match='TELEGRAM_ENABLED'):
            importlib.reload(config)
        monkeypatch.setenv('TELEGRAM_ENABLED', 'false')
        importlib.reload(config)

    def test_telegram_disabled_env_is_parsed(self, monkeypatch):
        """TELEGRAM_ENABLED=false should disable Telegram credential validation."""
        import importlib
        import config
        # Point ENV_FILE at an empty file so the real .env (with real tokens)
        # doesn't override monkeypatched values during reload.
        monkeypatch.setenv('ENV_FILE', os.devnull)
        monkeypatch.setenv('TELEGRAM_ENABLED', 'false')
        monkeypatch.delenv('TELEGRAM_BOT_TOKEN', raising=False)
        monkeypatch.delenv('TELEGRAM_CHAT_ID', raising=False)
        monkeypatch.delenv('TELEGRAM_ARM_TOKEN', raising=False)
        monkeypatch.delenv('TELEGRAM_TRIGGER_TOKEN', raising=False)
        monkeypatch.delenv('TELEGRAM_ARM_CHAT_ID', raising=False)
        monkeypatch.delenv('TELEGRAM_TRIGGER_CHAT_ID', raising=False)
        cfg = importlib.reload(config)
        try:
            assert cfg.TELEGRAM_CONFIG['enabled'] is False
            assert cfg.validate_config() is True
        finally:
            importlib.reload(config)

    def test_split_telegram_requires_both_arm_and_trigger_routes(self, monkeypatch, tmp_path):
        """Any split Telegram var opts into split mode; ARM and TRIGGER token/chat are then required."""
        import importlib
        import config
        # Point ENV_FILE at an empty temp file so the real .env (with real tokens)
        # does NOT get re-loaded on importlib.reload — keeping the test isolated.
        monkeypatch.setenv('ENV_FILE', str(tmp_path / 'empty.env'))
        for k in ('TELEGRAM_ARM_TOKEN', 'TELEGRAM_TRIGGER_TOKEN', 'TELEGRAM_CLOSE_TOKEN',
                  'TELEGRAM_ARM_CHAT_ID', 'TELEGRAM_TRIGGER_CHAT_ID', 'TELEGRAM_CLOSE_CHAT_ID',
                  'TELEGRAM_BOT_TOKEN', 'TELEGRAM_CHAT_ID'):
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setenv('TELEGRAM_ENABLED', 'true')
        monkeypatch.setenv('TELEGRAM_ARM_TOKEN', 'arm-token')
        monkeypatch.setenv('TELEGRAM_ARM_CHAT_ID', 'arm-chat')
        cfg = importlib.reload(config)
        try:
            with pytest.raises(ValueError, match='TELEGRAM_TRIGGER_TOKEN'):
                cfg.validate_config()
        finally:
            importlib.reload(config)

    def test_fallback_telegram_routes_resolve_for_all_channels(self, monkeypatch, tmp_path):
        """Without split vars, all effective route constants use fallback token/chat."""
        import importlib
        import config
        # Real empty .env file so the production .env (with real tokens) cannot
        # leak into the reloaded module on Windows where os.devnull is a device.
        empty_env = tmp_path / "empty.env"
        empty_env.write_text("", encoding="utf-8")
        monkeypatch.setenv('ENV_FILE', str(empty_env))
        monkeypatch.setenv('TELEGRAM_ENABLED', 'true')
        monkeypatch.setenv('TELEGRAM_BOT_TOKEN', 'fallback-token')
        monkeypatch.setenv('TELEGRAM_CHAT_ID', 'fallback-chat')
        for k in ('TELEGRAM_ARM_TOKEN', 'TELEGRAM_TRIGGER_TOKEN', 'TELEGRAM_CLOSE_TOKEN',
                  'TELEGRAM_ARM_CHAT_ID', 'TELEGRAM_TRIGGER_CHAT_ID', 'TELEGRAM_CLOSE_CHAT_ID'):
            monkeypatch.delenv(k, raising=False)
        cfg = importlib.reload(config)
        try:
            assert cfg.validate_config() is True
            assert cfg.TELEGRAM_ARM_TOKEN == 'fallback-token'
            assert cfg.TELEGRAM_TRIGGER_TOKEN == 'fallback-token'
            assert cfg.TELEGRAM_CLOSE_TOKEN == 'fallback-token'
            assert cfg.TELEGRAM_ARM_CHAT_ID == 'fallback-chat'
            assert cfg.TELEGRAM_TRIGGER_CHAT_ID == 'fallback-chat'
            assert cfg.TELEGRAM_CLOSE_CHAT_ID == 'fallback-chat'
        finally:
            importlib.reload(config)



# ==========================================
# BUG-04: mass-delist guard
# ==========================================
class TestMassDelistGuard:
    """BUG-04: >50% symbol shrink must be rejected as an API glitch."""

    def _make_bot(self):
        from main import RSITrackerBot
        bot = RSITrackerBot.__new__(RSITrackerBot)
        bot.all_symbols = [
            f'COIN{i}/USDT:USDT' for i in range(100)
        ]
        bot.symbols = {s: object() for s in bot.all_symbols}

        async def _stub_fetch_symbols():
            bot.all_symbols = bot.all_symbols[:10]  # 90% shrink → glitch
        bot.fetch_symbols = _stub_fetch_symbols
        return bot

    @pytest.mark.asyncio
    async def test_mass_delist_rejected(self):
        bot = self._make_bot()
        enlisted, delisted, delisted_with_trades = await bot.check_symbol_changes()
        assert enlisted == []
        assert delisted == []
        assert delisted_with_trades == []
        # Old list must be restored
        assert len(bot.all_symbols) == 100

    @pytest.mark.asyncio
    async def test_normal_delist_accepted(self):
        from main import RSITrackerBot
        bot = RSITrackerBot.__new__(RSITrackerBot)
        bot.all_symbols = [f'C{i}/USDT:USDT' for i in range(100)]
        bot.symbols = {}

        async def _fetch():
            bot.all_symbols = bot.all_symbols[:90]  # 10% shrink → normal
        bot.fetch_symbols = _fetch

        # Stub _delist_symbol so it doesn't touch DB
        async def _delist(sym):
            return False
        bot._delist_symbol = _delist

        _, delisted, _ = await bot.check_symbol_changes()
        assert len(delisted) == 10


# ==========================================
# BUG-02: delisted symbol SL check
# ==========================================
class TestDelistedSymbolSL:
    """BUG-02: delisted symbol with active trade must still run SL check."""

    @pytest.mark.asyncio
    async def test_delisted_symbol_sl_checked_on_5m(self):
        from main import RSITrackerBot
        bot = RSITrackerBot.__new__(RSITrackerBot)
        bot.symbols = {}  # symbol is delisted (not in symbols)
        bot.active_trades = {'TEST/USDT:USDT': {'direction': 'trigger_long'}}
        bot._last_candle_time = 0
        bot._symbol_locks = {}

        checked = []

        async def _check(symbol, close, high=None, low=None, candle_open_time=None):
            checked.append(symbol)
        bot._check_active_trades = _check

        # Simulate a 5m candle close for a delisted symbol
        await bot.process_candle_close(
            'TEST/USDT:USDT', '5m', 100.0, 1234567890,
            high_price=105.0, low_price=99.0
        )
        assert 'TEST/USDT:USDT' in checked, "SL must be checked for delisted symbols with active trades on 5m"

    @pytest.mark.asyncio
    async def test_delisted_symbol_no_trade_skipped(self):
        """Delisted symbol WITHOUT an active trade should NOT run SL check."""
        from main import RSITrackerBot
        bot = RSITrackerBot.__new__(RSITrackerBot)
        bot.symbols = {}
        bot.active_trades = {}  # no active trade
        bot._last_candle_time = 0
        bot._symbol_locks = {}

        checked = []

        async def _check(symbol, close, high=None, low=None, candle_open_time=None):
            checked.append(symbol)
        bot._check_active_trades = _check

        await bot.process_candle_close(
            'TEST/USDT:USDT', '5m', 100.0, 1234567890
        )
        assert len(checked) == 0, "No trade = no SL check needed"
