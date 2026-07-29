#!/usr/bin/env python3
"""
RSI Tracker Bot - Quick Start
python run.py
"""

import asyncio
import os
import sys

from dotenv import load_dotenv
from config import TELEGRAM_CONFIG, TELEGRAM_SPLIT_MODE, LOGIC_CONFIG, DATABASE_CONFIG, validate_config

# Check Python version
if sys.version_info < (3, 10):
    print("❌ Python 3.10+ required! (code uses `X | None` syntax)")
    sys.exit(1)
# Single .env file with 3 Telegram bots (ARM/TRIGGER/CLOSE).
if not os.path.exists('.env') and not os.environ.get('SKIP_ENV_CHECK'):
    print("""
⚠️  .env file not found!

1. Copy .env.example to .env:
   cp .env.example .env

2. Edit .env with your Telegram bot tokens (ARM/TRIGGER/CLOSE) + chat IDs.

   (Set SKIP_ENV_CHECK=1 in environment to bypass this check)
    """)
    sys.exit(1)

# Load the single .env file.
load_dotenv()

try:
    validate_config()
except ValueError as exc:
    print(f"\n❌ {exc}\n")
    sys.exit(1)

_tg_status = "disabled" if not TELEGRAM_CONFIG.get('enabled', True) else ("split (ARM/TRIGGER/CLOSE)" if TELEGRAM_SPLIT_MODE else "single bot")
print(f"\n🚀 Starting RSI Tracker Bot | Arm: {LOGIC_CONFIG['armed_long_threshold']}/{LOGIC_CONFIG['armed_short_threshold']} | DB: {DATABASE_CONFIG['path']} | TG: {_tg_status}\n")

from main import main  # noqa: E402 - import after config validation for clean startup errors


# tips.md 1.2: uvloop — 2-4x faster event loop (Linux/macOS only, optional)
try:
    import uvloop
    uvloop.install()
    print("⚡ uvloop enabled")
except ImportError:
    pass

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
