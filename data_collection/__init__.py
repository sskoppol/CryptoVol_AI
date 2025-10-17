"""Data collection package for CryptoVol AI."""

from .binance_collector import BinanceDataCollector
from .base_collector import BaseDataCollector

__all__ = ["BinanceDataCollector", "BaseDataCollector"]
