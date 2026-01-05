"""
Technical indicators and feature engineering for cryptocurrency volatility prediction.

This module provides functions to compute:
- Returns (percentage changes)
- Volatility metrics over multiple time horizons
- Technical indicators (RSI, MACD, EMA, Bollinger Bands)
"""

import pandas as pd
import numpy as np
from typing import List, Optional
import ta


def compute_returns(df: pd.DataFrame, price_col: str = "close") -> pd.DataFrame:
    """
    Compute percentage returns from price data.
    
    Args:
        df: DataFrame with price data. Must contain 'close' column.
        price_col: Column name for price data (default: 'close')
        
    Returns:
        DataFrame with added return columns:
        - return_1m: 1-minute return
        - return_5m: 5-minute return
        - return_15m: 15-minute return
        - return_1h: 1-hour return (60 minutes)
        - log_return: Logarithmic return
    """
    if price_col not in df.columns:
        raise ValueError(f"Column '{price_col}' not found in DataFrame")
    
    df = df.copy()
    
    # Percentage returns over different periods
    df['return_1m'] = df[price_col].pct_change(periods=1)
    df['return_5m'] = df[price_col].pct_change(periods=5)
    df['return_15m'] = df[price_col].pct_change(periods=15)
    df['return_1h'] = df[price_col].pct_change(periods=60)
    
    # Logarithmic returns (more stable for volatility calculations)
    df['log_return'] = np.log(df[price_col] / df[price_col].shift(1))
    
    return df


def compute_volatility(
    df: pd.DataFrame,
    windows: List[int] = [60, 360, 1440],
    price_col: str = "close",
    return_col: Optional[str] = None
) -> pd.DataFrame:
    """
    Compute volatility metrics over multiple time horizons.
    
    Args:
        df: DataFrame with price or return data
        windows: List of window sizes in minutes (default: [60, 360, 1440] for 1h, 6h, 24h)
        price_col: Column name for price data (default: 'close')
        return_col: Column name for returns (if None, will compute from price_col)
        
    Returns:
        DataFrame with added volatility columns:
        - vol_1h: 1-hour rolling volatility (std of returns over 60 periods)
        - vol_6h: 6-hour rolling volatility (std of returns over 360 periods)
        - vol_24h: 24-hour rolling volatility (std of returns over 1440 periods)
        - realized_vol_1h: Realized volatility (absolute returns) over 1 hour
        - realized_vol_6h: Realized volatility over 6 hours
        - realized_vol_24h: Realized volatility over 24 hours
    """
    df = df.copy()
    
    # Compute returns if not provided
    if return_col is None:
        if 'log_return' in df.columns:
            return_col = 'log_return'
        else:
            # Compute log returns
            df['log_return'] = np.log(df[price_col] / df[price_col].shift(1))
            return_col = 'log_return'
    
    if return_col not in df.columns:
        raise ValueError(f"Return column '{return_col}' not found. Compute returns first.")
    
    # Compute rolling standard deviation (volatility)
    for window in windows:
        hours = window // 60
        vol_col = f'vol_{hours}h'
        realized_vol_col = f'realized_vol_{hours}h'
        
        # Standard deviation of returns (realized volatility)
        df[vol_col] = df[return_col].rolling(window=window, min_periods=1).std()
        
        # Realized volatility (mean absolute returns)
        df[realized_vol_col] = df[return_col].abs().rolling(window=window, min_periods=1).mean()
        
        # Scale to annualized if needed (for minute data: sqrt(525600) ≈ 725)
        # df[f'{vol_col}_annualized'] = df[vol_col] * np.sqrt(525600)
    
    return df


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute technical indicators using the ta library.
    
    Args:
        df: DataFrame with OHLCV data. Must contain columns:
            'open', 'high', 'low', 'close', 'volume'
            
    Returns:
        DataFrame with added technical indicator columns:
        - RSI: Relative Strength Index (14-period default)
        - MACD: Moving Average Convergence Divergence
        - MACD_signal: MACD signal line
        - MACD_histogram: MACD histogram
        - EMA_20: Exponential Moving Average (20-period)
        - EMA_50: Exponential Moving Average (50-period)
        - BB_upper: Bollinger Bands upper band
        - BB_middle: Bollinger Bands middle band (SMA)
        - BB_lower: Bollinger Bands lower band
        - BB_width: Bollinger Bands width (normalized)
        - BB_position: Position within Bollinger Bands (0-1)
    """
    if not all(col in df.columns for col in ['open', 'high', 'low', 'close', 'volume']):
        raise ValueError(
            "DataFrame must contain 'open', 'high', 'low', 'close', 'volume' columns"
        )
    
    df = df.copy()
    
    # Ensure numeric types
    numeric_cols = ['open', 'high', 'low', 'close', 'volume']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # RSI (Relative Strength Index) - 14 period default
    df['RSI'] = ta.momentum.RSIIndicator(
        close=df['close'],
        window=14
    ).rsi()
    
    # MACD (Moving Average Convergence Divergence)
    macd_indicator = ta.trend.MACD(
        close=df['close'],
        window_slow=26,
        window_fast=12,
        window_sign=9
    )
    df['MACD'] = macd_indicator.macd()
    df['MACD_signal'] = macd_indicator.macd_signal()
    df['MACD_histogram'] = macd_indicator.macd_diff()
    
    # EMA (Exponential Moving Average)
    df['EMA_20'] = ta.trend.EMAIndicator(
        close=df['close'],
        window=20
    ).ema_indicator()
    
    df['EMA_50'] = ta.trend.EMAIndicator(
        close=df['close'],
        window=50
    ).ema_indicator()
    
    # Bollinger Bands
    bollinger = ta.volatility.BollingerBands(
        close=df['close'],
        window=20,
        window_dev=2
    )
    df['BB_upper'] = bollinger.bollinger_hband()
    df['BB_middle'] = bollinger.bollinger_mavg()
    df['BB_lower'] = bollinger.bollinger_lband()
    
    # Bollinger Band width (normalized)
    df['BB_width'] = (df['BB_upper'] - df['BB_lower']) / df['BB_middle']
    
    # Position within Bollinger Bands (0 = lower band, 1 = upper band)
    df['BB_position'] = (df['close'] - df['BB_lower']) / (df['BB_upper'] - df['BB_lower'])
    
    # Additional useful indicators
    # ATR (Average True Range) - volatility measure
    df['ATR'] = ta.volatility.AverageTrueRange(
        high=df['high'],
        low=df['low'],
        close=df['close'],
        window=14
    ).average_true_range()
    
    # Volume indicators
    df['volume_MA_20'] = df['volume'].rolling(window=20, min_periods=1).mean()
    df['volume_ratio'] = df['volume'] / df['volume_MA_20']
    
    return df
