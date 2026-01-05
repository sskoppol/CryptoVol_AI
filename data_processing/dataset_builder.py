"""
Dataset construction for LSTM model training.

This module provides functions to:
- Build feature dataframes from raw OHLCV data
- Create LSTM-ready sequences and targets
- Return PyTorch tensors for model training
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Optional, Dict, Any
import torch
from pathlib import Path

from .indicators import compute_returns, compute_volatility, compute_technical_indicators


def build_feature_dataframe(
    df: pd.DataFrame,
    drop_na: bool = True,
    fill_method: str = "forward"
) -> pd.DataFrame:
    """
    Build a complete feature dataframe with all technical indicators and volatility targets.
    
    Args:
        df: DataFrame with OHLCV data. Must contain:
            'timestamp', 'open', 'high', 'low', 'close', 'volume'
        drop_na: If True, drop rows with NaN values. If False, use fill_method
        fill_method: Method to fill NaN values ('forward', 'backward', 'zero', 'mean')
        
    Returns:
        DataFrame with all features and volatility targets:
        - Original OHLCV columns
        - Return features (return_1m, return_5m, return_15m, return_1h, log_return)
        - Volatility targets (vol_1h, vol_6h, vol_24h, realized_vol_1h, etc.)
        - Technical indicators (RSI, MACD, EMA_20, EMA_50, BB_*, ATR, volume_ratio)
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty")
    
    # Required columns check
    required_cols = ['open', 'high', 'low', 'close', 'volume']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    df = df.copy()
    
    # Ensure timestamp is datetime and sort
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Ensure numeric types for price/volume columns
    numeric_cols = ['open', 'high', 'low', 'close', 'volume']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Step 1: Compute returns
    df = compute_returns(df, price_col='close')
    
    # Step 2: Compute volatility targets
    df = compute_volatility(df, windows=[60, 360, 1440], price_col='close')
    
    # Step 3: Compute technical indicators
    df = compute_technical_indicators(df)
    
    # Handle NaN values
    if drop_na:
        initial_len = len(df)
        df = df.dropna()
        dropped = initial_len - len(df)
        if dropped > 0:
            print(f"Dropped {dropped} rows with NaN values")
    else:
        # Fill NaN values based on method
        if fill_method == "forward":
            df = df.ffill().bfill()
        elif fill_method == "backward":
            df = df.bfill().ffill()
        elif fill_method == "zero":
            df = df.fillna(0)
        elif fill_method == "mean":
            numeric_cols_only = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols_only] = df[numeric_cols_only].fillna(df[numeric_cols_only].mean())
        else:
            raise ValueError(f"Unknown fill_method: {fill_method}")
        
        # Final safety check - fill any remaining NaNs with 0
        df = df.fillna(0)
    
    # Ensure no NaN values remain
    if df.isnull().any().any():
        raise ValueError("DataFrame still contains NaN values after processing")
    
    return df


def create_lstm_sequences(
    df: pd.DataFrame,
    seq_len: int = 60,
    target_col: str = "vol_1h",
    feature_cols: Optional[List[str]] = None,
    stride: int = 1,
    forecast_horizon: int = 0
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """
    Create sequences and targets for LSTM model training.
    
    Args:
        df: Feature DataFrame (output from build_feature_dataframe)
        seq_len: Length of input sequences (number of timesteps)
        target_col: Column name for target variable (default: 'vol_1h')
        feature_cols: List of feature column names to use. If None, uses all numeric columns
                     except timestamp, symbol, and target columns
        stride: Step size for creating sequences (default: 1 for overlapping sequences)
        forecast_horizon: Number of steps ahead to predict (default: 0 for next-step prediction)
        
    Returns:
        Tuple of:
        - X: PyTorch tensor of shape (samples, seq_len, features) - input sequences
        - y: PyTorch tensor of shape (samples,) - target values
        - feature_names: List of feature names used
        
    Example:
        >>> df_features = build_feature_dataframe(df)
        >>> X, y, feature_names = create_lstm_sequences(df_features, seq_len=60, target_col='vol_1h')
        >>> print(X.shape)  # (samples, 60, num_features)
        >>> print(y.shape)  # (samples,)
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty")
    
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")
    
    df = df.copy()
    
    # Determine feature columns
    if feature_cols is None:
        # Exclude non-feature columns
        exclude_cols = ['timestamp', 'symbol', target_col]
        # Also exclude future volatility targets if predicting current volatility
        if target_col.startswith('vol_'):
            exclude_cols.extend([col for col in df.columns if col.startswith('vol_') and col != target_col])
            exclude_cols.extend([col for col in df.columns if col.startswith('realized_vol_')])
        
        feature_cols = [
            col for col in df.columns
            if col not in exclude_cols and pd.api.types.is_numeric_dtype(df[col])
        ]
    
    # Verify all feature columns exist
    missing_cols = [col for col in feature_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Feature columns not found: {missing_cols}")
    
    # Extract feature matrix and target vector
    X_data = df[feature_cols].values.astype(np.float32)
    y_data = df[target_col].values.astype(np.float32)
    
    # Create sequences
    sequences = []
    targets = []
    
    for i in range(0, len(X_data) - seq_len - forecast_horizon, stride):
        # Input sequence: [i, i+seq_len)
        seq = X_data[i:i + seq_len]
        # Target: value at i + seq_len + forecast_horizon
        target = y_data[i + seq_len + forecast_horizon]
        
        sequences.append(seq)
        targets.append(target)
    
    if len(sequences) == 0:
        raise ValueError(
            f"Not enough data to create sequences. "
            f"Need at least {seq_len + forecast_horizon + 1} rows, got {len(df)}"
        )
    
    # Convert to numpy arrays
    X_array = np.array(sequences, dtype=np.float32)
    y_array = np.array(targets, dtype=np.float32)
    
    # Convert to PyTorch tensors
    X_tensor = torch.from_numpy(X_array)
    y_tensor = torch.from_numpy(y_array)
    
    return X_tensor, y_tensor, feature_cols


def create_multi_target_sequences(
    df: pd.DataFrame,
    seq_len: int = 60,
    target_cols: List[str] = ["vol_1h", "vol_6h", "vol_24h"],
    feature_cols: Optional[List[str]] = None,
    stride: int = 1
) -> Tuple[torch.Tensor, torch.Tensor, List[str], List[str]]:
    """
    Create sequences with multiple target variables (multi-horizon prediction).
    
    Args:
        df: Feature DataFrame (output from build_feature_dataframe)
        seq_len: Length of input sequences
        target_cols: List of target column names (e.g., ['vol_1h', 'vol_6h', 'vol_24h'])
        feature_cols: List of feature column names to use. If None, auto-selects
        stride: Step size for creating sequences
        
    Returns:
        Tuple of:
        - X: PyTorch tensor of shape (samples, seq_len, features)
        - y: PyTorch tensor of shape (samples, num_targets)
        - feature_names: List of feature names used
        - target_names: List of target names used
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty")
    
    missing_targets = [col for col in target_cols if col not in df.columns]
    if missing_targets:
        raise ValueError(f"Target columns not found: {missing_targets}")
    
    df = df.copy()
    
    # Determine feature columns (exclude all target columns)
    if feature_cols is None:
        exclude_cols = ['timestamp', 'symbol'] + target_cols
        feature_cols = [
            col for col in df.columns
            if col not in exclude_cols and pd.api.types.is_numeric_dtype(df[col])
        ]
    
    # Extract feature matrix and target matrix
    X_data = df[feature_cols].values.astype(np.float32)
    y_data = df[target_cols].values.astype(np.float32)
    
    # Create sequences
    sequences = []
    targets = []
    
    for i in range(0, len(X_data) - seq_len, stride):
        seq = X_data[i:i + seq_len]
        target = y_data[i + seq_len]
        
        sequences.append(seq)
        targets.append(target)
    
    if len(sequences) == 0:
        raise ValueError(
            f"Not enough data to create sequences. "
            f"Need at least {seq_len + 1} rows, got {len(df)}"
        )
    
    # Convert to numpy arrays
    X_array = np.array(sequences, dtype=np.float32)
    y_array = np.array(targets, dtype=np.float32)
    
    # Convert to PyTorch tensors
    X_tensor = torch.from_numpy(X_array)
    y_tensor = torch.from_numpy(y_array)
    
    return X_tensor, y_tensor, feature_cols, target_cols


def get_feature_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Get statistics about features in the dataframe.
    
    Args:
        df: Feature DataFrame
        
    Returns:
        Dictionary with feature statistics including:
        - num_features: Number of feature columns
        - feature_names: List of feature names
        - missing_values: Count of missing values per column
        - feature_ranges: Min/max values per feature
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    stats = {
        'num_features': len(numeric_cols),
        'feature_names': numeric_cols,
        'missing_values': df[numeric_cols].isnull().sum().to_dict(),
        'feature_ranges': {
            col: {
                'min': df[col].min(),
                'max': df[col].max(),
                'mean': df[col].mean(),
                'std': df[col].std()
            }
            for col in numeric_cols
        }
    }
    
    return stats
