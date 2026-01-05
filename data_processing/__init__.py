"""
Data processing package for CryptoVol AI.

This package provides feature engineering and dataset construction functionality:
- Technical indicators computation
- Volatility metrics calculation
- LSTM sequence creation
- PyTorch tensor conversion
"""

from .indicators import (
    compute_returns,
    compute_volatility,
    compute_technical_indicators
)

from .dataset_builder import (
    build_feature_dataframe,
    create_lstm_sequences,
    create_multi_target_sequences,
    get_feature_statistics
)

__all__ = [
    # Indicators
    "compute_returns",
    "compute_volatility",
    "compute_technical_indicators",
    # Dataset building
    "build_feature_dataframe",
    "create_lstm_sequences",
    "create_multi_target_sequences",
    "get_feature_statistics",
]
