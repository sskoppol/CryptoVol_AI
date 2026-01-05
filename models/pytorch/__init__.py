"""
PyTorch Models for CryptoVol AI.

This package contains PyTorch implementations of volatility forecasting models.
"""

from .lstm_volatility import (
    LSTMVolatilityModel,
    AttentionLSTMVolatilityModel
)

from .attention import (
    TemporalAttention,
    MultiHeadTemporalAttention
)

__all__ = [
    # Models
    "LSTMVolatilityModel",
    "AttentionLSTMVolatilityModel",
    # Attention mechanisms
    "TemporalAttention",
    "MultiHeadTemporalAttention",
]
