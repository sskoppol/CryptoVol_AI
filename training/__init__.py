"""
Training package for CryptoVol AI.

This package provides functionality for training and evaluating volatility forecasting models.
"""

from .train_lstm import (
    train_model,
    train_multiple_assets,
    set_random_seed
)

from .metrics import (
    compute_directional_accuracy,
    compute_rmse,
    compute_mae,
    compute_mse,
    compute_mape,
    compute_all_metrics
)

from .config import (
    TrainingConfig,
    DEFAULT_CONFIG,
    COMMON_ASSETS,
    MAJOR_ASSETS,
    ALL_ASSETS
)

__all__ = [
    # Training functions
    "train_model",
    "train_multiple_assets",
    "set_random_seed",
    # Metrics
    "compute_directional_accuracy",
    "compute_rmse",
    "compute_mae",
    "compute_mse",
    "compute_mape",
    "compute_all_metrics",
    # Configuration
    "TrainingConfig",
    "DEFAULT_CONFIG",
    "COMMON_ASSETS",
    "MAJOR_ASSETS",
    "ALL_ASSETS",
]