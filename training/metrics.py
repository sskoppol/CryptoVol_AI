"""
Metrics computation for model evaluation.

This module provides functions to compute evaluation metrics including:
- Directional accuracy
- RMSE (Root Mean Squared Error)
- Additional volatility forecasting metrics
"""

import torch
import numpy as np
from typing import Tuple, Optional


def compute_directional_accuracy(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.0
) -> Tuple[float, torch.Tensor]:
    """
    Compute directional accuracy for volatility predictions.
    
    Directional accuracy measures how often the model correctly predicts
    whether volatility increases or decreases. This is important for trading
    applications where direction matters more than exact magnitude.
    
    Args:
        predictions: Predicted volatility values, shape (batch_size,) or (batch_size, 1)
        targets: Actual volatility values, shape (batch_size,) or (batch_size, 1)
        threshold: Minimum change threshold to consider as a direction change.
                   If 0, compares if prediction and target move in same direction
                   from previous value. If > 0, only counts as change if difference
                   exceeds threshold.
                   
    Returns:
        Tuple of:
        - directional_accuracy: Percentage of correct directional predictions (0-1)
        - correct_directions: Boolean tensor indicating correct predictions
    """
    # Flatten tensors to 1D
    preds = predictions.flatten()
    targs = targets.flatten()
    
    if len(preds) < 2:
        raise ValueError("Need at least 2 samples to compute directional accuracy")
    
    # Compute changes (deltas)
    pred_deltas = preds[1:] - preds[:-1]
    target_deltas = targs[1:] - targs[:-1]
    
    # Apply threshold if specified
    if threshold > 0:
        pred_changes = (pred_deltas.abs() > threshold).float() * pred_deltas.sign()
        target_changes = (target_deltas.abs() > threshold).float() * target_deltas.sign()
    else:
        pred_changes = pred_deltas.sign()
        target_changes = target_deltas.sign()
    
    # Compare directions (1 if same direction, 0 if opposite)
    correct_directions = (pred_changes * target_changes) >= 0
    
    # Compute accuracy
    directional_accuracy = correct_directions.float().mean().item()
    
    # Pad with False for first element (no previous value to compare)
    correct_directions_padded = torch.cat([torch.tensor([False]), correct_directions])
    
    return directional_accuracy, correct_directions_padded


def compute_rmse(
    predictions: torch.Tensor,
    targets: torch.Tensor
) -> float:
    """
    Compute Root Mean Squared Error (RMSE).
    
    RMSE is a standard metric for regression tasks that penalizes
    larger errors more heavily than smaller ones.
    
    Args:
        predictions: Predicted values, shape (batch_size,) or (batch_size, 1)
        targets: Actual values, shape (batch_size,) or (batch_size, 1)
        
    Returns:
        RMSE value (float)
    """
    preds = predictions.flatten()
    targs = targets.flatten()
    
    mse = torch.mean((preds - targs) ** 2)
    rmse = torch.sqrt(mse).item()
    
    return rmse


def compute_mae(
    predictions: torch.Tensor,
    targets: torch.Tensor
) -> float:
    """
    Compute Mean Absolute Error (MAE).
    
    MAE provides a linear penalty for errors, making it less sensitive
    to outliers than RMSE.
    
    Args:
        predictions: Predicted values, shape (batch_size,) or (batch_size, 1)
        targets: Actual values, shape (batch_size,) or (batch_size, 1)
        
    Returns:
        MAE value (float)
    """
    preds = predictions.flatten()
    targs = targets.flatten()
    
    mae = torch.mean(torch.abs(preds - targs)).item()
    
    return mae


def compute_mse(
    predictions: torch.Tensor,
    targets: torch.Tensor
) -> float:
    """
    Compute Mean Squared Error (MSE).
    
    Args:
        predictions: Predicted values, shape (batch_size,) or (batch_size, 1)
        targets: Actual values, shape (batch_size,) or (batch_size, 1)
        
    Returns:
        MSE value (float)
    """
    preds = predictions.flatten()
    targs = targets.flatten()
    
    mse = torch.mean((preds - targs) ** 2).item()
    
    return mse


def compute_mape(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    epsilon: float = 1e-8
) -> float:
    """
    Compute Mean Absolute Percentage Error (MAPE).
    
    MAPE expresses errors as percentages, making it scale-independent.
    Useful for comparing performance across different volatility ranges.
    
    Args:
        predictions: Predicted values, shape (batch_size,) or (batch_size, 1)
        targets: Actual values, shape (batch_size,) or (batch_size, 1)
        epsilon: Small value to avoid division by zero
        
    Returns:
        MAPE value as percentage (float)
    """
    preds = predictions.flatten()
    targs = targets.flatten()
    
    # Avoid division by zero
    targs_safe = targs + epsilon * (targs == 0).float()
    
    mape = torch.mean(torch.abs((preds - targs) / targs_safe)).item() * 100
    
    return mape


def compute_all_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.0
) -> dict:
    """
    Compute all evaluation metrics at once.
    
    Args:
        predictions: Predicted values, shape (batch_size,) or (batch_size, 1)
        targets: Actual values, shape (batch_size,) or (batch_size, 1)
        threshold: Threshold for directional accuracy computation
        
    Returns:
        Dictionary containing all metrics:
        - mse: Mean Squared Error
        - rmse: Root Mean Squared Error
        - mae: Mean Absolute Error
        - mape: Mean Absolute Percentage Error (%)
        - directional_accuracy: Directional accuracy (0-1)
    """
    metrics = {
        'mse': compute_mse(predictions, targets),
        'rmse': compute_rmse(predictions, targets),
        'mae': compute_mae(predictions, targets),
        'mape': compute_mape(predictions, targets),
        'directional_accuracy': compute_directional_accuracy(predictions, targets, threshold)[0]
    }
    
    return metrics
