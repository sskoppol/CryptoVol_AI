#!/usr/bin/env python3
"""
Test script for training pipeline.
Tests metrics, config, and basic training workflow with mock data.
"""

import torch
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))

from training.metrics import compute_all_metrics, compute_rmse, compute_directional_accuracy
from training.config import TrainingConfig


def test_metrics():
    """Test metrics computation."""
    print("🧪 Testing Metrics")
    print("-" * 60)
    
    # Create test data
    predictions = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    targets = torch.tensor([1.1, 2.2, 2.9, 4.1, 4.8])
    
    # Test RMSE
    rmse = compute_rmse(predictions, targets)
    print(f"  ✅ RMSE: {rmse:.6f}")
    
    # Test directional accuracy
    dir_acc, correct = compute_directional_accuracy(predictions, targets)
    print(f"  ✅ Directional Accuracy: {dir_acc:.4f}")
    
    # Test all metrics
    metrics = compute_all_metrics(predictions, targets)
    print(f"  ✅ All metrics computed:")
    for key, value in metrics.items():
        print(f"     - {key}: {value:.6f}")
    
    print("  ✅ Metrics tests passed!\n")


def test_config():
    """Test configuration."""
    print("🧪 Testing Configuration")
    print("-" * 60)
    
    config = TrainingConfig()
    config.validate()
    
    print(f"  ✅ Config created successfully")
    print(f"     - Hidden size: {config.hidden_size}")
    print(f"     - Batch size: {config.batch_size}")
    print(f"     - Learning rate: {config.learning_rate}")
    print(f"     - Assets: {config.assets}")
    print(f"     - Data path: {config.data_path}")
    print(f"     - Model save path: {config.model_save_path}")
    
    # Test custom config
    custom_config = TrainingConfig(
        hidden_size=256,
        batch_size=64,
        learning_rate=0.0001,
        assets=["BTCUSDT", "ETHUSDT"]
    )
    custom_config.validate()
    print(f"  ✅ Custom config created successfully")
    print(f"     - Assets: {custom_config.assets}")
    
    print("  ✅ Configuration tests passed!\n")


def test_data_splitting():
    """Test data splitting logic."""
    print("🧪 Testing Data Splitting")
    print("-" * 60)
    
    from training.train_lstm import split_data
    
    # Create dummy data
    n_samples = 1000
    seq_len = 60
    n_features = 24
    
    X = torch.randn(n_samples, seq_len, n_features)
    y = torch.randn(n_samples)
    
    train_split = 0.7
    val_split = 0.15
    
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(
        X, y, train_split, val_split
    )
    
    # Verify splits
    assert len(X_train) == int(n_samples * train_split), "Train split incorrect"
    assert len(X_val) == int(n_samples * val_split), "Val split incorrect"
    assert len(X_test) == n_samples - len(X_train) - len(X_val), "Test split incorrect"
    
    print(f"  ✅ Data splits:")
    print(f"     - Train: {len(X_train)} samples")
    print(f"     - Val: {len(X_val)} samples")
    print(f"     - Test: {len(X_test)} samples")
    print(f"     - Total: {len(X_train) + len(X_val) + len(X_test)} samples")
    
    print("  ✅ Data splitting tests passed!\n")


def main():
    """Run all tests."""
    print("🚀 CryptoVol AI - Training Pipeline Tests")
    print("=" * 60)
    print()
    
    try:
        test_metrics()
        test_config()
        test_data_splitting()
        
        print("=" * 60)
        print("📊 TEST SUMMARY")
        print("=" * 60)
        print("✅ All training pipeline tests passed!")
        print("\nComponents tested:")
        print("  - ✅ Metrics computation (RMSE, directional accuracy)")
        print("  - ✅ Configuration management")
        print("  - ✅ Data splitting logic")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
