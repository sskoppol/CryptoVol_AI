#!/usr/bin/env python3
"""
Example script demonstrating how to use the training pipeline.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from training import TrainingConfig, train_model, train_multiple_assets


def example_single_asset_training():
    """Example of training a model for a single asset."""
    print("📚 Training Pipeline - Single Asset Example")
    print("=" * 60)
    
    # Create configuration
    config = TrainingConfig(
        hidden_size=128,
        num_layers=2,
        batch_size=32,
        learning_rate=0.001,
        num_epochs=50,  # Reduced for example
        assets=["BTCUSDT"],
        sequence_length=60,
        target_column="vol_1h"
    )
    
    print(f"Configuration:")
    print(f"  - Asset: {config.assets[0]}")
    print(f"  - Hidden size: {config.hidden_size}")
    print(f"  - Batch size: {config.batch_size}")
    print(f"  - Learning rate: {config.learning_rate}")
    print(f"  - Epochs: {config.num_epochs}")
    print()
    
    # Note: This would require actual data files
    print("To train, uncomment the following:")
    print("  model, results = train_model(config.assets[0], config)")
    print("  print(f'Training completed: {results}')")


def example_multi_asset_training():
    """Example of training models for multiple assets."""
    print("\n📚 Training Pipeline - Multi-Asset Example")
    print("=" * 60)
    
    # Create configuration for multiple assets
    config = TrainingConfig(
        hidden_size=128,
        batch_size=32,
        learning_rate=0.001,
        num_epochs=50,
        assets=["BTCUSDT", "ETHUSDT"],  # Multiple assets
        use_attention=True
    )
    
    print(f"Configuration:")
    print(f"  - Assets: {config.assets}")
    print(f"  - Use attention: {config.use_attention}")
    print()
    
    # Note: This would require actual data files
    print("To train multiple assets, uncomment the following:")
    print("  results = train_multiple_assets(config)")
    print("  print('Training completed for all assets')")


def example_custom_config():
    """Example of using custom configuration."""
    print("\n📚 Training Pipeline - Custom Configuration")
    print("=" * 60)
    
    # Create custom configuration
    config = TrainingConfig(
        # Model hyperparameters
        hidden_size=256,
        num_layers=3,
        dropout=0.3,
        bidirectional=True,
        use_attention=True,
        attention_heads=2,  # Multi-head attention
        
        # Training hyperparameters
        batch_size=64,
        learning_rate=0.0005,
        num_epochs=100,
        weight_decay=1e-4,
        early_stopping_patience=15,
        
        # Data hyperparameters
        sequence_length=60,
        train_split=0.7,
        val_split=0.15,
        target_column="vol_1h",
        
        # Assets
        assets=["BTCUSDT"],
        
        # Reproducibility
        random_seed=42
    )
    
    print("Custom Configuration:")
    print(f"  - Hidden size: {config.hidden_size}")
    print(f"  - Layers: {config.num_layers}")
    print(f"  - Attention heads: {config.attention_heads}")
    print(f"  - Batch size: {config.batch_size}")
    print(f"  - Learning rate: {config.learning_rate}")
    print(f"  - Early stopping patience: {config.early_stopping_patience}")
    
    # Validate configuration
    config.validate()
    print("\n✅ Configuration is valid!")


if __name__ == "__main__":
    example_single_asset_training()
    example_multi_asset_training()
    example_custom_config()
    
    print("\n" + "=" * 60)
    print("✅ Examples completed!")
    print("\nNext steps:")
    print("1. Ensure you have preprocessed data in data/processed/ or data/binance/")
    print("2. Run: python training/train_lstm.py --asset BTCUSDT")
    print("3. Check models/ directory for saved models")
    print("=" * 60)
