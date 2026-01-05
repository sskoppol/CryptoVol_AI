#!/usr/bin/env python3
"""
Example script demonstrating how to use the data processing module
for feature engineering and dataset construction.
"""

import pandas as pd
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))

from data_processing import (
    build_feature_dataframe,
    create_lstm_sequences,
    create_multi_target_sequences,
    get_feature_statistics
)


def example_usage():
    """Example of using the data processing module."""
    print("📚 Data Processing Module - Usage Example")
    print("=" * 60)
    
    # Example 1: Load your data (e.g., from CSV)
    print("\n1️⃣ Loading Data")
    print("-" * 60)
    
    # For this example, create sample data
    # In practice, you would load from CSV:
    # df = pd.read_csv("data/binance/your_data.csv")
    
    dates = pd.date_range('2024-01-01', periods=500, freq='1min')
    import numpy as np
    np.random.seed(42)
    prices = 45000 + np.cumsum(np.random.randn(500) * 50)
    
    df = pd.DataFrame({
        'timestamp': dates,
        'open': prices + np.random.randn(500) * 10,
        'high': prices + np.abs(np.random.randn(500) * 20),
        'low': prices - np.abs(np.random.randn(500) * 20),
        'close': prices,
        'volume': np.random.uniform(0.5, 2.0, 500),
        'symbol': 'BTCUSDT'
    })
    df['high'] = df[['high', 'close']].max(axis=1)
    df['low'] = df[['low', 'close']].min(axis=1)
    
    print(f"   Loaded {len(df)} rows")
    print(f"   Columns: {list(df.columns)}")
    
    # Example 2: Build feature dataframe
    print("\n2️⃣ Building Feature DataFrame")
    print("-" * 60)
    
    df_features = build_feature_dataframe(df, drop_na=True)
    
    print(f"   ✅ Created feature dataframe with {len(df_features)} rows")
    print(f"   ✅ Total columns: {len(df_features.columns)}")
    
    # Show some key features
    key_features = ['close', 'vol_1h', 'vol_6h', 'vol_24h', 'RSI', 'MACD', 'EMA_20', 'BB_upper']
    available_features = [f for f in key_features if f in df_features.columns]
    print(f"\n   Key features available:")
    for feat in available_features:
        print(f"     - {feat}")
    
    # Example 3: Create LSTM sequences (single target)
    print("\n3️⃣ Creating LSTM Sequences (Single Target)")
    print("-" * 60)
    
    X, y, feature_names = create_lstm_sequences(
        df_features,
        seq_len=60,
        target_col='vol_1h',
        stride=1
    )
    
    print(f"   ✅ Input sequences (X): {X.shape}")
    print(f"      - {X.shape[0]} samples")
    print(f"      - {X.shape[1]} timesteps per sequence")
    print(f"      - {X.shape[2]} features per timestep")
    print(f"   ✅ Targets (y): {y.shape}")
    print(f"      - {y.shape[0]} target values")
    
    # Example 4: Create multi-target sequences
    print("\n4️⃣ Creating Multi-Target Sequences")
    print("-" * 60)
    
    X_multi, y_multi, feature_names_multi, target_names = create_multi_target_sequences(
        df_features,
        seq_len=60,
        target_cols=['vol_1h', 'vol_6h', 'vol_24h'],
        stride=1
    )
    
    print(f"   ✅ Input sequences (X): {X_multi.shape}")
    print(f"   ✅ Targets (y): {y_multi.shape}")
    print(f"      - Predicting {len(target_names)} horizons: {target_names}")
    
    # Example 5: Get feature statistics
    print("\n5️⃣ Feature Statistics")
    print("-" * 60)
    
    stats = get_feature_statistics(df_features)
    print(f"   ✅ Number of features: {stats['num_features']}")
    print(f"   ✅ Missing values: {sum(stats['missing_values'].values())}")
    
    # Show ranges for a few key features
    print(f"\n   Sample feature ranges:")
    sample_features = ['close', 'vol_1h', 'RSI', 'MACD'][:3]
    for feat in sample_features:
        if feat in stats['feature_ranges']:
            r = stats['feature_ranges'][feat]
            print(f"     - {feat}: [{r['min']:.4f}, {r['max']:.4f}] (mean: {r['mean']:.4f})")
    
    print("\n" + "=" * 60)
    print("✅ Example completed successfully!")
    print("\nNext steps:")
    print("  - Use X and y tensors for model training")
    print("  - X is ready for PyTorch LSTM models")
    print("  - Consider normalization/scaling before training")
    print("=" * 60)


if __name__ == "__main__":
    example_usage()
