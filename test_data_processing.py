#!/usr/bin/env python3
"""
Test script for data processing module.
Tests feature engineering and dataset construction functionality.
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from data_processing import (
    compute_returns,
    compute_volatility,
    compute_technical_indicators,
    build_feature_dataframe,
    create_lstm_sequences,
    create_multi_target_sequences,
    get_feature_statistics
)


def test_indicators():
    """Test technical indicator computation."""
    print("🧪 Testing Indicators Module")
    print("-" * 60)
    
    # Create sample OHLCV data
    dates = pd.date_range('2024-01-01', periods=200, freq='1min')
    np.random.seed(42)
    
    # Generate realistic price data
    prices = 45000 + np.cumsum(np.random.randn(200) * 50)
    
    df = pd.DataFrame({
        'timestamp': dates,
        'open': prices + np.random.randn(200) * 10,
        'high': prices + np.abs(np.random.randn(200) * 20),
        'low': prices - np.abs(np.random.randn(200) * 20),
        'close': prices,
        'volume': np.random.uniform(0.5, 2.0, 200),
        'symbol': 'BTCUSDT'
    })
    
    # Ensure high >= close >= low
    df['high'] = df[['high', 'close']].max(axis=1)
    df['low'] = df[['low', 'close']].min(axis=1)
    
    # Test compute_returns
    print("  ✓ Testing compute_returns...")
    df_returns = compute_returns(df.copy())
    assert 'return_1m' in df_returns.columns
    assert 'log_return' in df_returns.columns
    print("    ✅ Returns computed successfully")
    
    # Test compute_volatility
    print("  ✓ Testing compute_volatility...")
    df_vol = compute_volatility(df_returns.copy(), windows=[60, 360])
    assert 'vol_1h' in df_vol.columns
    assert 'vol_6h' in df_vol.columns
    print("    ✅ Volatility computed successfully")
    
    # Test compute_technical_indicators
    print("  ✓ Testing compute_technical_indicators...")
    df_indicators = compute_technical_indicators(df.copy())
    assert 'RSI' in df_indicators.columns
    assert 'MACD' in df_indicators.columns
    assert 'EMA_20' in df_indicators.columns
    assert 'EMA_50' in df_indicators.columns
    assert 'BB_upper' in df_indicators.columns
    print("    ✅ Technical indicators computed successfully")
    
    print("  ✅ All indicator tests passed!\n")
    return df_indicators


def test_feature_dataframe(df_base: pd.DataFrame):
    """Test feature dataframe building."""
    print("🧪 Testing Feature DataFrame Building")
    print("-" * 60)
    
    # Test build_feature_dataframe
    print("  ✓ Testing build_feature_dataframe...")
    df_features = build_feature_dataframe(df_base.copy(), drop_na=False)
    
    # Check for NaN values
    assert not df_features.isnull().any().any(), "Feature DataFrame contains NaN values"
    print("    ✅ No NaN values in feature DataFrame")
    
    # Check for required columns
    required_cols = ['vol_1h', 'vol_6h', 'vol_24h', 'RSI', 'MACD', 'EMA_20', 'EMA_50']
    missing_cols = [col for col in required_cols if col not in df_features.columns]
    assert len(missing_cols) == 0, f"Missing required columns: {missing_cols}"
    print("    ✅ All required features present")
    
    # Check data types
    numeric_cols = df_features.select_dtypes(include=[np.number]).columns
    print(f"    ✅ {len(numeric_cols)} numeric feature columns")
    
    print("  ✅ Feature DataFrame building test passed!\n")
    return df_features


def test_lstm_sequences(df_features: pd.DataFrame):
    """Test LSTM sequence creation."""
    print("🧪 Testing LSTM Sequence Creation")
    print("-" * 60)
    
    # Test single target sequences
    print("  ✓ Testing create_lstm_sequences (single target)...")
    X, y, feature_names = create_lstm_sequences(
        df_features.copy(),
        seq_len=60,
        target_col='vol_1h',
        stride=1
    )
    
    # Check tensor shapes
    assert len(X.shape) == 3, f"Expected 3D tensor, got shape {X.shape}"
    assert X.shape[1] == 60, f"Expected sequence length 60, got {X.shape[1]}"
    assert X.shape[2] == len(feature_names), "Feature dimension mismatch"
    assert len(y.shape) == 1, f"Expected 1D target tensor, got shape {y.shape}"
    assert X.shape[0] == y.shape[0], "Sample count mismatch"
    
    print(f"    ✅ X shape: {X.shape} (samples, timesteps, features)")
    print(f"    ✅ y shape: {y.shape} (samples,)")
    print(f"    ✅ Number of features: {len(feature_names)}")
    
    # Test multi-target sequences
    print("  ✓ Testing create_multi_target_sequences...")
    X_multi, y_multi, feature_names_multi, target_names = create_multi_target_sequences(
        df_features.copy(),
        seq_len=60,
        target_cols=['vol_1h', 'vol_6h', 'vol_24h'],
        stride=1
    )
    
    assert len(X_multi.shape) == 3, "Expected 3D tensor"
    assert len(y_multi.shape) == 2, "Expected 2D target tensor"
    assert y_multi.shape[1] == 3, "Expected 3 target variables"
    assert X_multi.shape[0] == y_multi.shape[0], "Sample count mismatch"
    
    print(f"    ✅ X_multi shape: {X_multi.shape}")
    print(f"    ✅ y_multi shape: {y_multi.shape}")
    print(f"    ✅ Target variables: {target_names}")
    
    print("  ✅ LSTM sequence creation tests passed!\n")
    return X, y, feature_names


def test_feature_statistics(df_features: pd.DataFrame):
    """Test feature statistics."""
    print("🧪 Testing Feature Statistics")
    print("-" * 60)
    
    stats = get_feature_statistics(df_features)
    
    assert 'num_features' in stats
    assert 'feature_names' in stats
    assert 'missing_values' in stats
    assert 'feature_ranges' in stats
    
    print(f"    ✅ Number of features: {stats['num_features']}")
    print(f"    ✅ Missing values: {sum(stats['missing_values'].values())}")
    print(f"    ✅ Statistics computed for {len(stats['feature_ranges'])} features")
    
    print("  ✅ Feature statistics test passed!\n")


def main():
    """Run all tests."""
    print("🚀 CryptoVol AI - Data Processing Module Tests")
    print("=" * 60)
    print()
    
    try:
        # Test 1: Indicators
        df_base = test_indicators()
        
        # Test 2: Feature DataFrame
        df_features = test_feature_dataframe(df_base)
        
        # Test 3: LSTM Sequences
        X, y, feature_names = test_lstm_sequences(df_features)
        
        # Test 4: Feature Statistics
        test_feature_statistics(df_features)
        
        # Summary
        print("=" * 60)
        print("📊 TEST SUMMARY")
        print("=" * 60)
        print("✅ All tests passed successfully!")
        print(f"\nFeature Engineering Results:")
        print(f"  - Total features: {len(feature_names)}")
        print(f"  - Sequence shape: {X.shape}")
        print(f"  - Target shape: {y.shape}")
        print(f"  - Sample sequences: {X.shape[0]}")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
