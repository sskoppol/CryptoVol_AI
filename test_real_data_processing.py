#!/usr/bin/env python3
"""
Test data processing with real CSV data from the data collection module.
"""

import pandas as pd
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from data_processing import build_feature_dataframe, create_lstm_sequences, get_feature_statistics


def test_with_real_data():
    """Test data processing with actual CSV data."""
    print("🧪 Testing Data Processing with Real CSV Data")
    print("=" * 60)
    
    # Load a real CSV file
    data_path = Path("data/binance")
    csv_files = list(data_path.glob("mock_btc_data_*.csv"))
    
    if not csv_files:
        print("❌ No CSV files found in data/binance/")
        print("   Please run mock_btc_collector.py first")
        return False
    
    csv_file = csv_files[0]
    print(f"📂 Loading data from: {csv_file}")
    
    # Load data
    df = pd.read_csv(csv_file)
    print(f"   ✅ Loaded {len(df)} rows")
    print(f"   Columns: {list(df.columns)}")
    
    # Convert timestamp if needed
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Build feature dataframe
    print("\n🔧 Building feature dataframe...")
    df_features = build_feature_dataframe(df, drop_na=True)
    print(f"   ✅ Feature dataframe: {len(df_features)} rows, {len(df_features.columns)} columns")
    
    # Show feature statistics
    print("\n📊 Feature Statistics:")
    stats = get_feature_statistics(df_features)
    print(f"   - Number of numeric features: {stats['num_features']}")
    print(f"   - Missing values: {sum(stats['missing_values'].values())}")
    
    # Create LSTM sequences
    if len(df_features) >= 61:  # Need at least seq_len + 1 rows
        print("\n🔧 Creating LSTM sequences...")
        X, y, feature_names = create_lstm_sequences(
            df_features,
            seq_len=60,
            target_col='vol_1h'
        )
        print(f"   ✅ Created {X.shape[0]} sequences")
        print(f"   ✅ Sequence shape: {X.shape} (samples, timesteps, features)")
        print(f"   ✅ Target shape: {y.shape}")
        print(f"   ✅ Number of features: {len(feature_names)}")
        
        # Show sample feature names
        print(f"\n   Sample features (first 10):")
        for feat in feature_names[:10]:
            print(f"     - {feat}")
        if len(feature_names) > 10:
            print(f"     ... and {len(feature_names) - 10} more")
    else:
        print(f"\n⚠️  Not enough data for sequences (need at least 61 rows, got {len(df_features)})")
    
    print("\n" + "=" * 60)
    print("✅ Real data processing test completed successfully!")
    print("=" * 60)
    
    return True


if __name__ == "__main__":
    success = test_with_real_data()
    sys.exit(0 if success else 1)
