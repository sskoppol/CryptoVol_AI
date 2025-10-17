#!/usr/bin/env python3
"""
Mock Bitcoin data collector for demonstration purposes.
Generates realistic Bitcoin price data when Binance API is not accessible.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import json


class MockBinanceCollector:
    """Mock Bitcoin data collector that generates realistic price data."""
    
    def __init__(self):
        """Initialize the mock collector."""
        self.data_path = Path("./data/binance")
        self.data_path.mkdir(parents=True, exist_ok=True)
        
        # Base Bitcoin price (approximate current price)
        self.base_price = 45000.0
        
    def generate_realistic_btc_data(self, minutes: int = 100) -> pd.DataFrame:
        """Generate realistic Bitcoin OHLCV data.
        
        Args:
            minutes: Number of minutes of data to generate
            
        Returns:
            DataFrame with realistic OHLCV data
        """
        print(f"🎭 Generating {minutes} minutes of realistic Bitcoin data...")
        
        # Generate timestamps (1-minute intervals)
        end_time = datetime.now()
        start_time = end_time - timedelta(minutes=minutes)
        timestamps = pd.date_range(start=start_time, end=end_time, freq='1min')
        
        # Generate price movements using random walk with volatility
        np.random.seed(42)  # For reproducible results
        
        # Generate returns with realistic volatility
        volatility = 0.002  # 0.2% per minute (realistic for crypto)
        returns = np.random.normal(0, volatility, len(timestamps))
        
        # Add some trend and mean reversion
        trend = 0.00001  # Slight upward trend
        returns = returns + trend
        
        # Generate prices
        prices = [self.base_price]
        for ret in returns[1:]:
            new_price = prices[-1] * (1 + ret)
            prices.append(new_price)
        
        # Generate OHLC data
        data = []
        for i, (timestamp, close) in enumerate(zip(timestamps, prices)):
            # Generate realistic OHLC relationships
            volatility_factor = np.random.uniform(0.001, 0.005)
            
            high = close * (1 + np.random.uniform(0, volatility_factor))
            low = close * (1 - np.random.uniform(0, volatility_factor))
            open_price = prices[i-1] if i > 0 else close
            
            # Ensure OHLC relationships are valid
            high = max(high, open_price, close)
            low = min(low, open_price, close)
            
            # Generate realistic volume (inversely correlated with price stability)
            price_change = abs(close - open_price) / open_price
            base_volume = np.random.uniform(0.5, 2.0)  # Base volume in BTC
            volume = base_volume * (1 + price_change * 10)  # Higher volume on price changes
            
            data.append({
                'timestamp': timestamp,
                'open': round(open_price, 2),
                'high': round(high, 2),
                'low': round(low, 2),
                'close': round(close, 2),
                'volume': round(volume, 4),
                'symbol': 'BTCUSDT'
            })
        
        df = pd.DataFrame(data)
        return df
    
    def save_to_csv(self, data: pd.DataFrame) -> Path:
        """Save DataFrame to CSV file.
        
        Args:
            data: DataFrame to save
            
        Returns:
            Path to saved file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"mock_btc_data_{timestamp}.csv"
        filepath = self.data_path / filename
        
        data.to_csv(filepath, index=False)
        return filepath
    
    def validate_data(self, data: pd.DataFrame) -> bool:
        """Validate the generated data.
        
        Args:
            data: DataFrame to validate
            
        Returns:
            True if data is valid
        """
        if data.empty:
            print("❌ Data is empty")
            return False
        
        # Check for required columns
        required_columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        missing_columns = [col for col in required_columns if col not in data.columns]
        
        if missing_columns:
            print(f"❌ Missing columns: {missing_columns}")
            return False
        
        # Check for null values
        if data[['open', 'high', 'low', 'close', 'volume']].isnull().any().any():
            print("❌ Found null values in price data")
            return False
        
        # Check for negative prices
        if (data[['open', 'high', 'low', 'close']] < 0).any().any():
            print("❌ Found negative prices")
            return False
        
        # Check OHLC relationships
        invalid_ohlc = (data['high'] < data['low']).any() or \
                      (data['high'] < data['open']).any() or \
                      (data['high'] < data['close']).any() or \
                      (data['low'] > data['open']).any() or \
                      (data['low'] > data['close']).any()
        
        if invalid_ohlc:
            print("❌ Invalid OHLC relationships")
            return False
        
        print("✅ Data validation passed")
        return True
    
    def calculate_volatility_metrics(self, data: pd.DataFrame) -> dict:
        """Calculate volatility and other metrics.
        
        Args:
            data: DataFrame with price data
            
        Returns:
            Dictionary with calculated metrics
        """
        if len(data) < 2:
            return {}
        
        # Calculate returns
        returns = data['close'].pct_change().dropna()
        
        # Calculate volatility metrics
        volatility_1min = returns.std() * 100  # Percentage
        volatility_5min = returns.rolling(5).std().mean() * 100
        volatility_15min = returns.rolling(15).std().mean() * 100
        
        # Calculate additional metrics
        price_range = data['close'].max() - data['close'].min()
        price_change = ((data['close'].iloc[-1] - data['close'].iloc[0]) / data['close'].iloc[0]) * 100
        
        return {
            'volatility_1min': volatility_1min,
            'volatility_5min': volatility_5min,
            'volatility_15min': volatility_15min,
            'price_range_usd': price_range,
            'price_change_percent': price_change,
            'total_volume_btc': data['volume'].sum(),
            'avg_volume_btc': data['volume'].mean()
        }


def main():
    """Main function to generate mock Bitcoin data."""
    print("🚀 CryptoVol AI - Mock Bitcoin Data Generator")
    print("=" * 60)
    print("📝 Note: This generates realistic mock data for demonstration")
    print("=" * 60)
    
    collector = MockBinanceCollector()
    
    try:
        # Generate data
        btc_data = collector.generate_realistic_btc_data(minutes=100)
        
        if collector.validate_data(btc_data):
            # Save to CSV
            filepath = collector.save_to_csv(btc_data)
            
            print("\n" + "="*60)
            print("📊 MOCK DATA GENERATION SUMMARY")
            print("="*60)
            print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"Records generated: {len(btc_data)}")
            print(f"File saved: {filepath}")
            print(f"Time range: {btc_data['timestamp'].min()} to {btc_data['timestamp'].max()}")
            print(f"Price range: ${btc_data['close'].min():.2f} - ${btc_data['close'].max():.2f}")
            print(f"Starting price: ${btc_data['close'].iloc[0]:.2f}")
            print(f"Ending price: ${btc_data['close'].iloc[-1]:.2f}")
            
            # Calculate metrics
            metrics = collector.calculate_volatility_metrics(btc_data)
            if metrics:
                print(f"Price change: {metrics['price_change_percent']:.2f}%")
                print(f"Volatility (1min): {metrics['volatility_1min']:.4f}%")
                print(f"Volatility (5min): {metrics['volatility_5min']:.4f}%")
                print(f"Volatility (15min): {metrics['volatility_15min']:.4f}%")
                print(f"Total volume: {metrics['total_volume_btc']:.2f} BTC")
                print(f"Average volume: {metrics['avg_volume_btc']:.4f} BTC/min")
            
            print("="*60)
            print("✅ Mock Bitcoin data generation completed successfully!")
            
            # Show sample data
            print("\n📋 Sample data (first 5 rows):")
            print(btc_data.head().to_string(index=False))
            
            print("\n📋 Sample data (last 5 rows):")
            print(btc_data.tail().to_string(index=False))
            
            # Save metrics to JSON
            metrics_file = filepath.parent / f"metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(metrics_file, 'w') as f:
                json.dump(metrics, f, indent=2, default=str)
            print(f"\n📊 Metrics saved to: {metrics_file}")
            
        else:
            print("❌ Data validation failed")
            
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()
