#!/usr/bin/env python3
"""
Simple Bitcoin data collector script.
Fetches Bitcoin price data from Binance API and saves to CSV.
"""

import asyncio
import aiohttp
import pandas as pd
from datetime import datetime
from pathlib import Path
import json
import time


class SimpleBinanceCollector:
    """Simple Binance data collector without complex dependencies."""
    
    def __init__(self):
        """Initialize the collector."""
        self.base_url = "https://api.binance.com"
        self.data_path = Path("./data/binance")
        self.data_path.mkdir(parents=True, exist_ok=True)
        
    async def fetch_btc_data(self, limit: int = 100) -> pd.DataFrame:
        """Fetch Bitcoin price data from Binance.
        
        Args:
            limit: Number of records to fetch (max 1000)
            
        Returns:
            DataFrame with OHLCV data
        """
        endpoint = "/api/v3/klines"
        params = {
            "symbol": "BTCUSDT",
            "interval": "1m",
            "limit": min(limit, 1000)
        }
        
        url = f"{self.base_url}{endpoint}"
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        
                        # Parse kline data
                        df = pd.DataFrame(data, columns=[
                            'open_time', 'open', 'high', 'low', 'close', 'volume',
                            'close_time', 'quote_asset_volume', 'number_of_trades',
                            'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
                        ])
                        
                        # Convert to appropriate data types
                        df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
                        df['close_time'] = pd.to_datetime(df['close_time'], unit='ms')
                        df['timestamp'] = df['open_time']
                        
                        # Convert numeric columns
                        numeric_columns = ['open', 'high', 'low', 'close', 'volume']
                        for col in numeric_columns:
                            df[col] = pd.to_numeric(df[col], errors='coerce')
                        
                        # Select relevant columns
                        columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
                        df = df[columns]
                        
                        # Add symbol
                        df['symbol'] = 'BTCUSDT'
                        
                        return df
                    else:
                        error_text = await response.text()
                        raise Exception(f"HTTP {response.status}: {error_text}")
                        
        except Exception as e:
            raise Exception(f"Failed to fetch data: {e}")
    
    def save_to_csv(self, data: pd.DataFrame) -> Path:
        """Save DataFrame to CSV file.
        
        Args:
            data: DataFrame to save
            
        Returns:
            Path to saved file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"btc_data_{timestamp}.csv"
        filepath = self.data_path / filename
        
        data.to_csv(filepath, index=False)
        return filepath
    
    def validate_data(self, data: pd.DataFrame) -> bool:
        """Validate the fetched data.
        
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
        
        print("✅ Data validation passed")
        return True


async def main():
    """Main function to collect Bitcoin data."""
    print("🚀 CryptoVol AI - Simple Bitcoin Data Collection")
    print("=" * 60)
    
    collector = SimpleBinanceCollector()
    
    try:
        print("📡 Fetching Bitcoin data from Binance...")
        btc_data = await collector.fetch_btc_data(limit=100)
        
        if collector.validate_data(btc_data):
            # Save to CSV
            filepath = collector.save_to_csv(btc_data)
            
            print("\n" + "="*60)
            print("📊 DATA COLLECTION SUMMARY")
            print("="*60)
            print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"Records collected: {len(btc_data)}")
            print(f"File saved: {filepath}")
            print(f"Time range: {btc_data['timestamp'].min()} to {btc_data['timestamp'].max()}")
            print(f"Price range: ${btc_data['close'].min():.2f} - ${btc_data['close'].max():.2f}")
            print(f"Latest price: ${btc_data['close'].iloc[-1]:.2f}")
            print(f"Volume (last 100 minutes): {btc_data['volume'].sum():.2f} BTC")
            
            # Calculate volatility
            if len(btc_data) > 1:
                returns = btc_data['close'].pct_change().dropna()
                volatility = returns.std() * 100
                print(f"Volatility (std): {volatility:.4f}%")
            
            print("="*60)
            print("✅ Bitcoin data collection completed successfully!")
            
            # Show first few rows
            print("\n📋 Sample data:")
            print(btc_data.head().to_string(index=False))
            
        else:
            print("❌ Data validation failed")
            
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    asyncio.run(main())
