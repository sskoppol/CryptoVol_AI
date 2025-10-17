#!/usr/bin/env python3
"""
Bitcoin data collection script for CryptoVol AI.
Fetches real-time Bitcoin price data from Binance API and saves to CSV.
"""

import asyncio
import sys
from pathlib import Path
import json
from datetime import datetime

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from data_collection.binance_collector import BinanceDataCollector
from utils.logger import get_logger


async def collect_bitcoin_data():
    """Collect Bitcoin price data from Binance."""
    logger = get_logger(__name__)
    
    try:
        # Initialize collector
        collector = BinanceDataCollector()
        logger.info("Starting Bitcoin data collection...")
        
        # Collect recent Bitcoin data (last 100 minutes)
        btc_data = await collector.collect_with_retry(
            symbol="BTCUSDT",
            interval="1m",
            limit=100
        )
        
        if btc_data is not None and not btc_data.empty:
            # Save to CSV
            filepath = collector.save_to_csv(btc_data, "BTCUSDT", "btc_realtime")
            logger.info(f"✅ Bitcoin data saved to: {filepath}")
            
            # Print data summary
            print("\n" + "="*50)
            print("BITCOIN DATA COLLECTION SUMMARY")
            print("="*50)
            print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"Records collected: {len(btc_data)}")
            print(f"Data saved to: {filepath}")
            print(f"Time range: {btc_data['timestamp'].min()} to {btc_data['timestamp'].max()}")
            print(f"Price range: ${btc_data['close'].min():.2f} - ${btc_data['close'].max():.2f}")
            print(f"Latest price: ${btc_data['close'].iloc[-1]:.2f}")
            print(f"Volume (last hour): {btc_data['volume'].sum():.2f} BTC")
            
            # Calculate simple volatility
            if len(btc_data) > 1:
                returns = btc_data['close'].pct_change().dropna()
                volatility = returns.std() * 100
                print(f"Volatility (std): {volatility:.4f}%")
            
            print("="*50)
            
            # Get detailed summary
            summary = collector.get_data_summary("BTCUSDT")
            logger.info(f"Data summary: {json.dumps(summary, indent=2, default=str)}")
            
        else:
            logger.error("❌ Failed to collect Bitcoin data")
            return False
            
    except Exception as e:
        logger.error(f"❌ Error during Bitcoin data collection: {e}")
        return False
    
    return True


async def collect_historical_data():
    """Collect historical Bitcoin data."""
    logger = get_logger(__name__)
    
    try:
        collector = BinanceDataCollector()
        logger.info("Collecting historical Bitcoin data...")
        
        # Collect 7 days of historical data
        filepath = await collector.collect_historical_data(
            symbol="BTCUSDT",
            days=7,
            interval="1m"
        )
        
        logger.info(f"✅ Historical data saved to: {filepath}")
        print(f"\nHistorical data collected: {filepath}")
        
    except Exception as e:
        logger.error(f"❌ Error collecting historical data: {e}")


def main():
    """Main function to run data collection."""
    print("🚀 CryptoVol AI - Bitcoin Data Collection")
    print("=" * 50)
    
    # Ask user what to collect
    print("Choose collection type:")
    print("1. Real-time data (last 100 minutes)")
    print("2. Historical data (last 7 days)")
    print("3. Both")
    
    try:
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == "1":
            asyncio.run(collect_bitcoin_data())
        elif choice == "2":
            asyncio.run(collect_historical_data())
        elif choice == "3":
            print("\nCollecting real-time data...")
            asyncio.run(collect_bitcoin_data())
            print("\nCollecting historical data...")
            asyncio.run(collect_historical_data())
        else:
            print("Invalid choice. Please run the script again.")
            
    except KeyboardInterrupt:
        print("\n\n⏹️  Data collection interrupted by user.")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")


if __name__ == "__main__":
    main()
