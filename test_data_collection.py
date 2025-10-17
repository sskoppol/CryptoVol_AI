#!/usr/bin/env python3
"""
Test script for CryptoVol AI data collection functionality.
Tests both mock and real data collection capabilities.
"""

import pandas as pd
import asyncio
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from mock_btc_collector import MockBinanceCollector
from simple_btc_collector import SimpleBinanceCollector


def test_mock_collector():
    """Test the mock Bitcoin data collector."""
    print("🧪 Testing Mock Bitcoin Data Collector")
    print("-" * 50)
    
    collector = MockBinanceCollector()
    
    try:
        # Generate test data
        data = collector.generate_realistic_btc_data(minutes=10)
        
        # Validate data
        is_valid = collector.validate_data(data)
        
        if is_valid:
            print(f"✅ Mock collector test passed")
            print(f"   Generated {len(data)} records")
            print(f"   Price range: ${data['close'].min():.2f} - ${data['close'].max():.2f}")
            print(f"   Time range: {data['timestamp'].min()} to {data['timestamp'].max()}")
            
            # Test saving
            filepath = collector.save_to_csv(data)
            print(f"   Data saved to: {filepath}")
            
            # Test metrics calculation
            metrics = collector.calculate_volatility_metrics(data)
            print(f"   Volatility (1min): {metrics.get('volatility_1min', 0):.4f}%")
            
            return True
        else:
            print("❌ Mock collector validation failed")
            return False
            
    except Exception as e:
        print(f"❌ Mock collector test failed: {e}")
        return False


async def test_real_collector():
    """Test the real Binance data collector."""
    print("\n🧪 Testing Real Binance Data Collector")
    print("-" * 50)
    
    collector = SimpleBinanceCollector()
    
    try:
        # Try to fetch real data
        data = await collector.fetch_btc_data(limit=10)
        
        # Validate data
        is_valid = collector.validate_data(data)
        
        if is_valid:
            print(f"✅ Real collector test passed")
            print(f"   Fetched {len(data)} records")
            print(f"   Price range: ${data['close'].min():.2f} - ${data['close'].max():.2f}")
            print(f"   Latest price: ${data['close'].iloc[-1]:.2f}")
            
            # Test saving
            filepath = collector.save_to_csv(data)
            print(f"   Data saved to: {filepath}")
            
            return True
        else:
            print("❌ Real collector validation failed")
            return False
            
    except Exception as e:
        print(f"❌ Real collector test failed: {e}")
        print("   This is expected if Binance API is not accessible")
        return False


def test_data_structure():
    """Test data structure and file organization."""
    print("\n🧪 Testing Data Structure")
    print("-" * 50)
    
    # Check if data directory exists
    data_path = Path("./data")
    if not data_path.exists():
        print("❌ Data directory does not exist")
        return False
    
    # Check if binance subdirectory exists
    binance_path = data_path / "binance"
    if not binance_path.exists():
        print("❌ Binance data directory does not exist")
        return False
    
    # Check for CSV files
    csv_files = list(binance_path.glob("*.csv"))
    if csv_files:
        print(f"✅ Found {len(csv_files)} CSV files")
        for file in csv_files:
            print(f"   - {file.name}")
        
        # Test reading one CSV file
        try:
            df = pd.read_csv(csv_files[0])
            print(f"✅ Successfully read CSV file: {len(df)} records")
            print(f"   Columns: {list(df.columns)}")
            return True
        except Exception as e:
            print(f"❌ Failed to read CSV file: {e}")
            return False
    else:
        print("⚠️  No CSV files found (run mock_btc_collector.py first)")
        return True


def test_configuration():
    """Test configuration system."""
    print("\n🧪 Testing Configuration System")
    print("-" * 50)
    
    try:
        from utils.config import get_config
        config = get_config()
        
        print("✅ Configuration system loaded successfully")
        print(f"   Environment: {config.app.environment}")
        print(f"   Log level: {config.app.log_level}")
        print(f"   Data path: {config.model.data_save_path}")
        print(f"   Model path: {config.model.save_path}")
        
        return True
        
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False


def test_logging():
    """Test logging system."""
    print("\n🧪 Testing Logging System")
    print("-" * 50)
    
    try:
        from utils.logger import get_logger
        logger = get_logger("test")
        
        logger.info("Test log message")
        logger.warning("Test warning message")
        logger.error("Test error message")
        
        print("✅ Logging system working")
        print("   Check logs/ directory for log files")
        
        return True
        
    except Exception as e:
        print(f"❌ Logging test failed: {e}")
        return False


async def main():
    """Run all tests."""
    print("🚀 CryptoVol AI - Data Collection Tests")
    print("=" * 60)
    
    tests = [
        ("Mock Collector", test_mock_collector),
        ("Real Collector", test_real_collector),
        ("Data Structure", test_data_structure),
        ("Configuration", test_configuration),
        ("Logging", test_logging),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            if asyncio.iscoroutinefunction(test_func):
                result = await test_func()
            else:
                result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 TEST SUMMARY")
    print("=" * 60)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:20} {status}")
        if result:
            passed += 1
    
    print("-" * 60)
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! Data collection system is ready.")
    else:
        print("⚠️  Some tests failed. Check the output above for details.")
    
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
