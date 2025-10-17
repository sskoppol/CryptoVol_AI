"""
Binance data collector for real-time cryptocurrency price data.
Fetches OHLCV data using Binance REST API with proper error handling.
"""

import asyncio
import aiohttp
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List
from pathlib import Path
import json
import time

from .base_collector import BaseDataCollector
from ..utils.config import get_config
from ..utils.logger import get_logger


class BinanceDataCollector(BaseDataCollector):
    """Collector for Binance cryptocurrency data."""
    
    def __init__(self, data_path: Optional[Path] = None):
        """Initialize Binance data collector.
        
        Args:
            data_path: Path to save data (defaults to config setting)
        """
        config = get_config()
        if data_path is None:
            data_path = config.model.data_save_path / "binance"
        
        super().__init__("binance", data_path)
        
        self.base_url = "https://api.binance.com"
        self.api_key = config.binance.api_key
        self.secret_key = config.binance.secret_key
        
        # Rate limiting
        self.request_count = 0
        self.last_request_time = 0
        self.min_request_interval = 0.1  # 100ms between requests
        
        self.logger.info("Binance data collector initialized")
    
    async def _make_request(self, endpoint: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
        """Make a rate-limited request to Binance API.
        
        Args:
            endpoint: API endpoint
            params: Query parameters
            
        Returns:
            JSON response data
            
        Raises:
            Exception: If request fails
        """
        # Rate limiting
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.min_request_interval:
            await asyncio.sleep(self.min_request_interval - time_since_last)
        
        url = f"{self.base_url}{endpoint}"
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params) as response:
                    self.request_count += 1
                    self.last_request_time = time.time()
                    
                    if response.status == 200:
                        data = await response.json()
                        return data
                    else:
                        error_text = await response.text()
                        raise Exception(f"HTTP {response.status}: {error_text}")
                        
        except aiohttp.ClientError as e:
            raise Exception(f"Network error: {e}")
        except json.JSONDecodeError as e:
            raise Exception(f"JSON decode error: {e}")
    
    async def get_server_time(self) -> int:
        """Get Binance server time.
        
        Returns:
            Server timestamp in milliseconds
        """
        data = await self._make_request("/api/v3/time")
        return data["serverTime"]
    
    async def get_exchange_info(self) -> Dict[str, Any]:
        """Get exchange trading rules and symbol information.
        
        Returns:
            Exchange information including supported symbols
        """
        return await self._make_request("/api/v3/exchangeInfo")
    
    async def get_symbol_info(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get information about a specific trading symbol.
        
        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT')
            
        Returns:
            Symbol information or None if not found
        """
        exchange_info = await self.get_exchange_info()
        
        for symbol_info in exchange_info["symbols"]:
            if symbol_info["symbol"] == symbol.upper():
                return symbol_info
        
        return None
    
    async def fetch_klines(self, symbol: str, interval: str = "1m", 
                          limit: int = 1000, start_time: Optional[int] = None,
                          end_time: Optional[int] = None) -> List[List[Any]]:
        """Fetch kline/candlestick data from Binance.
        
        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT')
            interval: Kline interval (1m, 5m, 15m, 30m, 1h, 4h, 1d, etc.)
            limit: Number of klines to retrieve (max 1000)
            start_time: Start time in milliseconds
            end_time: End time in milliseconds
            
        Returns:
            List of kline data
        """
        params = {
            "symbol": symbol.upper(),
            "interval": interval,
            "limit": min(limit, 1000)
        }
        
        if start_time:
            params["startTime"] = start_time
        if end_time:
            params["endTime"] = end_time
        
        endpoint = "/api/v3/klines"
        data = await self._make_request(endpoint, params)
        
        return data
    
    def _parse_klines_to_dataframe(self, klines: List[List[Any]], symbol: str) -> pd.DataFrame:
        """Parse kline data into a pandas DataFrame.
        
        Args:
            klines: Raw kline data from Binance API
            symbol: Trading symbol
            
        Returns:
            DataFrame with OHLCV data
        """
        if not klines:
            return pd.DataFrame()
        
        df = pd.DataFrame(klines, columns=[
            'open_time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_asset_volume', 'number_of_trades',
            'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
        ])
        
        # Convert to appropriate data types
        df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
        df['close_time'] = pd.to_datetime(df['close_time'], unit='ms')
        df['timestamp'] = df['open_time']  # Use open time as primary timestamp
        
        numeric_columns = ['open', 'high', 'low', 'close', 'volume', 
                          'quote_asset_volume', 'number_of_trades',
                          'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume']
        
        for col in numeric_columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Add symbol column
        df['symbol'] = symbol.upper()
        
        # Select relevant columns
        columns = ['timestamp', 'symbol', 'open', 'high', 'low', 'close', 'volume',
                  'quote_asset_volume', 'number_of_trades']
        df = df[columns]
        
        # Sort by timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        return df
    
    async def fetch_data(self, symbol: str, interval: str = "1m", 
                        limit: int = 1000, **kwargs) -> pd.DataFrame:
        """Fetch OHLCV data for a symbol.
        
        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT')
            interval: Time interval for data
            limit: Number of records to fetch
            **kwargs: Additional parameters
            
        Returns:
            DataFrame with OHLCV data
        """
        self.logger.info(f"Fetching {symbol} data with interval {interval}")
        
        try:
            # Validate symbol exists
            symbol_info = await self.get_symbol_info(symbol)
            if not symbol_info:
                raise ValueError(f"Symbol {symbol} not found on Binance")
            
            # Fetch kline data
            klines = await self.fetch_klines(symbol, interval, limit)
            
            if not klines:
                self.logger.warning(f"No data returned for {symbol}")
                return pd.DataFrame()
            
            # Parse to DataFrame
            df = self._parse_klines_to_dataframe(klines, symbol)
            
            self.logger.info(f"Successfully fetched {len(df)} records for {symbol}")
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to fetch data for {symbol}: {e}")
            raise
    
    def validate_data(self, data: pd.DataFrame) -> bool:
        """Validate the fetched data.
        
        Args:
            data: DataFrame to validate
            
        Returns:
            True if data is valid, False otherwise
        """
        if data.empty:
            self.logger.warning("Data is empty")
            return False
        
        required_columns = ['timestamp', 'symbol', 'open', 'high', 'low', 'close', 'volume']
        missing_columns = [col for col in required_columns if col not in data.columns]
        
        if missing_columns:
            self.logger.error(f"Missing required columns: {missing_columns}")
            return False
        
        # Check for null values in critical columns
        critical_columns = ['open', 'high', 'low', 'close', 'volume']
        null_counts = data[critical_columns].isnull().sum()
        
        if null_counts.any():
            self.logger.warning(f"Found null values: {null_counts[null_counts > 0].to_dict()}")
            return False
        
        # Check for negative prices
        price_columns = ['open', 'high', 'low', 'close']
        negative_prices = (data[price_columns] < 0).any().any()
        
        if negative_prices:
            self.logger.error("Found negative prices in data")
            return False
        
        # Check for high > low relationship
        invalid_ohlc = (data['high'] < data['low']).any() or \
                      (data['high'] < data['open']).any() or \
                      (data['high'] < data['close']).any() or \
                      (data['low'] > data['open']).any() or \
                      (data['low'] > data['close']).any()
        
        if invalid_ohlc:
            self.logger.error("Invalid OHLC relationships found")
            return False
        
        self.logger.info("Data validation passed")
        return True
    
    async def collect_historical_data(self, symbol: str, days: int = 7, 
                                    interval: str = "1m") -> Path:
        """Collect historical data for a symbol.
        
        Args:
            symbol: Trading symbol
            days: Number of days of historical data
            interval: Time interval
            
        Returns:
            Path to saved CSV file
        """
        self.logger.info(f"Collecting {days} days of historical data for {symbol}")
        
        # Calculate time range
        end_time = int(time.time() * 1000)
        start_time = end_time - (days * 24 * 60 * 60 * 1000)
        
        # Collect data in chunks (Binance limit is 1000 records per request)
        all_data = []
        current_start = start_time
        
        while current_start < end_time:
            chunk_data = await self.fetch_klines(
                symbol, interval, 1000, 
                start_time=current_start, 
                end_time=end_time
            )
            
            if not chunk_data:
                break
            
            all_data.extend(chunk_data)
            
            # Update start time for next chunk
            last_timestamp = chunk_data[-1][0]
            current_start = last_timestamp + 1
            
            # Rate limiting
            await asyncio.sleep(0.1)
        
        # Parse and save data
        if all_data:
            df = self._parse_klines_to_dataframe(all_data, symbol)
            filepath = self.save_to_csv(df, symbol, "historical")
            self.logger.info(f"Saved historical data to {filepath}")
            return filepath
        else:
            raise Exception("No historical data collected")
    
    def get_data_summary(self, symbol: str) -> Dict[str, Any]:
        """Get detailed summary of collected data.
        
        Args:
            symbol: Trading symbol
            
        Returns:
            Dictionary with data summary
        """
        summary = super().get_data_summary(symbol, "data")
        
        if "error" in summary:
            return summary
        
        # Add Binance-specific metrics
        data = self.load_latest_csv(symbol)
        if data is not None and not data.empty:
            summary["price_range"] = {
                "min_price": data['close'].min(),
                "max_price": data['close'].max(),
                "avg_price": data['close'].mean(),
            }
            
            summary["volume_stats"] = {
                "total_volume": data['volume'].sum(),
                "avg_volume": data['volume'].mean(),
                "max_volume": data['volume'].max(),
            }
            
            # Calculate volatility
            if len(data) > 1:
                returns = data['close'].pct_change().dropna()
                summary["volatility"] = {
                    "mean_return": returns.mean(),
                    "std_return": returns.std(),
                    "sharpe_ratio": returns.mean() / returns.std() if returns.std() > 0 else 0,
                }
        
        return summary


async def main():
    """Example usage of BinanceDataCollector."""
    collector = BinanceDataCollector()
    
    try:
        # Collect recent Bitcoin data
        btc_data = await collector.collect_with_retry("BTCUSDT", limit=100)
        
        if btc_data is not None:
            # Save to CSV
            filepath = collector.save_to_csv(btc_data, "BTCUSDT")
            print(f"Data saved to: {filepath}")
            
            # Print summary
            summary = collector.get_data_summary("BTCUSDT")
            print(f"Data summary: {json.dumps(summary, indent=2, default=str)}")
        
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    asyncio.run(main())
