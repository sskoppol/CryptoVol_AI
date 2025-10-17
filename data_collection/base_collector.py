"""
Base data collector class providing common functionality for all data sources.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
import pandas as pd
from pathlib import Path
import asyncio
from ..utils.logger import get_logger


class BaseDataCollector(ABC):
    """Abstract base class for data collectors."""
    
    def __init__(self, name: str, data_path: Path):
        """Initialize base collector.
        
        Args:
            name: Name of the data collector
            data_path: Path to save collected data
        """
        self.name = name
        self.data_path = data_path
        self.logger = get_logger(f"data_collection.{name}")
        
        # Ensure data directory exists
        self.data_path.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"Initialized {name} data collector")
    
    @abstractmethod
    async def fetch_data(self, symbol: str, **kwargs) -> pd.DataFrame:
        """Fetch data for a given symbol.
        
        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT')
            **kwargs: Additional parameters for data fetching
            
        Returns:
            DataFrame containing the fetched data
        """
        pass
    
    @abstractmethod
    def validate_data(self, data: pd.DataFrame) -> bool:
        """Validate the fetched data.
        
        Args:
            data: DataFrame to validate
            
        Returns:
            True if data is valid, False otherwise
        """
        pass
    
    def save_to_csv(self, data: pd.DataFrame, symbol: str, 
                   filename_prefix: str = "data") -> Path:
        """Save DataFrame to CSV file.
        
        Args:
            data: DataFrame to save
            symbol: Trading symbol
            filename_prefix: Prefix for the filename
            
        Returns:
            Path to the saved file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{filename_prefix}_{symbol}_{timestamp}.csv"
        filepath = self.data_path / filename
        
        try:
            data.to_csv(filepath, index=False)
            self.logger.info(f"Saved {len(data)} records to {filepath}")
            return filepath
        except Exception as e:
            self.logger.error(f"Failed to save data to {filepath}: {e}")
            raise
    
    def load_latest_csv(self, symbol: str, filename_prefix: str = "data") -> Optional[pd.DataFrame]:
        """Load the most recent CSV file for a symbol.
        
        Args:
            symbol: Trading symbol
            filename_prefix: Prefix for the filename
            
        Returns:
            DataFrame with the latest data, or None if no file found
        """
        pattern = f"{filename_prefix}_{symbol}_*.csv"
        files = list(self.data_path.glob(pattern))
        
        if not files:
            self.logger.warning(f"No CSV files found for symbol {symbol}")
            return None
        
        # Sort by modification time and get the latest
        latest_file = max(files, key=lambda f: f.stat().st_mtime)
        
        try:
            data = pd.read_csv(latest_file)
            self.logger.info(f"Loaded {len(data)} records from {latest_file}")
            return data
        except Exception as e:
            self.logger.error(f"Failed to load data from {latest_file}: {e}")
            return None
    
    def append_to_csv(self, data: pd.DataFrame, symbol: str, 
                     filename_prefix: str = "data") -> Path:
        """Append new data to existing CSV file or create new one.
        
        Args:
            data: DataFrame to append
            symbol: Trading symbol
            filename_prefix: Prefix for the filename
            
        Returns:
            Path to the file
        """
        # Try to load existing data
        existing_data = self.load_latest_csv(symbol, filename_prefix)
        
        if existing_data is not None:
            # Append new data
            combined_data = pd.concat([existing_data, data], ignore_index=True)
            # Remove duplicates based on timestamp
            combined_data = combined_data.drop_duplicates(subset=['timestamp'], keep='last')
            combined_data = combined_data.sort_values('timestamp').reset_index(drop=True)
        else:
            combined_data = data
        
        return self.save_to_csv(combined_data, symbol, filename_prefix)
    
    async def collect_with_retry(self, symbol: str, max_retries: int = 3, 
                               retry_delay: float = 1.0, **kwargs) -> Optional[pd.DataFrame]:
        """Collect data with retry logic.
        
        Args:
            symbol: Trading symbol
            max_retries: Maximum number of retry attempts
            retry_delay: Delay between retries in seconds
            **kwargs: Additional parameters for data fetching
            
        Returns:
            DataFrame with collected data, or None if all retries failed
        """
        for attempt in range(max_retries + 1):
            try:
                self.logger.info(f"Fetching data for {symbol} (attempt {attempt + 1})")
                data = await self.fetch_data(symbol, **kwargs)
                
                if self.validate_data(data):
                    self.logger.info(f"Successfully fetched {len(data)} records for {symbol}")
                    return data
                else:
                    self.logger.warning(f"Data validation failed for {symbol}")
                    
            except Exception as e:
                self.logger.error(f"Attempt {attempt + 1} failed for {symbol}: {e}")
                
                if attempt < max_retries:
                    self.logger.info(f"Retrying in {retry_delay} seconds...")
                    await asyncio.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff
        
        self.logger.error(f"Failed to fetch data for {symbol} after {max_retries + 1} attempts")
        return None
    
    def get_data_summary(self, symbol: str, filename_prefix: str = "data") -> Dict[str, Any]:
        """Get summary statistics for collected data.
        
        Args:
            symbol: Trading symbol
            filename_prefix: Prefix for the filename
            
        Returns:
            Dictionary with data summary statistics
        """
        data = self.load_latest_csv(symbol, filename_prefix)
        
        if data is None:
            return {"error": "No data found"}
        
        summary = {
            "symbol": symbol,
            "total_records": len(data),
            "date_range": {
                "start": data['timestamp'].min() if 'timestamp' in data.columns else None,
                "end": data['timestamp'].max() if 'timestamp' in data.columns else None,
            },
            "columns": list(data.columns),
            "memory_usage": data.memory_usage(deep=True).sum(),
        }
        
        # Add numeric column statistics
        numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns
        if len(numeric_columns) > 0:
            summary["numeric_stats"] = data[numeric_columns].describe().to_dict()
        
        return summary
