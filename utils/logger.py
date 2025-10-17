"""
Logging configuration for CryptoVol AI system.
Provides structured logging with file rotation and different log levels.
"""

import sys
from pathlib import Path
from typing import Optional
from loguru import logger
from .config import get_config


class LoggerManager:
    """Manages application logging configuration."""
    
    def __init__(self):
        """Initialize logger with configuration."""
        self.config = get_config()
        self._setup_logger()
    
    def _setup_logger(self) -> None:
        """Configure logger with appropriate handlers and formatting."""
        # Remove default handler
        logger.remove()
        
        # Console handler with colored output
        logger.add(
            sys.stdout,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                   "<level>{level: <8}</level> | "
                   "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
                   "<level>{message}</level>",
            level=self.config.app.log_level,
            colorize=True,
            enqueue=True
        )
        
        # File handler with rotation
        log_file = Path("logs") / "crypto_vol.log"
        log_file.parent.mkdir(exist_ok=True)
        
        logger.add(
            log_file,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
            level="DEBUG",  # Always log debug to file
            rotation="100 MB",
            retention="30 days",
            compression="zip",
            enqueue=True
        )
        
        # Error file handler
        error_log_file = Path("logs") / "errors.log"
        logger.add(
            error_log_file,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
            level="ERROR",
            rotation="50 MB",
            retention="90 days",
            compression="zip",
            enqueue=True
        )
        
        # Data collection specific log file
        data_log_file = Path("logs") / "data_collection.log"
        logger.add(
            data_log_file,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
            level="INFO",
            rotation="50 MB",
            retention="30 days",
            compression="zip",
            enqueue=True,
            filter=lambda record: "data_collection" in record["name"]
        )
    
    def get_logger(self, name: str) -> logger:
        """Get a logger instance with the specified name."""
        return logger.bind(name=name)


# Global logger manager
_logger_manager = LoggerManager()


def get_logger(name: str) -> logger:
    """Get a logger instance for the specified module/component.
    
    Args:
        name: Name of the logger (typically __name__)
        
    Returns:
        Configured logger instance
    """
    return _logger_manager.get_logger(name)


def setup_data_collection_logger() -> logger:
    """Get a logger specifically for data collection operations.
    
    Returns:
        Logger configured for data collection logging
    """
    return get_logger("data_collection")


def setup_model_logger() -> logger:
    """Get a logger specifically for model operations.
    
    Returns:
        Logger configured for model logging
    """
    return get_logger("model")


def setup_api_logger() -> logger:
    """Get a logger specifically for API operations.
    
    Returns:
        Logger configured for API logging
    """
    return get_logger("api")


# Example usage:
# from utils.logger import get_logger
# logger = get_logger(__name__)
# logger.info("Application started")
