"""
Configuration management for CryptoVol AI system.
Handles environment variables, API keys, and application settings.
"""

import os
from pathlib import Path
from typing import Optional, Dict, Any
from pydantic_settings import BaseSettings
from pydantic import Field
from dotenv import load_dotenv


class BinanceConfig(BaseSettings):
    """Binance API configuration."""
    
    api_key: Optional[str] = Field(None, env="BINANCE_API_KEY")
    secret_key: Optional[str] = Field(None, env="BINANCE_SECRET_KEY")
    base_url: str = Field("https://api.binance.com", env="BINANCE_BASE_URL")
    
    class Config:
        env_prefix = "BINANCE_"


class TwitterConfig(BaseSettings):
    """Twitter API configuration."""
    
    api_key: Optional[str] = Field(None, env="TWITTER_API_KEY")
    api_secret: Optional[str] = Field(None, env="TWITTER_API_SECRET")
    access_token: Optional[str] = Field(None, env="TWITTER_ACCESS_TOKEN")
    access_token_secret: Optional[str] = Field(None, env="TWITTER_ACCESS_TOKEN_SECRET")
    bearer_token: Optional[str] = Field(None, env="TWITTER_BEARER_TOKEN")
    
    class Config:
        env_prefix = "TWITTER_"


class DatabaseConfig(BaseSettings):
    """Database configuration."""
    
    url: str = Field("sqlite:///./crypto_vol.db", env="DATABASE_URL")
    
    class Config:
        env_prefix = "DATABASE_"


class RedisConfig(BaseSettings):
    """Redis configuration for caching."""
    
    url: str = Field("redis://localhost:6379", env="REDIS_URL")
    
    class Config:
        env_prefix = "REDIS_"


class ModelConfig(BaseSettings):
    """Model configuration."""
    
    save_path: Path = Field(Path("./models/"), env="MODEL_SAVE_PATH")
    data_save_path: Path = Field(Path("./data/"), env="DATA_SAVE_PATH")
    
    # Model hyperparameters
    sequence_length: int = Field(60, env="SEQUENCE_LENGTH")  # 1 hour of minute data
    prediction_horizons: list = Field([60, 360, 1440], env="PREDICTION_HORIZONS")  # 1hr, 6hr, 24hr in minutes
    
    class Config:
        env_prefix = "MODEL_"


class AppConfig(BaseSettings):
    """Main application configuration."""
    
    environment: str = Field("development", env="ENVIRONMENT")
    log_level: str = Field("INFO", env="LOG_LEVEL")
    api_host: str = Field("0.0.0.0", env="API_HOST")
    api_port: int = Field(8000, env="API_PORT")
    debug: bool = Field(False, env="DEBUG")
    
    class Config:
        env_prefix = ""


class Config:
    """Main configuration class that combines all config sections."""
    
    def __init__(self, env_file: Optional[str] = None):
        """Initialize configuration with optional environment file."""
        if env_file:
            load_dotenv(env_file)
        else:
            # Try to load .env file in project root
            env_path = Path(__file__).parent.parent / ".env"
            if env_path.exists():
                load_dotenv(env_path)
        
        self.app = AppConfig()
        self.binance = BinanceConfig()
        self.twitter = TwitterConfig()
        self.database = DatabaseConfig()
        self.redis = RedisConfig()
        self.model = ModelConfig()
        
        # Ensure directories exist
        self._ensure_directories()
    
    def _ensure_directories(self) -> None:
        """Ensure required directories exist."""
        directories = [
            self.model.save_path,
            self.model.data_save_path,
            Path("./logs"),
            Path("./data/raw"),
            Path("./data/processed"),
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    def get_api_credentials(self, service: str) -> Dict[str, Any]:
        """Get API credentials for a specific service."""
        credentials = {
            "binance": {
                "api_key": self.binance.api_key,
                "secret_key": self.binance.secret_key,
                "base_url": self.binance.base_url,
            },
            "twitter": {
                "api_key": self.twitter.api_key,
                "api_secret": self.twitter.api_secret,
                "access_token": self.twitter.access_token,
                "access_token_secret": self.twitter.access_token_secret,
                "bearer_token": self.twitter.bearer_token,
            }
        }
        
        return credentials.get(service, {})
    
    def is_production(self) -> bool:
        """Check if running in production environment."""
        return self.app.environment.lower() == "production"
    
    def is_development(self) -> bool:
        """Check if running in development environment."""
        return self.app.environment.lower() == "development"


# Global config instance
config = Config()


def get_config() -> Config:
    """Get the global configuration instance."""
    return config
