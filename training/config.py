"""
Training configuration for CryptoVol AI.

This module contains hyperparameters, asset lists, and training settings.
"""

from dataclasses import dataclass
from typing import List, Optional
from pathlib import Path


@dataclass
class TrainingConfig:
    """
    Configuration class for model training.
    
    Attributes:
        # Model hyperparameters
        hidden_size: LSTM hidden state size
        num_layers: Number of LSTM layers
        dropout: Dropout probability
        bidirectional: Whether to use bidirectional LSTM
        use_attention: Whether to use attention mechanism
        attention_heads: Number of attention heads (if using multi-head)
        
        # Training hyperparameters
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
        num_epochs: Number of training epochs
        weight_decay: L2 regularization coefficient
        early_stopping_patience: Number of epochs to wait before early stopping
        
        # Data hyperparameters
        sequence_length: Length of input sequences (timesteps)
        train_split: Proportion of data for training (0-1)
        val_split: Proportion of data for validation (0-1)
        target_column: Target volatility column name
        
        # Asset configuration
        assets: List of cryptocurrency symbols to train on
        data_path: Path to preprocessed data directory
        
        # Output configuration
        model_save_path: Path to save trained models
        checkpoint_dir: Directory for saving checkpoints
        save_best_only: Whether to save only the best model
        
        # Reproducibility
        random_seed: Random seed for reproducibility
    """
    
    # Model hyperparameters
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.2
    bidirectional: bool = True
    use_attention: bool = True
    attention_heads: int = 1
    
    # Training hyperparameters
    batch_size: int = 32
    learning_rate: float = 0.001
    num_epochs: int = 100
    weight_decay: float = 1e-5
    early_stopping_patience: int = 10
    
    # Data hyperparameters
    sequence_length: int = 60
    train_split: float = 0.7
    val_split: float = 0.15
    target_column: str = "vol_1h"
    
    # Asset configuration
    assets: List[str] = None
    data_path: Optional[Path] = None
    
    # Output configuration
    model_save_path: Optional[Path] = None
    checkpoint_dir: Optional[Path] = None
    save_best_only: bool = True
    
    # Reproducibility
    random_seed: int = 42
    
    def __post_init__(self):
        """Initialize default paths and asset list."""
        try:
            import sys
            from pathlib import Path
            sys.path.append(str(Path(__file__).parent.parent))
            from utils.config import get_config
            
            config = get_config()
            
            # Set default data path
            if self.data_path is None:
                self.data_path = config.model.data_save_path / "processed"
            
            # Set default model save path
            if self.model_save_path is None:
                self.model_save_path = config.model.save_path
            
            # Set default checkpoint directory
            if self.checkpoint_dir is None:
                self.checkpoint_dir = config.model.save_path / "checkpoints"
        except ImportError:
            # Fallback if utils.config not available
            if self.data_path is None:
                self.data_path = Path("./data/processed")
            if self.model_save_path is None:
                self.model_save_path = Path("./models")
            if self.checkpoint_dir is None:
                self.checkpoint_dir = Path("./models/checkpoints")
        
        # Set default asset list
        if self.assets is None:
            self.assets = ["BTCUSDT"]  # Default to Bitcoin
        
        # Ensure directories exist
        self.model_save_path.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def validate(self) -> None:
        """Validate configuration parameters."""
        assert 0 < self.train_split < 1, "train_split must be between 0 and 1"
        assert 0 < self.val_split < 1, "val_split must be between 0 and 1"
        assert self.train_split + self.val_split < 1, \
            "train_split + val_split must be less than 1 (test set needed)"
        assert self.batch_size > 0, "batch_size must be positive"
        assert self.learning_rate > 0, "learning_rate must be positive"
        assert self.num_epochs > 0, "num_epochs must be positive"
        assert 0 <= self.dropout < 1, "dropout must be between 0 and 1"
        assert self.hidden_size > 0, "hidden_size must be positive"
        assert self.sequence_length > 0, "sequence_length must be positive"


# Default configuration
DEFAULT_CONFIG = TrainingConfig()

# Asset lists for different scenarios
COMMON_ASSETS = ["BTCUSDT", "ETHUSDT"]
MAJOR_ASSETS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "ADAUSDT", "SOLUSDT"]
ALL_ASSETS = COMMON_ASSETS + ["BNBUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", 
                              "SOLUSDT", "MATICUSDT", "DOTUSDT", "LTCUSDT"]
