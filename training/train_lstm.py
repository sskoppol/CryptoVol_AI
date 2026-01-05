"""
Training script for LSTM volatility forecasting models.

This module provides functionality to:
- Load and preprocess data
- Train models with train/validation split
- Evaluate metrics (MSE, RMSE, directional accuracy)
- Save model checkpoints
- Support multiple crypto assets
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import json
from datetime import datetime

import sys
sys.path.append(str(Path(__file__).parent.parent))

from data_processing import build_feature_dataframe, create_lstm_sequences
from models.pytorch import LSTMVolatilityModel, AttentionLSTMVolatilityModel
from training.metrics import compute_all_metrics, compute_rmse, compute_directional_accuracy
from training.config import TrainingConfig, DEFAULT_CONFIG

try:
    from utils.logger import get_logger
    from utils.config import get_config
except ImportError:
    # Fallback for testing
    import logging
    logging.basicConfig(level=logging.INFO)
    logger_obj = logging.getLogger("training")
    
    def get_logger(name):
        return logging.getLogger(name)
    
    class MockConfig:
        class Model:
            data_save_path = Path("./data")
            save_path = Path("./models")
    
    def get_config():
        return MockConfig()


class EarlyStopping:
    """
    Early stopping callback to stop training when validation loss stops improving.
    """
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as an improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False
    
    def __call__(self, val_loss: float) -> bool:
        """
        Check if training should stop.
        
        Args:
            val_loss: Current validation loss
            
        Returns:
            True if training should stop, False otherwise
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


def set_random_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_data_for_asset(
    asset: str,
    data_path: Path,
    config: TrainingConfig
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Load and preprocess data for a specific asset.
    
    Args:
        asset: Cryptocurrency symbol (e.g., 'BTCUSDT')
        data_path: Path to data directory
        config: Training configuration
        
    Returns:
        Tuple of (feature_dataframe, None if not found)
    """
    logger = get_logger("training.data_loader")
    
    # Try to find data file
    # Check multiple possible locations and patterns
    df = None
    
    # Check processed data directory first
    if (data_path / f"{asset}_features.csv").exists():
        logger.info(f"Loading data from {data_path / f'{asset}_features.csv'}")
        df = pd.read_csv(data_path / f"{asset}_features.csv")
    elif (data_path / f"{asset.lower()}_features.csv").exists():
        logger.info(f"Loading data from {data_path / f'{asset.lower()}_features.csv'}")
        df = pd.read_csv(data_path / f"{asset.lower()}_features.csv")
    else:
        # Try binance data directory (raw data)
        binance_path = data_path.parent / "binance" if data_path.name == "processed" else data_path / "binance"
        if binance_path.exists():
            # Look for CSV files matching the asset
            csv_files = list(binance_path.glob(f"*{asset}*.csv"))
            if csv_files:
                # Get most recent file
                csv_file = max(csv_files, key=lambda f: f.stat().st_mtime)
                logger.info(f"Loading raw data from {csv_file}")
                df = pd.read_csv(csv_file)
    
    if df is None:
        logger.warning(f"No data found for {asset}")
        return None, None
    
    # Ensure timestamp is datetime
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Build feature dataframe
    try:
        df_features = build_feature_dataframe(df, drop_na=True)
        logger.info(f"Loaded {len(df_features)} rows for {asset}")
        return df_features, df
    except Exception as e:
        logger.error(f"Error processing data for {asset}: {e}")
        return None, None


def split_data(
    X: torch.Tensor,
    y: torch.Tensor,
    train_split: float,
    val_split: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Split data into train, validation, and test sets.
    
    Args:
        X: Input sequences, shape (samples, seq_len, features)
        y: Target values, shape (samples,)
        train_split: Proportion for training (0-1)
        val_split: Proportion for validation (0-1)
        
    Returns:
        Tuple of (X_train, y_train, X_val, y_val, X_test, y_test)
    """
    n_samples = len(X)
    
    # Calculate split indices
    train_end = int(n_samples * train_split)
    val_end = train_end + int(n_samples * val_split)
    
    # Split data
    X_train = X[:train_end]
    y_train = y[:train_end]
    X_val = X[train_end:val_end]
    y_val = y[train_end:val_end]
    X_test = X[val_end:]
    y_test = y[val_end:]
    
    return X_train, y_train, X_val, y_val, X_test, y_test


def create_dataloaders(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    batch_size: int,
    shuffle_train: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Create PyTorch DataLoaders for training and validation.
    
    Args:
        X_train: Training sequences
        y_train: Training targets
        X_val: Validation sequences
        y_val: Validation targets
        batch_size: Batch size
        shuffle_train: Whether to shuffle training data
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=0  # Set to 0 for compatibility
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, val_loader


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device
) -> float:
    """
    Train model for one epoch.
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to run on
        
    Returns:
        Average training loss
    """
    model.train()
    total_loss = 0.0
    n_batches = 0
    
    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        y_pred, _ = model(X_batch)
        y_pred = y_pred.squeeze()
        
        # Compute loss
        loss = criterion(y_pred, y_batch)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / n_batches if n_batches > 0 else 0.0


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, Dict[str, float]]:
    """
    Validate model on validation set.
    
    Args:
        model: PyTorch model
        val_loader: Validation data loader
        criterion: Loss function
        device: Device to run on
        
    Returns:
        Tuple of (average loss, metrics dictionary)
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0
    
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            # Forward pass
            y_pred, _ = model(X_batch)
            y_pred = y_pred.squeeze()
            
            # Compute loss
            loss = criterion(y_pred, y_batch)
            total_loss += loss.item()
            n_batches += 1
            
            # Collect predictions and targets
            all_predictions.append(y_pred.cpu())
            all_targets.append(y_batch.cpu())
    
    # Concatenate all predictions and targets
    predictions = torch.cat(all_predictions)
    targets = torch.cat(all_targets)
    
    # Compute metrics
    avg_loss = total_loss / n_batches if n_batches > 0 else 0.0
    metrics = compute_all_metrics(predictions, targets)
    
    return avg_loss, metrics


def train_model(
    asset: str,
    config: TrainingConfig,
    device: Optional[torch.device] = None
) -> Tuple[nn.Module, Dict[str, any]]:
    """
    Train a volatility forecasting model for a specific asset.
    
    Args:
        asset: Cryptocurrency symbol
        config: Training configuration
        device: Device to run on (default: CPU)
        
    Returns:
        Tuple of (trained_model, training_history)
    """
    logger = get_logger(f"training.{asset}")
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info(f"Training model for {asset} on {device}")
    
    # Set random seed for reproducibility
    set_random_seed(config.random_seed)
    
    # Load data
    logger.info("Loading data...")
    df_features, df_raw = load_data_for_asset(asset, config.data_path, config)
    
    if df_features is None:
        raise ValueError(f"Could not load data for {asset}")
    
    # Create sequences
    logger.info("Creating sequences...")
    X, y, feature_names = create_lstm_sequences(
        df_features,
        seq_len=config.sequence_length,
        target_col=config.target_column
    )
    
    logger.info(f"Created {len(X)} sequences with {len(feature_names)} features")
    
    # Split data
    logger.info("Splitting data...")
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(
        X, y, config.train_split, config.val_split
    )
    
    logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Create data loaders
    train_loader, val_loader = create_dataloaders(
        X_train, y_train, X_val, y_val, config.batch_size
    )
    
    # Create model
    logger.info("Creating model...")
    input_size = len(feature_names)
    
    if config.use_attention:
        model = AttentionLSTMVolatilityModel(
            input_size=input_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout,
            bidirectional=config.bidirectional,
            attention_heads=config.attention_heads
        )
    else:
        model = LSTMVolatilityModel(
            input_size=input_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout,
            bidirectional=config.bidirectional,
            use_attention=False
        )
    
    model = model.to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model created with {num_params:,} parameters")
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    
    # Early stopping
    early_stopping = EarlyStopping(
        patience=config.early_stopping_patience,
        min_delta=1e-6
    )
    
    # Training loop
    logger.info("Starting training...")
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_metrics': []
    }
    
    best_val_loss = float('inf')
    best_model_state = None
    
    for epoch in range(config.num_epochs):
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_metrics = validate(model, val_loader, criterion, device)
        
        # Record history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_metrics'].append(val_metrics)
        
        # Log progress
        if (epoch + 1) % 10 == 0 or epoch == 0:
            logger.info(
                f"Epoch {epoch+1}/{config.num_epochs} - "
                f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, "
                f"Val RMSE: {val_metrics['rmse']:.6f}, "
                f"Dir Acc: {val_metrics['directional_accuracy']:.4f}"
            )
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
        
        # Early stopping
        if early_stopping(val_loss):
            logger.info(f"Early stopping at epoch {epoch+1}")
            break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        logger.info(f"Loaded best model (val_loss: {best_val_loss:.6f})")
    
    # Final evaluation on test set
    logger.info("Evaluating on test set...")
    test_dataset = TensorDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)
    
    test_loss, test_metrics = validate(model, test_loader, criterion, device)
    
    logger.info(f"Test Loss: {test_loss:.6f}")
    logger.info(f"Test RMSE: {test_metrics['rmse']:.6f}")
    logger.info(f"Test MAE: {test_metrics['mae']:.6f}")
    logger.info(f"Test MAPE: {test_metrics['mape']:.2f}%")
    logger.info(f"Test Directional Accuracy: {test_metrics['directional_accuracy']:.4f}")
    
    # Save model
    model_save_path = config.model_save_path / f"{asset}_model.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'input_size': input_size,
        'feature_names': feature_names,
        'test_metrics': test_metrics,
        'history': history
    }, model_save_path)
    logger.info(f"Model saved to {model_save_path}")
    
    return model, {
        'history': history,
        'test_metrics': test_metrics,
        'model_path': model_save_path
    }


def train_multiple_assets(
    config: TrainingConfig,
    device: Optional[torch.device] = None
) -> Dict[str, Dict]:
    """
    Train models for multiple assets.
    
    Args:
        config: Training configuration
        device: Device to run on
        
    Returns:
        Dictionary mapping asset names to training results
    """
    logger = get_logger("training.multi_asset")
    logger.info(f"Training models for {len(config.assets)} assets: {config.assets}")
    
    results = {}
    
    for asset in config.assets:
        try:
            logger.info(f"\n{'='*60}")
            logger.info(f"Training {asset}")
            logger.info(f"{'='*60}")
            
            model, result = train_model(asset, config, device)
            results[asset] = result
            
        except Exception as e:
            logger.error(f"Error training {asset}: {e}")
            results[asset] = {'error': str(e)}
    
    # Print summary
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    
    for asset, result in results.items():
        if 'error' in result:
            print(f"{asset}: ERROR - {result['error']}")
        else:
            metrics = result['test_metrics']
            print(f"{asset}:")
            print(f"  RMSE: {metrics['rmse']:.6f}")
            print(f"  MAE: {metrics['mae']:.6f}")
            print(f"  MAPE: {metrics['mape']:.2f}%")
            print(f"  Directional Accuracy: {metrics['directional_accuracy']:.4f}")
            print(f"  Model saved: {result['model_path']}")
    
    print("="*60)
    
    return results


def main():
    """Main training function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train LSTM volatility models")
    parser.add_argument("--asset", type=str, help="Single asset to train (e.g., BTCUSDT)")
    parser.add_argument("--assets", nargs="+", help="Multiple assets to train")
    parser.add_argument("--config", type=str, help="Path to config file (JSON)")
    parser.add_argument("--epochs", type=int, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, help="Batch size")
    parser.add_argument("--lr", type=float, help="Learning rate")
    
    args = parser.parse_args()
    
    # Load or create config
    config = DEFAULT_CONFIG
    if args.config:
        # Load from file (simplified - could add JSON loading)
        pass
    
    # Override config with command line arguments
    if args.epochs:
        config.num_epochs = args.epochs
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.lr:
        config.learning_rate = args.lr
    
    # Set assets
    if args.asset:
        config.assets = [args.asset]
    elif args.assets:
        config.assets = args.assets
    
    # Validate config
    config.validate()
    
    # Train
    if len(config.assets) == 1:
        train_model(config.assets[0], config)
    else:
        train_multiple_assets(config)


if __name__ == "__main__":
    main()
