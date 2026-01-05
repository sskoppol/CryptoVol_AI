#!/usr/bin/env python3
"""
Example script demonstrating how to use the PyTorch volatility forecasting models.
Shows model instantiation, forward passes, and integration with data processing.
"""

import torch
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from models.pytorch import (
    LSTMVolatilityModel,
    AttentionLSTMVolatilityModel
)


def example_basic_usage():
    """Example of basic model usage."""
    print("📚 PyTorch Models - Basic Usage Example")
    print("=" * 60)
    
    # Example 1: Create a standard LSTM model
    print("\n1️⃣ Creating Standard LSTM Model")
    print("-" * 60)
    
    input_size = 24  # Number of features per timestep
    hidden_size = 128
    num_layers = 2
    
    model = LSTMVolatilityModel(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=0.2,
        bidirectional=True,
        use_attention=False
    )
    
    print(f"   Model created:")
    print(f"   - Input size: {input_size}")
    print(f"   - Hidden size: {hidden_size}")
    print(f"   - Layers: {num_layers}")
    print(f"   - Bidirectional: True")
    print(f"   - Attention: False")
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"   - Parameters: {num_params:,}")
    
    # Example 2: Forward pass
    print("\n2️⃣ Forward Pass")
    print("-" * 60)
    
    batch_size = 8
    seq_len = 60  # Typical sequence length from data processing
    
    # Create dummy input (simulating data from dataset builder)
    x = torch.randn(batch_size, seq_len, input_size)
    
    # Forward pass
    output, attention_weights = model(x)
    
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {output.shape}")
    print(f"   Attention weights: {attention_weights}")
    
    # Example 3: Model with attention
    print("\n3️⃣ Creating Attention-Enhanced Model")
    print("-" * 60)
    
    attention_model = AttentionLSTMVolatilityModel(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=0.2,
        bidirectional=True,
        attention_heads=1
    )
    
    num_params_att = sum(p.numel() for p in attention_model.parameters())
    print(f"   Model created with attention")
    print(f"   - Parameters: {num_params_att:,}")
    
    # Forward pass with attention
    output_att, attention_weights_att = attention_model(x)
    
    print(f"   Output shape: {output_att.shape}")
    print(f"   Attention weights shape: {attention_weights_att.shape}")
    print(f"   Attention weights sum (per sample): {attention_weights_att.sum(dim=1)}")
    
    # Example 4: Using attention weights for interpretability
    print("\n4️⃣ Interpreting Attention Weights")
    print("-" * 60)
    
    # Get attention weights for a single sample
    sample_idx = 0
    weights = attention_weights_att[sample_idx].detach().numpy()
    
    # Find timesteps with highest attention
    top_k = 5
    top_indices = torch.topk(attention_weights_att[sample_idx], k=top_k).indices
    
    print(f"   Sample {sample_idx} - Top {top_k} timesteps by attention:")
    for i, idx in enumerate(top_indices):
        print(f"     {i+1}. Timestep {idx.item()}: {weights[idx.item()]:.4f}")
    
    # Example 5: Integration with data processing
    print("\n5️⃣ Integration with Data Processing")
    print("-" * 60)
    
    print("   Typical workflow:")
    print("   1. Load data → build_feature_dataframe()")
    print("   2. Create sequences → create_lstm_sequences()")
    print("   3. Initialize model → LSTMVolatilityModel()")
    print("   4. Train model → model(X), loss.backward(), optimizer.step()")
    print("   5. Evaluate → model.eval(), model(X)")
    
    print("\n   Example code snippet:")
    print("   ```python")
    print("   from data_processing import build_feature_dataframe, create_lstm_sequences")
    print("   from models.pytorch import AttentionLSTMVolatilityModel")
    print("   ")
    print("   # Prepare data")
    print("   df_features = build_feature_dataframe(df)")
    print("   X, y, feature_names = create_lstm_sequences(df_features, seq_len=60)")
    print("   ")
    print("   # Create model")
    print("   model = AttentionLSTMVolatilityModel(")
    print("       input_size=len(feature_names),")
    print("       hidden_size=128")
    print("   )")
    print("   ")
    print("   # Forward pass")
    print("   predictions, att_weights = model(X)")
    print("   ```")
    
    print("\n" + "=" * 60)
    print("✅ Example completed successfully!")
    print("=" * 60)


def example_training_setup():
    """Example of how to set up for training (without actual training)."""
    print("\n\n📚 PyTorch Models - Training Setup Example")
    print("=" * 60)
    
    # Model configuration
    input_size = 24
    hidden_size = 128
    
    # Create model
    model = AttentionLSTMVolatilityModel(
        input_size=input_size,
        hidden_size=hidden_size
    )
    
    # Example optimizer and loss
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.MSELoss()
    
    # Dummy data for demonstration
    batch_size = 16
    seq_len = 60
    x = torch.randn(batch_size, seq_len, input_size)
    y_true = torch.randn(batch_size, 1)
    
    print(f"\n📊 Training Setup:")
    print(f"   - Model: AttentionLSTMVolatilityModel")
    print(f"   - Input shape: {x.shape}")
    print(f"   - Target shape: {y_true.shape}")
    print(f"   - Optimizer: Adam (lr=0.001)")
    print(f"   - Loss: MSE")
    
    # Example training step (not actually training, just demonstrating)
    model.train()
    optimizer.zero_grad()
    
    # Forward pass
    y_pred, _ = model(x)
    
    # Compute loss
    loss = criterion(y_pred, y_true)
    
    # Backward pass
    loss.backward()
    
    # Update weights (commented out to avoid modifying model)
    # optimizer.step()
    
    print(f"\n   Forward pass completed:")
    print(f"   - Predictions shape: {y_pred.shape}")
    print(f"   - Loss: {loss.item():.6f}")
    print(f"   - Gradients computed: ✅")
    
    print("\n" + "=" * 60)
    print("✅ Training setup example completed!")
    print("=" * 60)


if __name__ == "__main__":
    example_basic_usage()
    example_training_setup()
