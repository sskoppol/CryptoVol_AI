#!/usr/bin/env python3
"""
Test script for PyTorch volatility forecasting models.
Tests model instantiation, forward passes, and attention mechanisms.
"""

import torch
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from models.pytorch import (
    LSTMVolatilityModel,
    AttentionLSTMVolatilityModel,
    TemporalAttention,
    MultiHeadTemporalAttention
)


def test_temporal_attention():
    """Test temporal attention mechanism."""
    print("🧪 Testing Temporal Attention")
    print("-" * 60)
    
    batch_size = 4
    seq_len = 60
    hidden_size = 128
    
    # Create attention module
    attention = TemporalAttention(hidden_size=hidden_size)
    
    # Create dummy LSTM outputs
    lstm_outputs = torch.randn(batch_size, seq_len, hidden_size)
    
    # Forward pass
    context, attention_weights = attention(lstm_outputs)
    
    # Check shapes
    assert context.shape == (batch_size, hidden_size), \
        f"Expected context shape ({batch_size}, {hidden_size}), got {context.shape}"
    assert attention_weights.shape == (batch_size, seq_len), \
        f"Expected weights shape ({batch_size}, {seq_len}), got {attention_weights.shape}"
    
    # Check that attention weights sum to 1
    weights_sum = attention_weights.sum(dim=1)
    assert torch.allclose(weights_sum, torch.ones(batch_size), atol=1e-5), \
        "Attention weights should sum to 1"
    
    print(f"  ✅ Context shape: {context.shape}")
    print(f"  ✅ Attention weights shape: {attention_weights.shape}")
    print(f"  ✅ Attention weights sum to 1: {weights_sum.mean():.6f}")
    
    # Test with mask
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    mask[0, 30:] = 0  # Mask last 30 timesteps for first sample
    
    context_masked, weights_masked = attention(lstm_outputs, mask)
    assert weights_masked[0, 30:].sum() < 1e-5, "Masked weights should be near zero"
    
    print(f"  ✅ Masking works correctly")
    print("  ✅ Temporal attention test passed!\n")


def test_multi_head_attention():
    """Test multi-head temporal attention."""
    print("🧪 Testing Multi-Head Temporal Attention")
    print("-" * 60)
    
    batch_size = 4
    seq_len = 60
    hidden_size = 128
    num_heads = 4
    
    # Create multi-head attention
    attention = MultiHeadTemporalAttention(
        hidden_size=hidden_size,
        num_heads=num_heads
    )
    
    # Create dummy LSTM outputs
    lstm_outputs = torch.randn(batch_size, seq_len, hidden_size)
    
    # Forward pass
    context, attention_weights = attention(lstm_outputs)
    
    # Check shapes
    assert context.shape == (batch_size, hidden_size), \
        f"Expected context shape ({batch_size}, {hidden_size}), got {context.shape}"
    assert attention_weights.shape == (batch_size, seq_len), \
        f"Expected weights shape ({batch_size}, {seq_len}), got {attention_weights.shape}"
    
    print(f"  ✅ Context shape: {context.shape}")
    print(f"  ✅ Attention weights shape: {attention_weights.shape}")
    print(f"  ✅ Multi-head attention test passed!\n")


def test_lstm_model():
    """Test LSTM volatility model without attention."""
    print("🧪 Testing LSTM Volatility Model (no attention)")
    print("-" * 60)
    
    batch_size = 8
    seq_len = 60
    input_size = 24
    hidden_size = 128
    
    # Create model
    model = LSTMVolatilityModel(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=2,
        dropout=0.2,
        bidirectional=True,
        use_attention=False
    )
    
    # Create dummy input
    x = torch.randn(batch_size, seq_len, input_size)
    
    # Forward pass
    output, attention_weights = model(x)
    
    # Check shapes
    assert output.shape == (batch_size, 1), \
        f"Expected output shape ({batch_size}, 1), got {output.shape}"
    assert attention_weights is None, "Should not have attention weights"
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    
    print(f"  ✅ Input shape: {x.shape}")
    print(f"  ✅ Output shape: {output.shape}")
    print(f"  ✅ Number of parameters: {num_params:,}")
    print(f"  ✅ Attention weights: {attention_weights}")
    print("  ✅ LSTM model (no attention) test passed!\n")
    
    return model


def test_lstm_model_with_attention():
    """Test LSTM volatility model with attention."""
    print("🧪 Testing LSTM Volatility Model (with attention)")
    print("-" * 60)
    
    batch_size = 8
    seq_len = 60
    input_size = 24
    hidden_size = 128
    
    # Create model with attention
    model = LSTMVolatilityModel(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=2,
        dropout=0.2,
        bidirectional=True,
        use_attention=True,
        attention_heads=1
    )
    
    # Create dummy input
    x = torch.randn(batch_size, seq_len, input_size)
    
    # Forward pass
    output, attention_weights = model(x)
    
    # Check shapes
    assert output.shape == (batch_size, 1), \
        f"Expected output shape ({batch_size}, 1), got {output.shape}"
    assert attention_weights is not None, "Should have attention weights"
    assert attention_weights.shape == (batch_size, seq_len), \
        f"Expected weights shape ({batch_size}, {seq_len}), got {attention_weights.shape}"
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    
    print(f"  ✅ Input shape: {x.shape}")
    print(f"  ✅ Output shape: {output.shape}")
    print(f"  ✅ Attention weights shape: {attention_weights.shape}")
    print(f"  ✅ Number of parameters: {num_params:,}")
    print("  ✅ LSTM model (with attention) test passed!\n")
    
    return model


def test_attention_lstm_wrapper():
    """Test attention-enabled LSTM wrapper class."""
    print("🧪 Testing AttentionLSTMVolatilityModel Wrapper")
    print("-" * 60)
    
    batch_size = 8
    seq_len = 60
    input_size = 24
    hidden_size = 128
    
    # Create model using wrapper
    model = AttentionLSTMVolatilityModel(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=2,
        dropout=0.2,
        bidirectional=True,
        attention_heads=1
    )
    
    # Verify attention is enabled
    assert model.use_attention, "Attention should be enabled"
    assert model.attention is not None, "Attention module should exist"
    
    # Forward pass
    x = torch.randn(batch_size, seq_len, input_size)
    output, attention_weights = model(x)
    
    assert output.shape == (batch_size, 1), "Output shape mismatch"
    assert attention_weights is not None, "Should have attention weights"
    
    print(f"  ✅ Attention enabled: {model.use_attention}")
    print(f"  ✅ Output shape: {output.shape}")
    print(f"  ✅ Attention weights shape: {attention_weights.shape}")
    print("  ✅ Attention wrapper test passed!\n")


def test_variable_sequence_length():
    """Test model with variable sequence lengths."""
    print("🧪 Testing Variable Sequence Lengths")
    print("-" * 60)
    
    batch_size = 4
    seq_len = 60
    input_size = 24
    hidden_size = 128
    
    model = AttentionLSTMVolatilityModel(
        input_size=input_size,
        hidden_size=hidden_size
    )
    
    # Create inputs with different sequence lengths (simulated with mask)
    x = torch.randn(batch_size, seq_len, input_size)
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    
    # Mask different lengths for each sample
    mask[0, 40:] = 0  # Sample 0: 40 timesteps
    mask[1, 50:] = 0  # Sample 1: 50 timesteps
    mask[2, 55:] = 0  # Sample 2: 55 timesteps
    # Sample 3: all 60 timesteps
    
    output, attention_weights = model(x, mask)
    
    assert output.shape == (batch_size, 1), "Output shape mismatch"
    assert attention_weights.shape == (batch_size, seq_len), "Weights shape mismatch"
    
    # Check that masked positions have near-zero attention
    assert attention_weights[0, 40:].sum() < 1e-3, "Masked weights should be small"
    
    print(f"  ✅ Handles variable sequence lengths with masking")
    print(f"  ✅ Output shape: {output.shape}")
    print("  ✅ Variable sequence length test passed!\n")


def test_model_integration():
    """Test model with realistic data shapes from dataset builder."""
    print("🧪 Testing Model Integration (Realistic Shapes)")
    print("-" * 60)
    
    # Simulate data from dataset builder
    # Typical shapes: (samples, seq_len=60, features=24)
    batch_size = 32
    seq_len = 60
    input_size = 24
    
    model = AttentionLSTMVolatilityModel(
        input_size=input_size,
        hidden_size=128,
        num_layers=2,
        dropout=0.2
    )
    
    # Simulate batch of sequences
    x = torch.randn(batch_size, seq_len, input_size)
    
    # Forward pass
    output, attention_weights = model(x)
    
    # Verify output
    assert output.shape == (batch_size, 1), "Output shape mismatch"
    
    # Test gradient flow
    loss = output.mean()
    loss.backward()
    
    # Check that gradients exist
    has_gradients = any(p.grad is not None for p in model.parameters())
    assert has_gradients, "Model should have gradients after backward pass"
    
    print(f"  ✅ Input shape: {x.shape}")
    print(f"  ✅ Output shape: {output.shape}")
    print(f"  ✅ Gradients computed: {has_gradients}")
    print(f"  ✅ Model ready for training!")
    print("  ✅ Integration test passed!\n")


def main():
    """Run all model tests."""
    print("🚀 CryptoVol AI - PyTorch Models Test Suite")
    print("=" * 60)
    print()
    
    try:
        # Test attention mechanisms
        test_temporal_attention()
        test_multi_head_attention()
        
        # Test models
        test_lstm_model()
        test_lstm_model_with_attention()
        test_attention_lstm_wrapper()
        
        # Test advanced features
        test_variable_sequence_length()
        test_model_integration()
        
        # Summary
        print("=" * 60)
        print("📊 TEST SUMMARY")
        print("=" * 60)
        print("✅ All model tests passed successfully!")
        print("\nModel Features:")
        print("  - ✅ Standard LSTM model")
        print("  - ✅ Attention-enhanced LSTM")
        print("  - ✅ Multi-head attention support")
        print("  - ✅ Variable sequence length support")
        print("  - ✅ Gradient computation")
        print("  - ✅ Production-ready architecture")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
