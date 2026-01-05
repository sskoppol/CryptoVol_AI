"""
LSTM-based Volatility Forecasting Models.

This module implements LSTM architectures for predicting cryptocurrency volatility
from sequence data. Supports both standard LSTM and attention-enhanced variants.

Design Decisions:
- Uses bidirectional LSTM to capture both forward and backward patterns
- Supports variable sequence lengths through masking
- Modular design allows easy extension (e.g., multi-modal inputs)
- Output layer uses linear projection to single volatility value
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple

from .attention import TemporalAttention, MultiHeadTemporalAttention


class LSTMVolatilityModel(nn.Module):
    """
    LSTM model for volatility forecasting.
    
    Architecture:
    1. Input Layer: Optional feature normalization/embedding
    2. LSTM Layer(s): Bidirectional LSTM to capture temporal patterns
    3. Output Layer: Linear projection to single volatility value
    
    The model processes sequences of features and predicts a single volatility value.
    Supports variable sequence lengths through proper masking (if needed).
    
    Args:
        input_size: Number of input features per timestep
        hidden_size: Size of LSTM hidden states (default: 128)
        num_layers: Number of LSTM layers (default: 2)
        dropout: Dropout probability for LSTM layers (default: 0.2)
        bidirectional: Whether to use bidirectional LSTM (default: True)
        use_attention: Whether to use attention mechanism (default: False)
        attention_heads: Number of attention heads if using multi-head attention (default: 1)
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = True,
        use_attention: bool = False,
        attention_heads: int = 1
    ):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.use_attention = use_attention
        
        # LSTM layer configuration
        # If bidirectional, output size is hidden_size * 2
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        
        # LSTM layer
        # Input: (batch, seq_len, input_size)
        # Output: (batch, seq_len, hidden_size * num_directions)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True  # Use batch_first for easier integration
        )
        
        # Attention mechanism (optional)
        if use_attention:
            if attention_heads > 1:
                self.attention = MultiHeadTemporalAttention(
                    hidden_size=lstm_output_size,
                    num_heads=attention_heads,
                    dropout=dropout
                )
            else:
                self.attention = TemporalAttention(
                    hidden_size=lstm_output_size,
                    dropout=dropout
                )
        else:
            self.attention = None
        
        # Output layer
        # Maps from LSTM output to single volatility value
        # If using attention, input is context vector (lstm_output_size)
        # If not using attention, we take the last hidden state (lstm_output_size)
        self.output_layer = nn.Sequential(
            nn.Linear(lstm_output_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1)  # Single volatility output
        )
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            mask: Optional mask tensor of shape (batch_size, seq_len)
                  True/1 for valid timesteps, False/0 for padding
                  
        Returns:
            Tuple of:
            - output: Volatility predictions of shape (batch_size, 1)
            - attention_weights: Attention weights if using attention,
                                None otherwise, shape (batch_size, seq_len)
        """
        batch_size, seq_len, input_size = x.shape
        
        if input_size != self.input_size:
            raise ValueError(
                f"Expected input_size {self.input_size}, got {input_size}"
            )
        
        # LSTM forward pass
        # lstm_outputs: (batch_size, seq_len, hidden_size * num_directions)
        # hidden, cell: (num_layers * num_directions, batch_size, hidden_size)
        lstm_outputs, (hidden, cell) = self.lstm(x)
        
        # Apply attention if enabled
        if self.use_attention and self.attention is not None:
            # Attention returns context vector and weights
            context, attention_weights = self.attention(lstm_outputs, mask)
            # context: (batch_size, lstm_output_size)
            output = self.output_layer(context)
            return output, attention_weights
        
        else:
            # Without attention, use the last hidden state
            # For bidirectional LSTM, concatenate forward and backward hidden states
            if self.bidirectional:
                # hidden: (2, batch_size, hidden_size) for 2 directions
                # Take last layer's forward and backward states
                forward_hidden = hidden[-2, :, :]  # (batch_size, hidden_size)
                backward_hidden = hidden[-1, :, :]  # (batch_size, hidden_size)
                final_hidden = torch.cat([forward_hidden, backward_hidden], dim=1)
            else:
                # hidden: (num_layers, batch_size, hidden_size)
                final_hidden = hidden[-1, :, :]  # (batch_size, hidden_size)
            
            # Project to output
            output = self.output_layer(final_hidden)
            return output, None
    
    def get_attention_weights(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        """
        Get attention weights for interpretability.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            mask: Optional mask tensor
            
        Returns:
            Attention weights of shape (batch_size, seq_len) or None
        """
        if not self.use_attention:
            return None
        
        _, attention_weights = self.forward(x, mask)
        return attention_weights


class AttentionLSTMVolatilityModel(LSTMVolatilityModel):
    """
    Convenience wrapper for LSTM model with attention enabled by default.
    
    This class is identical to LSTMVolatilityModel with use_attention=True.
    Provided for cleaner API when attention is always desired.
    
    Args:
        input_size: Number of input features per timestep
        hidden_size: Size of LSTM hidden states (default: 128)
        num_layers: Number of LSTM layers (default: 2)
        dropout: Dropout probability (default: 0.2)
        bidirectional: Whether to use bidirectional LSTM (default: True)
        attention_heads: Number of attention heads (default: 1)
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = True,
        attention_heads: int = 1
    ):
        super().__init__(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
            use_attention=True,  # Always use attention
            attention_heads=attention_heads
        )
