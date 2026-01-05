"""
Temporal Attention Mechanism for LSTM Models.

This module implements attention mechanisms that allow the model to focus on
important timesteps in the input sequence, improving volatility prediction accuracy.

Design Decisions:
- Uses additive attention (Bahdanau-style) which is more interpretable
- Supports masking for variable-length sequences
- Returns both attention weights and weighted context vector
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class TemporalAttention(nn.Module):
    """
    Temporal attention mechanism over LSTM outputs.
    
    This attention module computes attention weights over all timesteps in the
    sequence and returns a weighted combination of the LSTM hidden states.
    
    Architecture:
    - Takes LSTM outputs (hidden states) as input
    - Computes attention scores using a learned query vector
    - Applies softmax to get attention weights
    - Returns weighted context vector and attention weights
    
    Args:
        hidden_size: Size of LSTM hidden states (must match LSTM output)
        attention_size: Size of attention layer (default: same as hidden_size)
        dropout: Dropout probability (default: 0.1)
    """
    
    def __init__(
        self,
        hidden_size: int,
        attention_size: Optional[int] = None,
        dropout: float = 0.1
    ):
        super().__init__()
        
        if attention_size is None:
            attention_size = hidden_size
        
        self.hidden_size = hidden_size
        self.attention_size = attention_size
        
        # Learnable query vector (context vector)
        # This is initialized randomly and learned during training
        self.query = nn.Parameter(torch.randn(attention_size, requires_grad=True))
        
        # Attention scoring network
        # Maps hidden states to attention scores
        # Uses additive attention: score = W * tanh(W_h * h + W_q * q)
        self.W_h = nn.Linear(hidden_size, attention_size, bias=False)
        self.W_q = nn.Linear(attention_size, attention_size, bias=False)
        self.v = nn.Linear(attention_size, 1, bias=False)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Initialize query vector with small random values
        nn.init.normal_(self.query, mean=0.0, std=0.1)
    
    def forward(
        self,
        lstm_outputs: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute attention-weighted context vector from LSTM outputs.
        
        Args:
            lstm_outputs: Tensor of shape (batch_size, seq_len, hidden_size)
                         Output from LSTM layer
            mask: Optional mask tensor of shape (batch_size, seq_len)
                  True/1 for valid timesteps, False/0 for padding
                  If None, all timesteps are considered valid
                  
        Returns:
            Tuple of:
            - context: Weighted context vector of shape (batch_size, hidden_size)
            - attention_weights: Attention weights of shape (batch_size, seq_len)
        """
        batch_size, seq_len, hidden_size = lstm_outputs.shape
        
        if hidden_size != self.hidden_size:
            raise ValueError(
                f"LSTM output size {hidden_size} doesn't match "
                f"attention hidden_size {self.hidden_size}"
            )
        
        # Expand query to batch dimension: (batch_size, attention_size)
        query_expanded = self.query.unsqueeze(0).expand(batch_size, -1)
        
        # Transform LSTM outputs: (batch_size, seq_len, attention_size)
        h_transformed = self.W_h(lstm_outputs)
        
        # Transform query: (batch_size, attention_size) -> (batch_size, 1, attention_size)
        q_transformed = self.W_q(query_expanded).unsqueeze(1)
        
        # Compute attention scores using additive attention
        # Add query to each timestep: (batch_size, seq_len, attention_size)
        scores = self.v(torch.tanh(h_transformed + q_transformed))
        # scores: (batch_size, seq_len, 1)
        scores = scores.squeeze(-1)  # (batch_size, seq_len)
        
        # Apply mask if provided (set masked positions to large negative value)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Compute attention weights using softmax
        attention_weights = F.softmax(scores, dim=1)  # (batch_size, seq_len)
        
        # Compute weighted context vector
        # Apply dropout to LSTM outputs for regularization (not to weights)
        # This maintains the sum-to-1 property of attention weights
        lstm_outputs_dropout = self.dropout(lstm_outputs)
        
        # attention_weights: (batch_size, seq_len, 1) after unsqueeze
        # lstm_outputs: (batch_size, seq_len, hidden_size)
        # context: (batch_size, hidden_size)
        context = torch.sum(
            attention_weights.unsqueeze(-1) * lstm_outputs_dropout,
            dim=1
        )
        
        return context, attention_weights


class MultiHeadTemporalAttention(nn.Module):
    """
    Multi-head temporal attention for capturing different aspects of the sequence.
    
    Uses multiple attention heads to attend to different patterns in the data,
    similar to Transformer architecture but applied to LSTM outputs.
    
    Args:
        hidden_size: Size of LSTM hidden states
        num_heads: Number of attention heads (default: 4)
        dropout: Dropout probability (default: 0.1)
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})"
            )
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        # Multiple attention heads
        self.attention_heads = nn.ModuleList([
            TemporalAttention(self.head_dim, dropout=dropout)
            for _ in range(num_heads)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        lstm_outputs: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply multi-head attention to LSTM outputs.
        
        Args:
            lstm_outputs: Tensor of shape (batch_size, seq_len, hidden_size)
            mask: Optional mask tensor of shape (batch_size, seq_len)
                  
        Returns:
            Tuple of:
            - context: Weighted context vector (batch_size, hidden_size)
            - attention_weights: Average attention weights (batch_size, seq_len)
        """
        batch_size, seq_len, hidden_size = lstm_outputs.shape
        
        # Split hidden states into multiple heads
        # Reshape: (batch_size, seq_len, hidden_size) 
        #       -> (batch_size, seq_len, num_heads, head_dim)
        #       -> (batch_size, num_heads, seq_len, head_dim)
        lstm_outputs_reshaped = lstm_outputs.view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        
        # Apply each attention head
        contexts = []
        attention_weights_list = []
        
        for i, attention_head in enumerate(self.attention_heads):
            # Extract head: (batch_size, seq_len, head_dim)
            head_outputs = lstm_outputs_reshaped[:, i, :, :]
            
            # Apply attention
            context, weights = attention_head(head_outputs, mask)
            contexts.append(context)
            attention_weights_list.append(weights)
        
        # Concatenate contexts from all heads
        # contexts: list of (batch_size, head_dim) -> (batch_size, hidden_size)
        context = torch.cat(contexts, dim=1)
        
        # Average attention weights across heads for interpretability
        attention_weights = torch.stack(attention_weights_list, dim=0).mean(dim=0)
        
        # Apply output projection
        context = self.output_proj(context)
        context = self.dropout(context)
        
        return context, attention_weights
