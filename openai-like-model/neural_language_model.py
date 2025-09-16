"""
OpenAI-like Neural Language Model
=================================

This module implements a transformer-based language model similar to GPT architecture
with configurable sizes and advanced features for text generation.

Features:
- Multi-head attention mechanisms
- Positional encoding
- Layer normalization
- Residual connections
- Configurable model sizes
- Efficient inference
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass
import json
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ModelConfig:
    """Configuration class for the language model."""
    vocab_size: int = 50257  # GPT-2 vocabulary size
    max_position_embeddings: int = 1024
    hidden_size: int = 768
    num_attention_heads: int = 12
    num_hidden_layers: int = 12
    intermediate_size: int = 3072
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    layer_norm_eps: float = 1e-5
    initializer_range: float = 0.02
    temperature: float = 1.0
    top_p: float = 0.9
    top_k: int = 50
    max_length: int = 512

    @classmethod
    def small(cls):
        """Small model configuration (117M parameters)"""
        return cls(
            hidden_size=768,
            num_attention_heads=12,
            num_hidden_layers=12,
            intermediate_size=3072
        )
    
    @classmethod
    def medium(cls):
        """Medium model configuration (345M parameters)"""
        return cls(
            hidden_size=1024,
            num_attention_heads=16,
            num_hidden_layers=24,
            intermediate_size=4096
        )
    
    @classmethod
    def large(cls):
        """Large model configuration (762M parameters)"""
        return cls(
            hidden_size=1280,
            num_attention_heads=20,
            num_hidden_layers=36,
            intermediate_size=5120
        )

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for transformer models."""
    
    def __init__(self, max_position_embeddings: int, hidden_size: int):
        super().__init__()
        
        pe = torch.zeros(max_position_embeddings, hidden_size)
        position = torch.arange(0, max_position_embeddings, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, hidden_size, 2).float() * 
                           (-math.log(10000.0) / hidden_size))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]

class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism."""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        
        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)
        
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        self.output_projection = nn.Linear(config.hidden_size, config.hidden_size)
        
    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)
    
    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        query_layer = self.transpose_for_scores(self.query(hidden_states))
        key_layer = self.transpose_for_scores(self.key(hidden_states))
        value_layer = self.transpose_for_scores(self.value(hidden_states))
        
        # Compute attention scores
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        
        # Apply attention mask if provided
        if attention_mask is not None:
            attention_scores += attention_mask
        
        # Apply causal mask for autoregressive generation
        seq_length = attention_scores.size(-1)
        causal_mask = torch.triu(torch.ones(seq_length, seq_length), diagonal=1).bool()
        attention_scores.masked_fill_(causal_mask.to(attention_scores.device), float('-inf'))
        
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)
        
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        
        output = self.output_projection(context_layer)
        return output

class FeedForward(nn.Module):
    """Position-wise feed-forward network."""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.linear1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.linear2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.linear1(x))
        x = self.dropout(x)
        x = self.linear2(x)
        return x

class TransformerBlock(nn.Module):
    """Single transformer block with attention and feed-forward layers."""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention = MultiHeadAttention(config)
        self.feed_forward = FeedForward(config)
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Self-attention with residual connection
        residual = hidden_states
        hidden_states = self.layer_norm1(hidden_states)
        attention_output = self.attention(hidden_states, attention_mask)
        hidden_states = residual + self.dropout(attention_output)
        
        # Feed-forward with residual connection
        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        feed_forward_output = self.feed_forward(hidden_states)
        hidden_states = residual + self.dropout(feed_forward_output)
        
        return hidden_states

class NeuralLanguageModel(nn.Module):
    """
    OpenAI-like Neural Language Model
    
    A transformer-based autoregressive language model for text generation,
    code completion, and conversational AI.
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # Embedding layers
        self.token_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.num_hidden_layers)
        ])
        
        # Output layer
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Initialize weights
        self.apply(self._init_weights)
        
        logger.info(f"Initialized NeuralLanguageModel with {self.count_parameters():,} parameters")
    
    def _init_weights(self, module):
        """Initialize weights using normal distribution."""
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
    
    def count_parameters(self) -> int:
        """Count total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass through the model."""
        batch_size, seq_length = input_ids.size()
        
        # Create position IDs
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        
        # Embeddings
        token_embeds = self.token_embeddings(input_ids)
        position_embeds = self.position_embeddings(position_ids)
        hidden_states = self.dropout(token_embeds + position_embeds)
        
        # Transform through blocks
        for transformer_block in self.transformer_blocks:
            hidden_states = transformer_block(hidden_states, attention_mask)
        
        # Final layer norm and projection
        hidden_states = self.layer_norm(hidden_states)
        logits = self.lm_head(hidden_states)
        
        return logits
    
    def generate(self, 
                input_ids: torch.Tensor,
                max_length: Optional[int] = None,
                temperature: float = 1.0,
                top_p: float = 0.9,
                top_k: int = 50,
                pad_token_id: int = 0) -> torch.Tensor:
        """
        Generate text using autoregressive sampling.
        
        Args:
            input_ids: Input token IDs [batch_size, seq_length]
            max_length: Maximum generation length
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            pad_token_id: Padding token ID
            
        Returns:
            Generated token sequences
        """
        self.eval()
        max_length = max_length or self.config.max_length
        
        with torch.no_grad():
            batch_size = input_ids.size(0)
            generated = input_ids.clone()
            
            for _ in range(max_length - input_ids.size(1)):
                # Forward pass
                logits = self.forward(generated)
                next_token_logits = logits[:, -1, :] / temperature
                
                # Apply top-k filtering
                if top_k > 0:
                    top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                    next_token_logits[next_token_logits < top_k_logits[:, [-1]]] = float('-inf')
                
                # Apply top-p (nucleus) filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                    sorted_indices_to_remove[:, 0] = 0
                    
                    for i in range(batch_size):
                        indices_to_remove = sorted_indices[i][sorted_indices_to_remove[i]]
                        next_token_logits[i][indices_to_remove] = float('-inf')
                
                # Sample next token
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Append to generated sequence
                generated = torch.cat([generated, next_token], dim=-1)
                
                # Check for early stopping (if all sequences hit pad token)
                if (next_token == pad_token_id).all():
                    break
        
        return generated

class ModelTrainer:
    """Training utilities for the neural language model."""
    
    def __init__(self, model: NeuralLanguageModel, learning_rate: float = 1e-4):
        self.model = model
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100)
        
    def train_step(self, input_ids: torch.Tensor, labels: torch.Tensor) -> float:
        """Single training step."""
        self.model.train()
        self.optimizer.zero_grad()
        
        logits = self.model(input_ids)
        loss = self.criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
        
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def evaluate(self, eval_dataloader) -> float:
        """Evaluate model on validation data."""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in eval_dataloader:
                input_ids, labels = batch
                logits = self.model(input_ids)
                loss = self.criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else 0

def create_model(model_size: str = "small") -> NeuralLanguageModel:
    """
    Create a neural language model with specified size.
    
    Args:
        model_size: Model size ('small', 'medium', 'large')
        
    Returns:
        Initialized neural language model
    """
    if model_size == "small":
        config = ModelConfig.small()
    elif model_size == "medium":
        config = ModelConfig.medium()
    elif model_size == "large":
        config = ModelConfig.large()
    else:
        raise ValueError(f"Unknown model size: {model_size}")
    
    model = NeuralLanguageModel(config)
    logger.info(f"Created {model_size} model with {model.count_parameters():,} parameters")
    
    return model

# Example usage and testing
if __name__ == "__main__":
    # Create a small model for testing
    model = create_model("small")
    
    # Create sample input
    batch_size, seq_length = 2, 10
    input_ids = torch.randint(0, 50257, (batch_size, seq_length))
    
    print(f"Model architecture: {model}")
    print(f"Input shape: {input_ids.shape}")
    
    # Forward pass
    with torch.no_grad():
        logits = model(input_ids)
        print(f"Output logits shape: {logits.shape}")
        
        # Generate text
        generated = model.generate(input_ids[:1], max_length=20, temperature=0.8)
        print(f"Generated sequence shape: {generated.shape}")
    
    print("\n✅ Neural Language Model successfully created and tested!")
    print(f"📊 Model Parameters: {model.count_parameters():,}")
    print(f"🧠 Architecture: {model.config.num_hidden_layers} layers, {model.config.num_attention_heads} heads")
    print(f"📏 Hidden Size: {model.config.hidden_size}")
