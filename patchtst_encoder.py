"""
Lightweight PatchTST Encoder for Clinical Vital Signs
Generates fixed-length embeddings from time-series windows.
"""

import torch
import torch.nn as nn
import numpy as np
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for transformer"""
    
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        # x: (batch, seq_len, d_model)
        return x + self.pe[:, :x.size(1), :]


class PatchEmbedding(nn.Module):
    """Convert time series into patches and embed them"""
    
    def __init__(self, n_vars, patch_len, d_model):
        super().__init__()
        self.patch_len = patch_len
        self.n_vars = n_vars
        # Linear projection of patches
        self.proj = nn.Linear(patch_len * n_vars, d_model)
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, x):
        # x: (batch, seq_len, n_vars)
        batch_size, seq_len, n_vars = x.shape
        
        # Calculate number of patches
        n_patches = seq_len // self.patch_len
        
        # Truncate to fit patches evenly
        x = x[:, :n_patches * self.patch_len, :]
        
        # Reshape to patches: (batch, n_patches, patch_len, n_vars)
        x = x.reshape(batch_size, n_patches, self.patch_len, n_vars)
        
        # Flatten each patch: (batch, n_patches, patch_len * n_vars)
        x = x.reshape(batch_size, n_patches, -1)
        
        # Project to d_model: (batch, n_patches, d_model)
        x = self.proj(x)
        x = self.norm(x)
        
        return x


class PatchTSTEncoder(nn.Module):
    """
    Lightweight PatchTST Encoder for vital signs embedding.
    
    Architecture:
    - Patch embedding layer
    - Positional encoding
    - Transformer encoder layers
    - Global average pooling
    - Final projection to embedding
    
    Input: (batch, seq_len, n_vars) - e.g., (32, 6, 6) for 6 hours × 6 vitals
    Output: (batch, embed_dim) - e.g., (32, 32) fixed embedding
    """
    
    def __init__(
        self,
        n_vars=6,           # Number of input variables (vitals)
        seq_len=6,          # Sequence length (hours)
        patch_len=2,        # Patch length (hours per patch)
        d_model=64,         # Internal transformer dimension
        n_heads=4,          # Number of attention heads
        n_layers=2,         # Number of transformer layers
        embed_dim=32,       # Output embedding dimension
        dropout=0.1
    ):
        super().__init__()
        
        self.n_vars = n_vars
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.embed_dim = embed_dim
        
        # Patch embedding
        self.patch_embed = PatchEmbedding(n_vars, patch_len, d_model)
        
        # Number of patches
        self.n_patches = seq_len // patch_len
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len=self.n_patches + 1)
        
        # CLS token for aggregation
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Final projection to embedding
        self.head = nn.Sequential(
            nn.Linear(d_model, embed_dim),
            nn.LayerNorm(embed_dim)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: (batch, seq_len, n_vars) input tensor
            
        Returns:
            (batch, embed_dim) embedding tensor
        """
        batch_size = x.shape[0]
        
        # Patch embedding: (batch, n_patches, d_model)
        x = self.patch_embed(x)
        
        # Add CLS token: (batch, 1 + n_patches, d_model)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Transformer encoding
        x = self.transformer(x)
        
        # Extract CLS token output: (batch, d_model)
        x = x[:, 0, :]
        
        # Project to final embedding: (batch, embed_dim)
        x = self.head(x)
        
        return x
    
    def get_embedding_dim(self):
        """Return the output embedding dimension"""
        return self.embed_dim


def create_encoder(config=None):
    """Create PatchTST encoder with default or custom config"""
    if config is None:
        config = {
            'n_vars': 6,
            'seq_len': 6,
            'patch_len': 2,
            'd_model': 64,
            'n_heads': 4,
            'n_layers': 2,
            'embed_dim': 32,
            'dropout': 0.1
        }
    return PatchTSTEncoder(**config)


def normalize_vitals(vitals_array):
    """
    Normalize vital signs to similar scale.
    
    Args:
        vitals_array: numpy array of shape (seq_len, 6)
                     columns: [HR, SBP, DBP, RR, SpO2, Temp]
    
    Returns:
        Normalized array
    """
    # Normalization factors (mean, std) based on typical ranges
    norm_factors = {
        0: (80, 20),      # HR: centered at 80, std 20
        1: (110, 20),     # SBP: centered at 110, std 20
        2: (70, 15),      # DBP: centered at 70, std 15
        3: (16, 5),       # RR: centered at 16, std 5
        4: (97, 3),       # SpO2: centered at 97, std 3
        5: (37, 0.5)      # Temp: centered at 37, std 0.5
    }
    
    normalized = vitals_array.copy().astype(np.float32)
    for i, (mean, std) in norm_factors.items():
        if i < normalized.shape[1]:
            normalized[:, i] = (normalized[:, i] - mean) / std
    
    return normalized


def prepare_input(vitals_df, device='cpu'):
    """
    Prepare input tensor from DataFrame of vitals.
    
    Args:
        vitals_df: DataFrame with columns [heart_rate, systolic_bp, diastolic_bp, 
                                          respiratory_rate, spo2, temperature]
        device: torch device
    
    Returns:
        torch.Tensor of shape (1, seq_len, 6)
    """
    vital_cols = ['heart_rate', 'systolic_bp', 'diastolic_bp', 
                  'respiratory_rate', 'spo2', 'temperature']
    
    vitals_array = vitals_df[vital_cols].values
    normalized = normalize_vitals(vitals_array)
    
    tensor = torch.tensor(normalized, dtype=torch.float32)
    tensor = tensor.unsqueeze(0)  # Add batch dimension
    
    return tensor.to(device)


if __name__ == "__main__":
    print("🧠 PatchTST Encoder Test")
    print("=" * 50)
    
    # Create encoder
    encoder = create_encoder()
    print(f"\n✅ Encoder created:")
    print(f"   Input: (batch, 6 hours, 6 vitals)")
    print(f"   Output: (batch, 32 embedding)")
    
    # Count parameters
    n_params = sum(p.numel() for p in encoder.parameters())
    print(f"   Parameters: {n_params:,}")
    
    # Test forward pass
    batch_size = 4
    test_input = torch.randn(batch_size, 6, 6)
    
    encoder.eval()
    with torch.no_grad():
        output = encoder(test_input)
    
    print(f"\n📊 Test forward pass:")
    print(f"   Input shape: {test_input.shape}")
    print(f"   Output shape: {output.shape}")
    print(f"   Output sample: {output[0, :5].numpy()}")
    
    # Test with simulated vitals
    print("\n🩺 Test with simulated vitals:")
    import pandas as pd
    
    sample_vitals = pd.DataFrame({
        'heart_rate': [75, 78, 82, 88, 95, 102],
        'systolic_bp': [118, 115, 110, 105, 98, 92],
        'diastolic_bp': [75, 73, 70, 68, 62, 58],
        'respiratory_rate': [14, 15, 17, 19, 22, 24],
        'spo2': [98, 97, 96, 95, 93, 91],
        'temperature': [36.8, 37.0, 37.3, 37.8, 38.2, 38.6]
    })
    
    input_tensor = prepare_input(sample_vitals)
    with torch.no_grad():
        embedding = encoder(input_tensor)
    
    print(f"   Input vitals: 6 hours of data")
    print(f"   Embedding shape: {embedding.shape}")
    print(f"   Embedding norm: {torch.norm(embedding).item():.3f}")
