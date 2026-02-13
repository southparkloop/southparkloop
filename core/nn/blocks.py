"""
Advanced neural network building blocks for poker agent.

Includes residual blocks, squeeze-and-excitation blocks, ghost batch norm,
and modern activation functions.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """
    Swish-gated Linear Unit activation function.
    
    Implements the SwiGLU activation: SiLU(Wx) * V where
    W and V are learned transformations.
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        """
        Initialize SwiGLU module.
        
        Args:
            in_features: Input feature dimension
            out_features: Output feature dimension
        """
        super().__init__()
        self.linear = nn.Linear(in_features, out_features * 2)
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply SwiGLU activation.
        
        Args:
            x: Input tensor of shape (batch_size, in_features)
            
        Returns:
            Output tensor of shape (batch_size, out_features)
        """
        x = self.linear(x)
        x, gates = x.chunk(2, dim=-1)
        return x * F.silu(gates)


class GhostBatchNorm(nn.Module):
    """
    Ghost Batch Normalization for efficient batch norm with virtual batch splits.
    
    Divides batch into ghost chunks for better generalization and efficiency.
    """

    def __init__(self, num_features: int, num_ghosts: int = 32, eps: float = 1e-5) -> None:
        """
        Initialize Ghost Batch Norm.
        
        Args:
            num_features: Number of features
            num_ghosts: Number of ghost batch splits
            eps: Small value for numerical stability
        """
        super().__init__()
        self.num_features = num_features
        self.num_ghosts = num_ghosts
        self.eps = eps
        
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply ghost batch normalization.
        
        Args:
            x: Input tensor of shape (batch_size, num_features, ...)
            
        Returns:
            Normalized output
        """
        if self.training:
            batch_size = x.size(0)
            ghost_size = max(1, batch_size // self.num_ghosts)
            
            normalized_chunks = []
            for i in range(0, batch_size, ghost_size):
                chunk = x[i:i+ghost_size]
                mean = chunk.mean(dim=0, keepdim=True)
                var = chunk.var(dim=0, unbiased=False, keepdim=True)
                normalized = (chunk - mean) / torch.sqrt(var + self.eps)
                normalized_chunks.append(normalized)
            
            x = torch.cat(normalized_chunks, dim=0)
        else:
            x = (x - self.running_mean) / torch.sqrt(self.running_var + self.eps)

        return x * self.weight + self.bias


class SqueezeExcitationBlock(nn.Module):
    """
    Squeeze-and-Excitation block for channel-wise attention.
    
    Learns to recalibrate channel responses by explicitly modeling
    inter-dependencies between channels.
    """

    def __init__(self, num_channels: int, reduction: int = 16) -> None:
        """
        Initialize SE block.
        
        Args:
            num_channels: Number of input channels
            reduction: Reduction ratio for bottleneck
        """
        super().__init__()
        reduced_channels = max(1, num_channels // reduction)
        
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(num_channels, reduced_channels),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, num_channels),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply squeeze-excitation attention.
        
        Args:
            x: Input tensor of shape (batch_size, num_channels, length)
            
        Returns:
            Channel-recalibrated output
        """
        batch_size, channels, length = x.size()
        
        # Squeeze: global average pooling
        squeeze = self.squeeze(x)  # (batch_size, channels, 1)
        squeeze = squeeze.view(batch_size, channels)
        
        # Excitation: FC layers
        excitation = self.excitation(squeeze)  # (batch_size, channels)
        excitation = excitation.view(batch_size, channels, 1)
        
        # Scale input
        return x * excitation


class ResidualBlock(nn.Module):
    """
    Residual block with batch normalization and modern activations.
    
    Uses skip connections to enable deeper network training and
    improved gradient flow.
    """

    def __init__(self, in_features: int, out_features: int,
                 use_ghost_norm: bool = False,
                 use_se_block: bool = True) -> None:
        """
        Initialize residual block.
        
        Args:
            in_features: Input feature dimension
            out_features: Output feature dimension
            use_ghost_norm: Whether to use ghost batch norm
            use_se_block: Whether to include SE block
        """
        super().__init__()
        
        self.use_projection = in_features != out_features
        
        norm_layer = GhostBatchNorm if use_ghost_norm else nn.BatchNorm1d
        
        self.fc1 = nn.Linear(in_features, out_features)
        self.norm1 = norm_layer(out_features)
        self.activation = nn.SiLU(inplace=True)
        
        self.fc2 = nn.Linear(out_features, out_features)
        self.norm2 = norm_layer(out_features)
        
        if self.use_projection:
            self.projection = nn.Linear(in_features, out_features)
        
        self.se_block = SqueezeExcitationBlock(out_features) if use_se_block else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with skip connection.
        
        Args:
            x: Input tensor of shape (batch_size, in_features)
            
        Returns:
            Output tensor of shape (batch_size, out_features)
        """
        identity = x
        
        out = self.fc1(x)
        out = self.norm1(out)
        out = self.activation(out)
        
        out = self.fc2(out)
        out = self.norm2(out)
        
        if self.se_block is not None:
            out = out.unsqueeze(-1)  # Add dummy dimension
            out = self.se_block(out)
            out = out.squeeze(-1)
        
        if self.use_projection:
            identity = self.projection(x)
        
        out = out + identity
        out = self.activation(out)
        
        return out


class DenseBlock(nn.Module):
    """
    Dense connections block (inspired by DenseNet).
    
    Each layer feeds into all subsequent layers, enabling feature reuse
    and gradient flow.
    """

    def __init__(self, in_features: int, growth_rate: int = 32,
                 num_layers: int = 4) -> None:
        """
        Initialize dense block.
        
        Args:
            in_features: Input feature dimension
            growth_rate: Number of features added per layer
            num_layers: Number of dense layers
        """
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList()
        
        for i in range(num_layers):
            layer_in = in_features + i * growth_rate
            self.layers.append(nn.Sequential(
                nn.Linear(layer_in, growth_rate),
                nn.BatchNorm1d(growth_rate),
                nn.ReLU(inplace=True)
            ))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply dense connections.
        
        Args:
            x: Input tensor
            
        Returns:
            Concatenated output of all layers with input
        """
        features = [x]
        
        for layer in self.layers:
            out = layer(torch.cat(features, dim=-1))
            features.append(out)
        
        return torch.cat(features, dim=-1)
