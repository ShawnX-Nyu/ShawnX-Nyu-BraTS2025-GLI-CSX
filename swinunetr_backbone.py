# swinunetr_backbone.py - SwinUNETR backbone model definition
"""
SwinUNETR backbone for 3D medical image segmentation with configurable parameters.
Based on MONAI's SwinUNETR architecture with added flexibility for dropout and customization.
"""

import torch
import torch.nn as nn
from monai.networks.nets import SwinUNETR
from typing import Tuple, Optional


class SwinUNETRBackbone(nn.Module):
    """
    SwinUNETR backbone wrapper with customizable dropout and configuration.
    
    Args:
        spatial_size: Input image size (D, H, W)
        in_channels: Number of input channels
        out_channels: Number of output segmentation classes
        feature_size: Feature dimension for Swin Transformer (default: 48)
        dropout_rate: Dropout rate for regularization (default: 0.2)
        use_checkpoint: Use gradient checkpointing to save memory (default: False)
        spatial_dims: Spatial dimensions (default: 3 for 3D)
        depths: Depths of each Swin Transformer stage (default: [2, 2, 2, 2])
        num_heads: Number of attention heads in each stage (default: [3, 6, 12, 24])
        norm_name: Normalization layer type (default: "instance")
        drop_rate: Dropout rate in Swin blocks (default: 0.0)
        attn_drop_rate: Attention dropout rate (default: 0.0)
        dropout_path_rate: Stochastic depth rate (default: 0.0)
    """
    
    def __init__(
        self,
        spatial_size: Tuple[int, int, int] = (128, 128, 128),
        in_channels: int = 4,
        out_channels: int = 4,
        feature_size: int = 48,
        dropout_rate: float = 0.2,
        use_checkpoint: bool = False,
        spatial_dims: int = 3,
        depths: Tuple[int, ...] = (2, 2, 2, 2),
        num_heads: Tuple[int, ...] = (3, 6, 12, 24),
        norm_name: str = "instance",
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        dropout_path_rate: float = 0.0,
    ):
        super().__init__()
        
        self.spatial_size = spatial_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.feature_size = feature_size
        self.dropout_rate = dropout_rate
        
        # Create SwinUNETR model
        self.model = SwinUNETR(
            # img_size=img_size,
            in_channels=in_channels,
            out_channels=out_channels,
            feature_size=feature_size,
            use_checkpoint=use_checkpoint,
            spatial_dims=spatial_dims,
            depths=depths,
            num_heads=num_heads,
            norm_name=norm_name,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            dropout_path_rate=dropout_path_rate,
        )
        
        # Add additional dropout layer before final output if needed
        if dropout_rate > 0:
            self.final_dropout = nn.Dropout3d(p=dropout_rate)
        else:
            self.final_dropout = nn.Identity()
        
        # Store encoder for feature extraction (useful for agent system)
        self.encoder = self.model.swinViT
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through SwinUNETR.
        
        Args:
            x: Input tensor of shape (B, C, D, H, W)
            
        Returns:
            Output segmentation of shape (B, num_classes, D, H, W)
        """
        # Get SwinUNETR output
        out = self.model(x)
        
        # Apply final dropout
        out = self.final_dropout(out)
        
        return out
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        Extract encoder features for agent system or analysis.
        
        Args:
            x: Input tensor of shape (B, C, D, H, W)
            
        Returns:
            Tuple of feature maps from different encoder stages
        """
        return self.model.swinViT(x)
    
    def get_num_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def freeze_encoder(self):
        """Freeze encoder parameters for transfer learning."""
        for param in self.encoder.parameters():
            param.requires_grad = False
    
    def unfreeze_encoder(self):
        """Unfreeze encoder parameters."""
        for param in self.encoder.parameters():
            param.requires_grad = True
    
    def get_config(self) -> dict:
        """Return model configuration."""
        return {
            'spatial_size': self.spatial_size,
            'in_channels': self.in_channels,
            'out_channels': self.out_channels,
            'feature_size': self.feature_size,
            'dropout_rate': self.dropout_rate,
            'num_parameters': self.get_num_parameters(),
        }


def create_swinunetr_backbone(
    spatial_size: Tuple[int, int, int] = (128, 128, 128),
    in_channels: int = 4,
    out_channels: int = 4,
    feature_size: int = 48,
    dropout_rate: float = 0.2,
    use_checkpoint: bool = False,
    **kwargs
) -> SwinUNETRBackbone:
    """
    Factory function to create SwinUNETR backbone.
    
    Args:
        spatial_size: Input spatial dimensions (D, H, W)
        in_channels: Number of input channels
        out_channels: Number of output classes
        feature_size: Feature dimension for Swin Transformer
        dropout_rate: Dropout rate
        use_checkpoint: Use gradient checkpointing
        **kwargs: Additional arguments passed to SwinUNETRBackbone
        
    Returns:
        SwinUNETRBackbone instance
    """
    model = SwinUNETRBackbone(
        spatial_size=spatial_size,
        in_channels=in_channels,
        out_channels=out_channels,
        feature_size=feature_size,
        dropout_rate=dropout_rate,
        use_checkpoint=use_checkpoint,
        **kwargs
    )
    
    print(f"Created SwinUNETR with {model.get_num_parameters():,} parameters")
    print(f"Configuration: {model.get_config()}")
    
    return model


if __name__ == "__main__":
    # Test the model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create model
    model = create_swinunetr_backbone(
        spatial_size=(128, 128, 128),
        in_channels=4,
        out_channels=4,
        feature_size=48,
        dropout_rate=0.2,
    ).to(device)
    
    # Test forward pass
    dummy_input = torch.randn(1, 4, 128, 128, 128).to(device)
    output = model(dummy_input)
    
    print(f"\nInput shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Model successfully created and tested!")
