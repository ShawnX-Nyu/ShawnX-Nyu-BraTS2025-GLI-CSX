#!/usr/bin/env python3
"""
losses_fixed.py - Fixed Dynamic Dice-CE Loss for 3D medical images
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.losses import DiceLoss


class DynamicDiceCELoss(nn.Module):
    """
    Fixed Dynamic combination of Dice and Cross-Entropy loss for 3D segmentation.
    """
    
    def __init__(self, n_classes=4, include_background=False, smooth=1e-6):
        super().__init__()
        self.n_classes = n_classes
        self.include_background = include_background
        self.smooth = smooth
        
        # Initialize Dice loss
        self.dice_loss = DiceLoss(
            include_background=include_background,
            to_onehot_y=True,
            sigmoid=False,
            softmax=True,
            squared_pred=True,
        )
    
    def forward(self, input, target):
        """
        Args:
            input: Model output (B, C, D, H, W) - 5D tensor
            target: Ground truth (B, 1, D, H, W) with integer values
        
        Returns:
            total_loss, dice_loss_value, ce_loss_value, alpha
        """
        # Dice loss (handles 5D tensors natively)
        dice_loss = self.dice_loss(input, target)
        
        # Cross-entropy loss - need to reshape properly for 3D
        # input shape: (B, C, D, H, W)
        # target shape: (B, 1, D, H, W)
        
        batch_size = input.shape[0]
        n_classes = input.shape[1]
        
        # Method 1: Permute and reshape
        # Move channels to last dimension: (B, D, H, W, C)
        input_permuted = input.permute(0, 2, 3, 4, 1)
        # Flatten spatial dimensions: (B*D*H*W, C)
        input_ce = input_permuted.reshape(-1, n_classes)
        
        # Flatten target: (B*D*H*W)
        target_ce = target.squeeze(1).reshape(-1).long()
        
        # Compute CE loss
        ce_loss = F.cross_entropy(input_ce, target_ce)
        
        # Dynamic alpha calculation
        with torch.no_grad():
            alpha = torch.abs(ce_loss / (dice_loss + ce_loss + self.smooth))
            alpha = torch.clamp(alpha, 0.1, 0.9)  # Prevent extreme values
        
        # Combine losses
        total_loss = (1 - alpha) * ce_loss + alpha * dice_loss
        
        return total_loss, dice_loss.item(), ce_loss.item(), alpha.item()


class SimpleDiceCELoss(nn.Module):
    """
    Simple combination of Dice and CE with fixed weighting.
    Safer alternative to dynamic loss.
    """
    
    def __init__(self, n_classes=4, include_background=False, dice_weight=0.5):
        super().__init__()
        self.n_classes = n_classes
        self.dice_weight = dice_weight
        self.ce_weight = 1 - dice_weight
        
        self.dice_loss = DiceLoss(
            include_background=include_background,
            to_onehot_y=True,
            sigmoid=False,
            softmax=True,
            squared_pred=True,
        )
    
    def forward(self, input, target):
        """
        Args:
            input: Model output (B, C, D, H, W)
            target: Ground truth (B, 1, D, H, W)
        """
        # Dice loss
        dice_loss = self.dice_loss(input, target)
        
        # CE loss with proper reshaping
        batch_size = input.shape[0]
        n_classes = input.shape[1]
        
        # Reshape for CE: (B, C, D*H*W)
        input_ce = input.reshape(batch_size, n_classes, -1)
        # Permute to (B, D*H*W, C)
        input_ce = input_ce.permute(0, 2, 1)
        # Flatten to (B*D*H*W, C)
        input_ce = input_ce.reshape(-1, n_classes)
        
        # Flatten target
        target_ce = target.squeeze(1).reshape(-1).long()
        
        # Compute CE
        ce_loss = F.cross_entropy(input_ce, target_ce)
        
        # Combine with fixed weights
        total_loss = self.dice_weight * dice_loss + self.ce_weight * ce_loss
        
        return total_loss, dice_loss.item(), ce_loss.item(), self.dice_weight


if __name__ == "__main__":
    # Test the fixed losses
    print("Testing fixed dynamic loss...")
    
    # Create dummy 3D data
    batch_size = 2
    n_classes = 4
    spatial_size = (128, 128, 128)
    
    # Random predictions and targets
    pred = torch.randn(batch_size, n_classes, *spatial_size)
    target = torch.randint(0, n_classes, (batch_size, 1, *spatial_size)).float()
    
    # Test dynamic loss
    print("\nTesting DynamicDiceCELoss...")
    dynamic_loss = DynamicDiceCELoss(n_classes=n_classes)
    try:
        total, dice, ce, alpha = dynamic_loss(pred, target)
        print(f"Success! Total: {total:.4f}, Dice: {dice:.4f}, CE: {ce:.4f}, Alpha: {alpha:.4f}")
    except Exception as e:
        print(f"Failed: {e}")
    
    # Test simple loss
    print("\nTesting SimpleDiceCELoss...")
    simple_loss = SimpleDiceCELoss(n_classes=n_classes)
    try:
        total, dice, ce, weight = simple_loss(pred, target)
        print(f"Success! Total: {total:.4f}, Dice: {dice:.4f}, CE: {ce:.4f}, Weight: {weight:.4f}")
    except Exception as e:
        print(f"Failed: {e}")