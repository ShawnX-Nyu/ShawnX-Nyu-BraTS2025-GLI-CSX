#!/usr/bin/env python3
"""
losses.py - Loss functions including dynamic Dice-CE loss

Based on the successful approach from the other team. k
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.losses import DiceLoss


class DynamicDiceCELoss(nn.Module):
    """
    Dynamic combination of Dice and Cross-Entropy loss.
    The weighting between the two adapts based on their relative magnitudes.
    """
    
    def __init__(self, n_classes=4, include_background=False, smooth=1e-6):
        super().__init__()
        self.n_classes = n_classes
        self.include_background = include_background
        self.smooth = smooth
        
        # Initialize individual losses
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
            target: Ground truth (B, 1, D, H, W) with integer values
        
        Returns:
            total_loss, dice_loss_value, ce_loss_value, alpha
        """
        # Dice loss
        dice_loss = self.dice_loss(input, target)
        
        # Cross-entropy loss
        # Reshape for CE loss: (B, C, D, H, W) -> (B, C, D*H*W)
        input_ce = input.transpose(1, 2).reshape(-1, self.n_classes)
        target_ce = target.squeeze(1).reshape(-1).long()
        ce_loss = F.cross_entropy(input_ce, target_ce)
        
        # Dynamic alpha calculation
        # Alpha determines the weight between CE and Dice
        with torch.no_grad():
            alpha = torch.abs(ce_loss / (dice_loss + ce_loss + self.smooth))
        
        # Combine losses
        total_loss = (1 - alpha) * ce_loss + alpha * dice_loss
        
        return total_loss, dice_loss.item(), ce_loss.item(), alpha.item()


class SimpleDynamicLoss(nn.Module):
    """
    Simpler version with fixed alpha that changes over training.
    """
    
    def __init__(self, n_classes=4, include_background=False, initial_alpha=0.5):
        super().__init__()
        self.n_classes = n_classes
        self.include_background = include_background
        self.alpha = initial_alpha
        
        self.dice_loss = DiceLoss(
            include_background=include_background,
            to_onehot_y=True,
            sigmoid=False,
            softmax=True,
        )
    
    def forward(self, input, target):
        # Dice loss
        dice_loss = self.dice_loss(input, target)
        
        # CE loss
        input_ce = input.transpose(1, 2).reshape(-1, self.n_classes)
        target_ce = target.squeeze(1).reshape(-1).long()
        ce_loss = F.cross_entropy(input_ce, target_ce)
        
        # Combine with current alpha
        total_loss = (1 - self.alpha) * ce_loss + self.alpha * dice_loss
        
        return total_loss, dice_loss.item(), ce_loss.item(), self.alpha
    
    def update_alpha(self, epoch, max_epochs):
        """Update alpha based on training progress."""
        # Start with more CE, gradually shift to Dice
        progress = epoch / max_epochs
        self.alpha = 0.3 + 0.4 * progress  # From 0.3 to 0.7
        return self.alpha


def compare_losses():
    """Compare different loss functions."""
    print("Comparing loss functions...")
    
    # Create dummy data
    batch_size = 2
    n_classes = 4
    spatial_size = (32, 32, 32)
    
    # Random predictions and targets
    pred = torch.randn(batch_size, n_classes, *spatial_size)
    target = torch.randint(0, n_classes, (batch_size, 1, *spatial_size)).float()
    
    # Standard Dice loss
    dice_loss = DiceLoss(
        include_background=False,
        to_onehot_y=True,
        softmax=True,
    )
    dice_val = dice_loss(pred, target)
    print(f"Standard Dice Loss: {dice_val:.4f}")
    
    # Dynamic loss
    dynamic_loss = DynamicDiceCELoss(n_classes=n_classes)
    total, dice, ce, alpha = dynamic_loss(pred, target)
    print(f"Dynamic Loss: {total:.4f} (Dice: {dice:.4f}, CE: {ce:.4f}, Alpha: {alpha:.4f})")
    
    # Simple dynamic loss
    simple_loss = SimpleDynamicLoss(n_classes=n_classes)
    total, dice, ce, alpha = simple_loss(pred, target)
    print(f"Simple Dynamic Loss: {total:.4f} (Dice: {dice:.4f}, CE: {ce:.4f}, Alpha: {alpha:.4f})")


if __name__ == "__main__":
    compare_losses()