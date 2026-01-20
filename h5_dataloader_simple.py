#!/usr/bin/env python3
"""
h5_dataloader_simple.py - Simple H5 dataloader for BraTS data

This is a standalone version that definitely includes create_h5_dataloaders function.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import h5py
import numpy as np
from pathlib import Path
import random
from typing import Tuple


class BraTSH5Dataset(Dataset):
    """Simple H5 Dataset for BraTS data."""
    
    def __init__(self, h5_files, spatial_size=(128, 128, 128), augment=False):
        self.h5_files = sorted(h5_files)
        self.spatial_size = spatial_size
        self.augment = augment
        
    def __len__(self):
        return len(self.h5_files)
    
    def __getitem__(self, idx):
        # Load H5 file
        with h5py.File(self.h5_files[idx], 'r') as f:
            image = f['image'][:].astype(np.float32)  # (4, H, W, D)
            label = f['label'][:].astype(np.float32)   # (H, W, D)
        
        # Convert to torch tensors
        image = torch.from_numpy(image)
        label = torch.from_numpy(label)
        
        # Get current shape
        _, h, w, d = image.shape
        th, tw, td = self.spatial_size
        
        # Crop or pad to target size
        # Random crop for training, center crop for validation
        if h > th:
            if self.augment:
                h_start = np.random.randint(0, h - th)
            else:
                h_start = (h - th) // 2
        else:
            h_start = 0
            th = h
            
        if w > tw:
            if self.augment:
                w_start = np.random.randint(0, w - tw)
            else:
                w_start = (w - tw) // 2
        else:
            w_start = 0
            tw = w
            
        if d > td:
            if self.augment:
                d_start = np.random.randint(0, d - td)
            else:
                d_start = (d - td) // 2
        else:
            d_start = 0
            td = d
        
        # Crop
        image = image[:, h_start:h_start+th, w_start:w_start+tw, d_start:d_start+td]
        label = label[h_start:h_start+th, w_start:w_start+tw, d_start:d_start+td]
        
        # Pad if needed
        if image.shape[1:] != self.spatial_size:
            pad_h = max(0, self.spatial_size[0] - image.shape[1])
            pad_w = max(0, self.spatial_size[1] - image.shape[2])
            pad_d = max(0, self.spatial_size[2] - image.shape[3])
            
            if pad_h > 0 or pad_w > 0 or pad_d > 0:
                # Pad image
                image = torch.nn.functional.pad(
                    image, 
                    (0, pad_d, 0, pad_w, 0, pad_h),
                    mode='constant',
                    value=0
                )
                # Pad label
                label = torch.nn.functional.pad(
                    label,
                    (0, pad_d, 0, pad_w, 0, pad_h),
                    mode='constant',
                    value=0
                )
        
        # Simple augmentations if enabled
        if self.augment and np.random.random() > 0.5:
            # Random flip along one axis
            axis = np.random.randint(1, 4)
            image = torch.flip(image, [axis])
            label = torch.flip(label, [axis-1])
        
        # Add channel dimension to label
        label = label.unsqueeze(0)
        
        return {'image': image, 'label': label}


def create_h5_dataloaders(
    h5_dir: str,
    batch_size: int = 2,
    num_workers: int = 4,
    cache_data: bool = False,  # Not used in this simple version
    spatial_size: Tuple[int, int, int] = (128, 128, 128),
    seed: int = 42,
    enable_augmentation: bool = True,
    task: str = "pre",
    persistent_workers: bool = True,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation dataloaders for H5 BraTS data.
    
    Args:
        h5_dir: Root directory containing H5 data
        batch_size: Batch size for training
        num_workers: Number of data loading workers
        cache_data: Whether to cache data (not implemented in simple version)
        spatial_size: Target spatial size for crops
        seed: Random seed
        enable_augmentation: Enable data augmentation for training
        task: "pre" or "post"
        persistent_workers: Keep workers alive
        pin_memory: Pin memory for GPU
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    
    print("\n" + "="*70)
    print(f"CREATING H5 DATALOADERS - Task: {task.upper()}")
    print("="*70)
    
    # Set random seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Paths
    h5_base = Path(h5_dir)
    train_dir = h5_base / f"{task}_training"
    val_dir = h5_base / f"{task}_validation"
    
    # Check directories exist
    if not train_dir.exists():
        raise ValueError(f"Training directory not found: {train_dir}")
    if not val_dir.exists():
        raise ValueError(f"Validation directory not found: {val_dir}")
    
    # Find all H5 files
    train_files = sorted(list(train_dir.glob("*.h5")))
    val_files = sorted(list(val_dir.glob("*.h5")))
    
    if not train_files:
        raise ValueError(f"No H5 files found in {train_dir}")
    if not val_files:
        raise ValueError(f"No H5 files found in {val_dir}")
    
    print(f"\nFound files:")
    print(f"  Training: {len(train_files)} H5 files")
    print(f"  Validation: {len(val_files)} H5 files")
    
    # Create datasets
    train_dataset = BraTSH5Dataset(
        train_files, 
        spatial_size=spatial_size,
        augment=enable_augmentation
    )
    
    val_dataset = BraTSH5Dataset(
        val_files,
        spatial_size=spatial_size,
        augment=False  # No augmentation for validation
    )
    
    print(f"\nDataset configuration:")
    print(f"  Spatial size: {spatial_size}")
    print(f"  Augmentation: {'Enabled' if enable_augmentation else 'Disabled'}")
    print(f"  Cache data: {cache_data} (not implemented in simple version)")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers if num_workers > 0 else False,
        drop_last=True,  # Drop last incomplete batch
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,  # Batch size 1 for validation
        shuffle=False,
        num_workers=max(0, num_workers // 2),
        pin_memory=pin_memory,
        persistent_workers=persistent_workers if num_workers > 0 else False,
    )
    
    print(f"\nDataLoaders created:")
    print(f"  Train: {len(train_loader)} batches")
    print(f"  Val: {len(val_loader)} batches")
    print(f"  Batch size: {batch_size}")
    print(f"  Workers: {num_workers}")
    print("="*70 + "\n")
    
    return train_loader, val_loader


def test_h5_dataloader():
    """Quick test of the dataloader."""
    print("Testing H5 DataLoader...")
    
    # Test with your H5 directory
    h5_dir = "/scratch/jx2011/BraTS2025-H5"
    
    try:
        train_loader, val_loader = create_h5_dataloaders(
            h5_dir=h5_dir,
            batch_size=2,
            num_workers=0,
            spatial_size=(96, 96, 96),
            task='pre'
        )
        
        # Test loading one batch
        for batch in train_loader:
            image = batch['image']
            label = batch['label']
            print(f"\nBatch loaded successfully!")
            print(f"  Image shape: {image.shape}")
            print(f"  Label shape: {label.shape}")
            print(f"  Image range: [{image.min():.2f}, {image.max():.2f}]")
            print(f"  Unique labels: {torch.unique(label).tolist()}")
            break
            
        print("\nTest passed!")
        return True
        
    except Exception as e:
        print(f"Test failed: {e}")
        return False


if __name__ == "__main__":
    test_h5_dataloader()