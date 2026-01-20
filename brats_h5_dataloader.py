#!/usr/bin/env python3
"""
brats_h5_dataloader.py - H5-compatible dataloader for BraTS data

This dataloader:
1. Loads pre-normalized H5 files
2. Applies spatial augmentations (but not intensity normalization)
3. Maintains compatibility with your agent system
4. Supports both pre and post tasks
"""

import os
import h5py
import json
import torch
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from torch.utils.data import Dataset, DataLoader
import random

from monai.transforms import (
    Compose,
    RandFlipd,
    RandRotate90d,
    RandAffined,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandAdjustContrastd,
    EnsureTyped,
    RandSpatialCropd,
    SpatialPadd,
    CenterSpatialCropd,
)


class BraTSH5Dataset(Dataset):
    """
    Dataset for loading BraTS H5 files.
    
    Args:
        h5_dir: Directory containing H5 files
        file_list: Optional list of case names to load
        transform: Optional transforms to apply
        cache_data: Whether to cache all data in memory
    """
    
    def __init__(
        self,
        h5_dir: str,
        file_list: Optional[List[str]] = None,
        transform: Optional[object] = None,
        cache_data: bool = False,
        task: str = 'pre'
    ):
        self.h5_dir = Path(h5_dir)
        self.transform = transform
        self.cache_data = cache_data
        self.task = task
        
        # Find all H5 files
        if file_list is not None:
            # Use provided list
            self.h5_files = [self.h5_dir / f"{name}_norm.h5" for name in file_list]
            self.h5_files = [f for f in self.h5_files if f.exists()]
        else:
            # Find all H5 files in directory
            self.h5_files = sorted(list(self.h5_dir.glob("*.h5")))
        
        if not self.h5_files:
            raise ValueError(f"No H5 files found in {h5_dir}")
        
        print(f"Found {len(self.h5_files)} H5 files in {h5_dir}")
        
        # Cache data if requested
        self.cached_data = {}
        if cache_data:
            print("Caching all data in memory...")
            for idx, h5_file in enumerate(self.h5_files):
                self.cached_data[idx] = self._load_h5_file(h5_file)
            print(f"Cached {len(self.cached_data)} cases")
    
    def _load_h5_file(self, h5_path: Path) -> Dict[str, np.ndarray]:
        """Load data from H5 file."""
        with h5py.File(h5_path, 'r') as f:
            data = {
                'image': f['image'][:].astype(np.float32),  # (4, H, W, D)
                'label': f['label'][:].astype(np.float32),  # (H, W, D)
                'case_name': h5_path.stem.replace('_norm', '')
            }
            
            # Add metadata if available
            if 'case_name' in f.attrs:
                data['case_name'] = f.attrs['case_name']
            
        return data
    
    def __len__(self):
        return len(self.h5_files)
    
    def __getitem__(self, idx):
        # Load from cache or file
        if self.cache_data and idx in self.cached_data:
            data = self.cached_data[idx].copy()  # Copy to avoid modifying cache
        else:
            data = self._load_h5_file(self.h5_files[idx])
        
        # Apply transforms if provided
        if self.transform is not None:
            data = self.transform(data)
        
        return data


def get_h5_train_transforms(
    spatial_size: Tuple[int, int, int] = (128, 128, 128),
    enable_augmentation: bool = True,
) -> Compose:
    """
    Get training transforms for H5 data.
    Note: No intensity normalization needed as data is already normalized.
    
    Args:
        spatial_size: Target spatial size (D, H, W)
        enable_augmentation: Whether to enable data augmentation
        
    Returns:
        Composed transforms
    """
    
    transforms = []
    
    # Ensure proper size - pad if needed, then crop
    transforms.append(
        SpatialPadd(keys=["image", "label"], spatial_size=spatial_size, mode='constant')
    )
    
    # Random spatial crop
    transforms.append(
        RandSpatialCropd(
            keys=["image", "label"],
            roi_size=spatial_size,
            random_size=False,
        )
    )
    
    if enable_augmentation:
        # Spatial augmentations
        transforms.extend([
            RandFlipd(keys=["image", "label"], spatial_axis=[0], prob=0.1),
            RandFlipd(keys=["image", "label"], spatial_axis=[1], prob=0.1),
            RandFlipd(keys=["image", "label"], spatial_axis=[2], prob=0.1),
            RandRotate90d(keys=["image", "label"], prob=0.1, max_k=3),
            RandAffined(
                keys=["image", "label"],
                prob=0.2,
                rotate_range=(0.1, 0.1, 0.1),
                scale_range=(0.1, 0.1, 0.1),
                mode=("bilinear", "nearest"),
                padding_mode="border",
            ),
            
            # Mild intensity augmentations (data is already normalized)
            RandGaussianNoised(keys=["image"], prob=0.15, mean=0.0, std=0.01),
            RandGaussianSmoothd(
                keys=["image"],
                sigma_x=(0.5, 1.0),
                sigma_y=(0.5, 1.0),
                sigma_z=(0.5, 1.0),
                prob=0.15,
            ),
        ])
    
    # Ensure correct types
    transforms.append(EnsureTyped(keys=["image", "label"]))
    
    return Compose(transforms)


def get_h5_val_transforms(
    spatial_size: Tuple[int, int, int] = (128, 128, 128),
) -> Compose:
    """
    Get validation transforms for H5 data.
    
    Args:
        spatial_size: Target spatial size (D, H, W)
        
    Returns:
        Composed transforms
    """
    
    transforms = [
        # Center crop for validation
        SpatialPadd(keys=["image", "label"], spatial_size=spatial_size, mode='constant'),
        CenterSpatialCropd(keys=["image", "label"], roi_size=spatial_size),
        EnsureTyped(keys=["image", "label"]),
    ]
    
    return Compose(transforms)


def create_h5_dataloaders(
    h5_dir: str,
    batch_size: int = 2,
    num_workers: int = 4,
    cache_data: bool = False,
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
        cache_data: Whether to cache all data in memory
        spatial_size: Target spatial size for crops
        seed: Random seed
        enable_augmentation: Enable data augmentation for training
        task: "pre" or "post"
        persistent_workers: Keep workers alive between epochs
        pin_memory: Pin memory for GPU transfer
        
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
    
    # Paths for train and validation
    train_dir = Path(h5_dir) / f"{task}_training"
    val_dir = Path(h5_dir) / f"{task}_validation"
    
    # Check directories exist
    if not train_dir.exists():
        raise ValueError(f"Training directory not found: {train_dir}")
    if not val_dir.exists():
        raise ValueError(f"Validation directory not found: {val_dir}")
    
    # Create transforms
    train_transforms = get_h5_train_transforms(
        spatial_size=spatial_size,
        enable_augmentation=enable_augmentation
    )
    
    val_transforms = get_h5_val_transforms(spatial_size=spatial_size)
    
    # Create datasets
    train_dataset = BraTSH5Dataset(
        h5_dir=train_dir,
        transform=train_transforms,
        cache_data=cache_data,
        task=task
    )
    
    val_dataset = BraTSH5Dataset(
        h5_dir=val_dir,
        transform=val_transforms,
        cache_data=cache_data,
        task=task
    )
    
    print(f"\nDatasets created:")
    print(f"  Training: {len(train_dataset)} cases")
    print(f"  Validation: {len(val_dataset)} cases")
    print(f"  Cache data: {cache_data}")
    print(f"  Augmentation: {'Enabled' if enable_augmentation else 'Disabled'}")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers if num_workers > 0 else False,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,  # Use batch_size=1 for validation with sliding window
        shuffle=False,
        num_workers=max(1, num_workers // 2),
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
    """Test function for H5 dataloader."""
    print("Testing H5 DataLoader...")
    
    # Test paths - adjust as needed
    h5_dir = "/scratch/jx2011/BraTS2025-H5"
    
    # Create dataloaders
    train_loader, val_loader = create_h5_dataloaders(
        h5_dir=h5_dir,
        batch_size=2,
        num_workers=0,  # Use 0 for testing
        cache_data=False,
        spatial_size=(96, 96, 96),
        enable_augmentation=True,
        task='pre'
    )
    
    # Test loading a batch
    print("\nLoading first training batch...")
    for batch in train_loader:
        image = batch['image']
        label = batch['label']
        
        print(f"  Image shape: {image.shape}")
        print(f"  Label shape: {label.shape}")
        print(f"  Image range: [{image.min():.2f}, {image.max():.2f}]")
        print(f"  Unique labels: {torch.unique(label).tolist()}")
        
        # Check normalization (should be roughly mean=0, std=1)
        mask = image > -3  # Reasonable threshold for normalized data
        masked_values = image[mask]
        print(f"  Image mean: {masked_values.mean():.3f} (should be ~0)")
        print(f"  Image std: {masked_values.std():.3f} (should be ~1)")
        
        break
    
    print("\nH5 DataLoader test complete!")


if __name__ == "__main__":
    test_h5_dataloader()