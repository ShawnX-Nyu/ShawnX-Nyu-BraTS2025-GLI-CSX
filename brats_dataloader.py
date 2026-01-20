# brats_dataloader.py - BraTS data loader for NYU HPC
"""
BraTS-specific data loader for NYU HPC environment.
Handles BraTS 2025 data structure and creates train/val splits.
"""

import os
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np

from monai.data import Dataset, CacheDataset, DataLoader
from data_transforms import TransformConfig


def find_brats_cases(
    data_root: str,
    mode: str = "train",
    task: str = "pre"
) -> List[Dict[str, str]]:
    """
    Find all BraTS cases in the data directory.
    Handles the pre-separated structure: pre_training, pre_validation, etc.
    
    Args:
        data_root: Root directory containing BraTS data
        mode: "train", "validation", or "test"
        task: "pre" or "post"
        
    Returns:
        List of dictionaries with image and label paths
    """
    data_root = Path(data_root)
    
    # Construct the specific directory based on task and mode
    # e.g., /scratch/jx2011/BraTS2025-GLI-TrainingData/pre_training
    specific_dir = data_root / f"{task}_{mode}"
    
    if not specific_dir.exists():
        # Try alternative naming: pre_train instead of pre_training
        alt_dir = data_root / f"{task}_{mode}ing" if mode == "train" else specific_dir
        if mode == "train" and not alt_dir.exists():
            alt_dir = data_root / f"{task}_training"
        if alt_dir.exists():
            specific_dir = alt_dir
        else:
            print(f"Warning: Directory not found: {specific_dir}")
            print(f"Available directories in {data_root}:")
            for d in data_root.iterdir():
                if d.is_dir():
                    print(f"  - {d.name}")
            return []
    
    data_dicts = []
    
    print(f"Searching for BraTS cases in: {specific_dir}")
    
    # BraTS 2025 structure: BraTS-GLI-XXXXX-XXX format
    case_dirs = sorted([d for d in specific_dir.iterdir() if d.is_dir()])
    
    for case_dir in case_dirs:
        case_name = case_dir.name
        
        # Find image files (4 modalities)
        t1_file = case_dir / f"{case_name}-t1n.nii.gz"
        t1c_file = case_dir / f"{case_name}-t1c.nii.gz"
        t2_file = case_dir / f"{case_name}-t2w.nii.gz"
        flair_file = case_dir / f"{case_name}-t2f.nii.gz"
        
        # Find segmentation
        seg_file = case_dir / f"{case_name}-seg.nii.gz"
        
        # Check if all files exist
        image_files = [t1_file, t1c_file, t2_file, flair_file]
        
        if all(f.exists() for f in image_files):
            data_dict = {
                "image": [str(f) for f in image_files],
                "case_name": case_name,
                "task": task,
                "split": mode,
            }
            
            # Add label if exists (for training/validation)
            if seg_file.exists():
                data_dict["label"] = str(seg_file)
            
            data_dicts.append(data_dict)
    
    print(f"Found {len(data_dicts)} cases in {task}_{mode}")
    
    return data_dicts


def create_brats_dataloaders(
    data_dir: str,
    batch_size: int = 2,
    num_workers: int = 4,
    cache_rate: float = 0.0,
    spatial_size: Tuple[int, int, int] = (128, 128, 128),
    seed: int = 42,
    enable_augmentation: bool = True,
    persistent_workers: bool = True,
    task: str = "pre",  # "pre" or "post"
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders for BraTS data.
    Data is already split into separate directories (pre_training, pre_validation, etc.)
    
    Args:
        data_dir: Root directory containing BraTS data
        batch_size: Batch size for training
        num_workers: Number of data loading workers
        cache_rate: Cache rate for CacheDataset (0.0 = no caching, 1.0 = cache all)
        spatial_size: Target spatial size for crops
        seed: Random seed
        enable_augmentation: Enable data augmentation for training
        persistent_workers: Keep workers alive between epochs
        task: "pre" or "post" for pre-operative or post-operative data
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    print("\n" + "="*70)
    print(f"CREATING BRATS DATALOADERS - Task: {task.upper()}")
    print("="*70)
    
    # Find training and validation cases from separate directories
    train_dicts = find_brats_cases(data_dir, mode="training", task=task)
    val_dicts = find_brats_cases(data_dir, mode="validation", task=task)
    
    if len(train_dicts) == 0:
        raise ValueError(f"No training cases found in {data_dir}/{task}_training")
    
    if len(val_dicts) == 0:
        raise ValueError(f"No validation cases found in {data_dir}/{task}_validation")
    
    print(f"\nData Split (pre-separated):")
    print(f"  Training: {len(train_dicts)} cases")
    print(f"  Validation: {len(val_dicts)} cases")
    
    # Create transform config
    transform_config = TransformConfig(
        spatial_size=spatial_size,
        enable_augmentation=enable_augmentation,
    )
    
    train_transforms = transform_config.get_train_transforms()
    val_transforms = transform_config.get_val_transforms()
    
    print(f"\nTransforms:")
    print(f"  Training: {len(train_transforms.transforms)} steps")
    print(f"  Validation: {len(val_transforms.transforms)} steps")
    print(f"  Augmentation: {'Enabled' if enable_augmentation else 'Disabled'}")
    
    # Create datasets
    if cache_rate > 0:
        print(f"\nUsing CacheDataset (cache_rate={cache_rate})")
        train_ds = CacheDataset(
            data=train_dicts,
            transform=train_transforms,
            cache_rate=cache_rate,
            num_workers=max(1, num_workers // 2),
        )
        val_ds = CacheDataset(
            data=val_dicts,
            transform=val_transforms,
            cache_rate=min(1.0, cache_rate * 2),  # Cache more validation data
            num_workers=max(1, num_workers // 2),
        )
    else:
        print("\nUsing standard Dataset (no caching)")
        train_ds = Dataset(data=train_dicts, transform=train_transforms)
        val_ds = Dataset(data=val_dicts, transform=val_transforms)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers if num_workers > 0 else False,
    )
    
    val_loader = DataLoader(
        val_ds,
        batch_size=1,  # Use batch_size=1 for validation with sliding window
        shuffle=False,
        num_workers=max(1, num_workers // 2),
        pin_memory=True,
        persistent_workers=persistent_workers if num_workers > 0 else False,
    )
    
    print(f"\nDataLoaders created:")
    print(f"  Train: {len(train_loader)} batches ({len(train_ds)} samples)")
    print(f"  Val:   {len(val_loader)} batches ({len(val_ds)} samples)")
    print(f"  Batch size: {batch_size}")
    print(f"  Num workers: {num_workers}")
    print(f"  Persistent workers: {persistent_workers}")
    print("="*70 + "\n")
    
    return train_loader, val_loader


def save_data_split(
    train_dicts: List[Dict],
    val_dicts: List[Dict],
    output_path: str
):
    """
    Save train/val split to JSON file for reproducibility.
    
    Args:
        train_dicts: Training data dictionaries
        val_dicts: Validation data dictionaries
        output_path: Path to save JSON file
    """
    split_info = {
        "train": [d["case_name"] for d in train_dicts],
        "val": [d["case_name"] for d in val_dicts],
        "n_train": len(train_dicts),
        "n_val": len(val_dicts),
    }
    
    with open(output_path, 'w') as f:
        json.dump(split_info, f, indent=2)
    
    print(f"Saved data split to: {output_path}")


def load_data_split(
    data_dir: str,
    split_file: str
) -> Tuple[List[Dict], List[Dict]]:
    """
    Load train/val split from JSON file.
    
    Args:
        data_dir: Root directory containing BraTS data
        split_file: Path to split JSON file
        
    Returns:
        Tuple of (train_dicts, val_dicts)
    """
    with open(split_file, 'r') as f:
        split_info = json.load(f)
    
    # Find all cases
    all_data_dicts = find_brats_cases(data_dir)
    case_dict = {d["case_name"]: d for d in all_data_dicts}
    
    # Reconstruct train/val splits
    train_dicts = [case_dict[name] for name in split_info["train"] if name in case_dict]
    val_dicts = [case_dict[name] for name in split_info["val"] if name in case_dict]
    
    print(f"Loaded split from {split_file}")
    print(f"  Train: {len(train_dicts)} cases")
    print(f"  Val: {len(val_dicts)} cases")
    
    return train_dicts, val_dicts


def verify_brats_data(data_dir: str, task: str = "pre") -> bool:
    """
    Verify BraTS data structure and files.
    
    Args:
        data_dir: Root directory to verify
        task: "pre" or "post"
        
    Returns:
        True if data is valid
    """
    print(f"\nVerifying BraTS data structure for {task.upper()} task...")
    
    data_root = Path(data_dir)
    if not data_root.exists():
        print(f"  ✗ Data directory does not exist: {data_dir}")
        return False
    
    # Check for expected directories
    expected_dirs = [
        f"{task}_training",
        f"{task}_validation",
    ]
    
    found_dirs = []
    for dir_name in expected_dirs:
        dir_path = data_root / dir_name
        if dir_path.exists():
            found_dirs.append(dir_name)
            print(f"  ✓ Found directory: {dir_name}")
        else:
            print(f"  ✗ Missing directory: {dir_name}")
    
    if not found_dirs:
        print(f"  ✗ No valid directories found")
        return False
    
    # Find cases in training directory
    train_dicts = find_brats_cases(data_dir, mode="training", task=task)
    
    if len(train_dicts) == 0:
        print(f"  ✗ No valid BraTS cases found")
        return False
    
    print(f"  ✓ Found {len(train_dicts)} valid training cases")
    
    # Find cases in validation directory
    val_dicts = find_brats_cases(data_dir, mode="validation", task=task)
    print(f"  ✓ Found {len(val_dicts)} valid validation cases")
    
    # Check a sample case
    sample = train_dicts[0]
    print(f"\n  Sample case: {sample['case_name']}")
    print(f"    Task: {sample['task']}")
    print(f"    Split: {sample['split']}")
    print(f"    Images: {len(sample['image'])} modalities")
    
    if 'label' in sample:
        print(f"    Label: Present")
    else:
        print(f"    Label: Missing")
    
    print("\n  ✓ Data structure is valid")
    return True


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python brats_dataloader.py /path/to/data [pre|post]")
        sys.exit(1)
    
    data_dir = sys.argv[1]
    task = sys.argv[2] if len(sys.argv) > 2 else "pre"
    
    if task not in ["pre", "post"]:
        print(f"Error: task must be 'pre' or 'post', got '{task}'")
        sys.exit(1)
    
    # Verify data
    if not verify_brats_data(data_dir, task=task):
        sys.exit(1)
    
    # Test dataloader creation
    print(f"\nTesting dataloader creation for {task.upper()} task...")
    try:
        train_loader, val_loader = create_brats_dataloaders(
            data_dir=data_dir,
            batch_size=2,
            num_workers=4,
            cache_rate=0.0,
            spatial_size=(96, 96, 96),  # Smaller for testing
            enable_augmentation=True,
            task=task,
        )
        
        print("\n✓ Dataloaders created successfully!")
        print("\nTesting batch loading...")
        
        # Test loading a batch
        batch = next(iter(train_loader))
        print(f"  Image shape: {batch['image'].shape}")
        print(f"  Label shape: {batch['label'].shape}")
        print(f"  Task: {batch.get('task', 'N/A')}")
        
        print("\n✓ All tests passed!")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
