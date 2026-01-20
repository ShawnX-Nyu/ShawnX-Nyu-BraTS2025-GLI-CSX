#!/usr/bin/env python3
"""
test_h5_integration.py - Test H5 dataloader integration with training pipeline
"""

import torch
import sys
from pathlib import Path
import numpy as np
import time

def test_h5_dataloader():
    """Test H5 dataloader functionality."""
    
    print("="*70)
    print("Testing H5 DataLoader Integration")
    print("="*70)
    
    # Import the H5 dataloader
    from h5_dataloader_simple import create_h5_dataloaders
    
    # Configuration
    h5_dir = "/scratch/jx2011/BraTS2025-H5"
    
    # Check if H5 directory exists
    if not Path(h5_dir).exists():
        print(f"ERROR: H5 directory not found: {h5_dir}")
        return False
    
    print(f"\nH5 data directory: {h5_dir}")
    
    # Create dataloaders
    try:
        train_loader, val_loader = create_h5_dataloaders(
            h5_dir=h5_dir,
            batch_size=2,
            num_workers=2,
            cache_data=False,
            spatial_size=(96, 96, 96),
            seed=42,
            enable_augmentation=True,
            task='pre',
            persistent_workers=False,
        )
        print("SUCCESS: Dataloaders created")
    except Exception as e:
        print(f"ERROR creating dataloaders: {e}")
        return False
    
    # Test loading batches
    print("\n" + "-"*40)
    print("Testing batch loading...")
    print("-"*40)
    
    # Test train loader
    print("\nTrain loader test:")
    start_time = time.time()
    for i, batch in enumerate(train_loader):
        if i >= 3:  # Test first 3 batches
            break
        
        image = batch['image']
        label = batch['label']
        
        print(f"\nBatch {i+1}:")
        print(f"  Image shape: {image.shape}")
        print(f"  Label shape: {label.shape}")
        print(f"  Image dtype: {image.dtype}")
        print(f"  Label dtype: {label.dtype}")
        
        # Check data statistics
        mask = image > -3
        masked_values = image[mask]
        print(f"  Image stats: mean={masked_values.mean():.3f}, std={masked_values.std():.3f}")
        print(f"  Label unique: {torch.unique(label).tolist()}")
    
    train_time = time.time() - start_time
    print(f"\nTrain loader: Loaded 3 batches in {train_time:.2f} seconds")
    
    # Test val loader
    print("\nValidation loader test:")
    start_time = time.time()
    for i, batch in enumerate(val_loader):
        if i >= 2:  # Test first 2 batches
            break
        
        image = batch['image']
        label = batch['label']
        print(f"  Val batch {i+1}: image={image.shape}, label={label.shape}")
    
    val_time = time.time() - start_time
    print(f"Validation loader: Loaded 2 batches in {val_time:.2f} seconds")
    
    return True


def test_model_compatibility():
    """Test if H5 data works with SwinUNETR model."""
    
    print("\n" + "="*70)
    print("Testing Model Compatibility")
    print("="*70)
    
    from h5_dataloader_simple import create_h5_dataloaders
    from swinunetr_backbone import create_swinunetr_backbone
    
    # Create model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")
    
    model = create_swinunetr_backbone(
        spatial_size=(96, 96, 96),
        in_channels=4,
        out_channels=4,
        feature_size=48,
        dropout_rate=0.2,
    ).to(device)
    
    # Create dataloader
    train_loader, _ = create_h5_dataloaders(
        h5_dir="/scratch/jx2011/BraTS2025-H5",
        batch_size=1,
        num_workers=0,
        spatial_size=(96, 96, 96),
        task='pre'
    )
    
    # Test forward pass
    print("\nTesting forward pass...")
    model.eval()
    
    with torch.no_grad():
        for batch in train_loader:
            image = batch['image'].to(device)
            label = batch['label'].to(device)
            
            # Forward pass
            output = model(image)
            
            print(f"  Input shape: {image.shape}")
            print(f"  Output shape: {output.shape}")
            print(f"  Expected shape: {image.shape}")
            
            # Verify output shape matches expectations
            assert output.shape[0] == image.shape[0], "Batch size mismatch"
            assert output.shape[1] == 4, "Output channels should be 4"
            assert output.shape[2:] == image.shape[2:], "Spatial dimensions mismatch"
            
            print("  SUCCESS: Forward pass completed")
            break
    
    return True


def compare_loading_speed():
    """Compare loading speed between NIfTI and H5."""
    
    print("\n" + "="*70)
    print("Comparing Loading Speed: NIfTI vs H5")
    print("="*70)
    
    num_samples = 10
    
    # Test H5 loading
    try:
        from h5_dataloader_simple import create_h5_dataloaders
        
        start_time = time.time()
        h5_loader, _ = create_h5_dataloaders(
            h5_dir="/scratch/jx2011/BraTS2025-H5",
            batch_size=1,
            num_workers=0,
            spatial_size=(96, 96, 96),
            task='pre'
        )
        
        for i, batch in enumerate(h5_loader):
            if i >= num_samples:
                break
        
        h5_time = time.time() - start_time
        print(f"\nH5 format: {num_samples} samples in {h5_time:.2f} seconds")
        print(f"  Average: {h5_time/num_samples:.3f} seconds/sample")
        
    except Exception as e:
        print(f"H5 test failed: {e}")
        h5_time = None
    
    # Test NIfTI loading (if available)
    try:
        from h5_dataloader_simple import create_brats_dataloaders
        
        start_time = time.time()
        nifti_loader, _ = create_brats_dataloaders(
            data_dir="/scratch/jx2011/BraTS2025-GLI-TrainingData",
            batch_size=1,
            num_workers=0,
            spatial_size=(96, 96, 96),
            task='pre'
        )
        
        for i, batch in enumerate(nifti_loader):
            if i >= num_samples:
                break
        
        nifti_time = time.time() - start_time
        print(f"\nNIfTI format: {num_samples} samples in {nifti_time:.2f} seconds")
        print(f"  Average: {nifti_time/num_samples:.3f} seconds/sample")
        
        if h5_time is not None:
            speedup = nifti_time / h5_time
            print(f"\nSpeedup: {speedup:.2f}x faster with H5")
    
    except Exception as e:
        print(f"NIfTI test skipped: {e}")
    
    return True


def main():
    """Run all tests."""
    
    print("\n" + "="*70)
    print("H5 INTEGRATION TEST SUITE")
    print("="*70)
    
    tests = [
        ("H5 DataLoader", test_h5_dataloader),
        ("Model Compatibility", test_model_compatibility),
        ("Loading Speed Comparison", compare_loading_speed),
    ]
    
    results = {}
    for test_name, test_func in tests:
        print(f"\n[Running] {test_name}...")
        try:
            success = test_func()
            results[test_name] = "PASSED" if success else "FAILED"
        except Exception as e:
            print(f"ERROR: {e}")
            results[test_name] = "ERROR"
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    for test_name, result in results.items():
        status = "[OK]" if result == "PASSED" else "[FAIL]"
        print(f"{status} {test_name}: {result}")
    
    all_passed = all(r == "PASSED" for r in results.values())
    
    if all_passed:
        print("\nAll tests passed! Ready to train with H5 data.")
        print("\nTo train with H5 data, use:")
        print("  python train_swinunetr.py --data_format h5 --h5_data_dir /scratch/jx2011/BraTS2025-H5")
    else:
        print("\nSome tests failed. Please check errors above.")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())