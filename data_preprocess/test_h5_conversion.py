#!/usr/bin/env python3
"""
test_h5_conversion_fixed.py - Fixed test script with correct paths for BraTS data
"""

import os
import sys
from pathlib import Path
import numpy as np
import time

# Add parent directory to path to import convert_brats_to_h5
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from convert_brats_to_h5 import process_case, verify_h5_file
import h5py
import nibabel as nib


def test_single_case():
    """Test conversion on a single case."""
    print("\n" + "="*60)
    print("Testing Single Case Conversion")
    print("="*60)
    
    # Paths - FIXED FOR YOUR STRUCTURE
    input_dir = Path("/scratch/jx2011/BraTS2025-GLI-TrainingData/pre_training")
    output_dir = Path("/scratch/jx2011/test_h5_output")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find first available case
    cases = sorted([d for d in input_dir.iterdir() if d.is_dir()])
    
    if not cases: 
        print(" No cases found in input directory!")
        print(f"   Searched in: {input_dir}")
        return False
    
    test_case = cases[0]
    print(f"\nTesting with case: {test_case.name}")
    
    # Time the conversion
    start_time = time.time()
    
    # Process the case
    result = process_case(test_case, output_dir, task='pre', save_stats=True)
    
    elapsed_time = time.time() - start_time
    
    # Print results
    if result['status'] == 'success':
        print(f"\n Conversion successful!")
        print(f"   Time: {elapsed_time:.2f} seconds")
        print(f"   Output: {result['output']}")
        print(f"   Image shape: {result['image_shape']}")
        print(f"   Label shape: {result['label_shape']}")
        print(f"   Unique labels: {result['unique_labels']}")
        
        # Verify the file
        valid, message = verify_h5_file(result['output'])
        if valid:
            print(f"  H5 file is valid")
        else:
            print(f"  H5 file validation failed: {message}")
            return False
        
        # Load and check the data
        with h5py.File(result['output'], 'r') as f:
            image = f['image'][:]
            label = f['label'][:]
            
            # Check normalization
            mask = image.sum(0) > 0
            for i, mod in enumerate(['t1c', 't1n', 't2f', 't2w']):
                values = image[i][mask]
                print(f"\n   {mod} stats:")
                print(f"     Mean: {values.mean():.4f} (should be ~0)")
                print(f"     Std:  {values.std():.4f} (should be ~1)")
                print(f"     Min:  {values.min():.2f}")
                print(f"     Max:  {values.max():.2f}")
        
        # Compare file sizes
        original_size = sum(f.stat().st_size for f in test_case.glob("*.nii.gz"))
        h5_size = Path(result['output']).stat().st_size
        
        print(f"\n   File size comparison:")
        print(f"     Original (NIfTI): {original_size / 1024**2:.1f} MB")
        print(f"     H5 compressed: {h5_size / 1024**2:.1f} MB")
        print(f"     Compression ratio: {original_size / h5_size:.2f}x")
        
        return True
    
    else:
        print(f"\n Conversion failed!")
        print(f"   Error: {result['message']}")
        if 'traceback' in result:
            print(f"\nTraceback:\n{result['traceback']}")
        return False


def test_batch_conversion():
    """Test conversion on multiple cases - FIXED VERSION."""
    print("\n" + "="*60)
    print("Testing Batch Conversion (5 cases)")
    print("="*60)
    
    # FIXED PATHS for your structure
    base_input_dir = "/scratch/jx2011/BraTS2025-GLI-TrainingData"
    source_dir = Path(base_input_dir) / "pre_training"
    
    # Check if source directory exists
    if not source_dir.exists():
        print(f" Source directory not found: {source_dir}")
        print(f"   Available directories in {base_input_dir}:")
        if Path(base_input_dir).exists():
            for item in Path(base_input_dir).iterdir():
                print(f"     - {item.name}")
        return False
    
    # Get first 5 cases
    cases = sorted([d for d in source_dir.iterdir() if d.is_dir()])[:5]
    
    if not cases:
        print(f" No cases found in {source_dir}")
        return False
    
    print(f"\nFound {len(cases)} cases for testing:")
    for case in cases:
        print(f"  - {case.name}")
    
    # Create test output directory
    test_output_dir = Path("/scratch/jx2011/test_h5_batch")
    test_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each case individually (simpler than the full batch conversion)
    print("\nConverting cases...")
    success_count = 0
    
    for case in cases:
        print(f"\nProcessing {case.name}...")
        result = process_case(case, test_output_dir, task='pre', save_stats=True)
        
        if result['status'] == 'success':
            print(f" Success: {case.name}")
            success_count += 1
        else:
            print(f" Failed: {case.name} - {result.get('message', 'Unknown error')}")
    
    print(f"\n{'='*60}")
    print(f"Batch conversion complete: {success_count}/{len(cases)} successful")
    
    # Verify created files
    h5_files = list(test_output_dir.glob("*.h5"))
    print(f"Created {len(h5_files)} H5 files in {test_output_dir}")
    
    return success_count == len(cases)


def test_data_loading():
    """Test loading H5 data for training."""
    print("\n" + "="*60)
    print("Testing H5 Data Loading")
    print("="*60)
    
    # Look for H5 files in both test directories
    h5_dirs = [
        Path("/scratch/jx2011/test_h5_output"),
        Path("/scratch/jx2011/test_h5_batch")
    ]
    
    h5_files = []
    for h5_dir in h5_dirs:
        if h5_dir.exists():
            h5_files.extend(list(h5_dir.glob("*.h5")))
    
    if not h5_files:
        print(" No H5 files found for testing!")
        print("   Searched in:")
        for h5_dir in h5_dirs:
            print(f"     - {h5_dir}")
        return False
    
    print(f"\nFound {len(h5_files)} H5 files")
    
    # Test loading speed
    import torch
    from torch.utils.data import Dataset, DataLoader
    
    class SimpleH5Dataset(Dataset):
        def __init__(self, h5_files):
            self.h5_files = h5_files
        
        def __len__(self):
            return len(self.h5_files)
        
        def __getitem__(self, idx):
            with h5py.File(self.h5_files[idx], 'r') as f:
                image = torch.from_numpy(f['image'][:]).float()
                label = torch.from_numpy(f['label'][:]).long()
            return image, label
    
    dataset = SimpleH5Dataset(h5_files)
    loader = DataLoader(dataset, batch_size=1, num_workers=0)
    
    # Time loading
    start_time = time.time()
    for i, (image, label) in enumerate(loader):
        if i == 0:
            print(f"\n   First batch loaded:")
            print(f"     Image shape: {image.shape}")
            print(f"     Label shape: {label.shape}")
            print(f"     Image dtype: {image.dtype}")
            print(f"     Label dtype: {label.dtype}")
            print(f"     Image range: [{image.min():.2f}, {image.max():.2f}]")
            print(f"     Unique labels: {torch.unique(label).tolist()}")
    
    elapsed = time.time() - start_time
    print(f"\n   Loading time for {len(h5_files)} files: {elapsed:.2f} seconds")
    print(f"   Average per file: {elapsed/len(h5_files):.3f} seconds")
    
    return True


def main():
    """Run all tests."""
    print("\n" + "="*70)
    print("H5 Conversion Test Suite (Fixed)")
    print("="*70)
    print("\nThis will test the H5 conversion process before running")
    print("the full conversion on all data.")
    
    all_passed = True
    
    # Test 1: Single case conversion
    print("\n[Test 1/3] Single Case Conversion")
    if test_single_case():
        print(" Test 1 passed")
    else:
        print(" Test 1 failed")
        all_passed = False
    
    # Test 2: Batch conversion
    print("\n[Test 2/3] Batch Conversion (5 cases)")
    print("Skip this test? (y/n): ", end="")
    response = input().strip().lower()
    
    if response != 'y':
        if test_batch_conversion():
            print(" Test 2 passed")
        else:
            print(" Test 2 failed")
            all_passed = False
    else:
        print("⏭️ Test 2 skipped")
    
    # Test 3: Data loading
    print("\n[Test 3/3] H5 Data Loading")
    if test_data_loading():
        print(" Test 3 passed")
    else:
        print(" Test 3 failed")
        all_passed = False
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    if all_passed:
        print("\n All tests passed! Ready to run full conversion.")
        print("\nTo run full conversion, execute:")
        print("  sbatch submit_h5_conversion.sh")
    else:
        print("\n Some tests failed. Please fix issues before running full conversion.")
        print("\nNote: Test failures might be due to path issues.")
        print("Check that your BraTS data is in:")
        print("  /scratch/jx2011/BraTS2025-GLI-TrainingData/pre_training/")
        print("  /scratch/jx2011/BraTS2025-GLI-TrainingData/pre_validation/")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())