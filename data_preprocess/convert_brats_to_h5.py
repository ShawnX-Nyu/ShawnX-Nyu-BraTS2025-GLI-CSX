#!/usr/bin/env python3
"""
convert_brats_to_h5.py - Convert BraTS NIfTI files to H5 format with z-score normalization

This script converts BraTS 2025 data from NIfTI to H5 format with:
- Z-score normalization per modality (excluding background)
- Gzip compression for efficient storage
- Preservation of directory structure
- Parallel processing support

Usage:
    python convert_brats_to_h5.py --input_dir /path/to/BraTS2025-GLI-TrainingData \
                                  --output_dir /path/to/BraTS2025-H5 \
                                  --task pre \
                                  --num_workers 4
"""

import h5py
import os
import sys
import argparse
import numpy as np
import nibabel as nib
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import traceback
import json
from datetime import datetime


def normalize_modality(data, mask):
    """
    Z-score normalization for a single modality.
    
    Args:
        data: 3D array of image data
        mask: Boolean mask of non-zero voxels
    
    Returns:
        Normalized data
    """
    if mask.sum() == 0:
        return data
    
    # Get non-zero voxels
    values = data[mask]
    
    # Calculate statistics
    mean_val = values.mean()
    std_val = values.std()
    
    # Avoid division by zero
    if std_val > 0:
        data = data.copy()
        data[mask] = (data[mask] - mean_val) / std_val
    
    return data


def process_case(case_path, output_dir, task='pre', save_stats=True):
    """
    Process a single BraTS case.
    
    Args:
        case_path: Path to case directory
        output_dir: Output directory for H5 files
        task: 'pre' or 'post'
        save_stats: Whether to save normalization statistics
    
    Returns:
        Dictionary with processing results
    """
    try:
        case_path = Path(case_path)
        case_name = case_path.name
        
        # Define modality order (matches their preprocessing)
        modalities = ['t1c', 't1n', 't2f', 't2w']
        
        # Check if all required files exist
        required_files = [f"{case_name}-{mod}.nii.gz" for mod in modalities]
        required_files.append(f"{case_name}-seg.nii.gz")
        
        for file in required_files:
            if not (case_path / file).exists():
                return {
                    'status': 'error',
                    'case': case_name,
                    'message': f'Missing file: {file}'
                }
        
        # Load all modalities
        images = []
        stats = {'case': case_name, 'modalities': {}}
        
        for mod in modalities:
            img_path = case_path / f"{case_name}-{mod}.nii.gz"
            img = nib.load(str(img_path))
            img_data = img.get_fdata().astype(np.float32)
            
            # Store original stats
            stats['modalities'][mod] = {
                'original_mean': float(img_data[img_data > 0].mean()) if (img_data > 0).any() else 0,
                'original_std': float(img_data[img_data > 0].std()) if (img_data > 0).any() else 0,
                'shape': img_data.shape
            }
            
            images.append(img_data)
        
        # Stack to create 4D array (C, H, W, D)
        images = np.stack(images, axis=0)
        
        # Load segmentation
        seg_path = case_path / f"{case_name}-seg.nii.gz"
        seg = nib.load(str(seg_path))
        label = seg.get_fdata().astype(np.uint8)
        
        # Verify label values
        unique_labels = np.unique(label)
        expected_labels = [0, 1, 2, 3] if task == 'pre' else [0, 1, 2, 3, 4]
        
        # Create mask for normalization (non-zero across all modalities)
        mask = images.sum(0) > 0
        
        # Z-score normalization per modality
        for k in range(4):
            x = images[k, ...]
            y = x[mask]
            
            if y.size > 0 and y.std() > 0:
                # Store normalization stats
                stats['modalities'][modalities[k]]['norm_mean'] = float(y.mean())
                stats['modalities'][modalities[k]]['norm_std'] = float(y.std())
                
                # Normalize
                x[mask] = (x[mask] - y.mean()) / y.std()
                images[k, ...] = x
            else:
                stats['modalities'][modalities[k]]['norm_mean'] = 0
                stats['modalities'][modalities[k]]['norm_std'] = 1
        
        # Verify normalization
        for k in range(4):
            normalized_values = images[k, mask]
            stats['modalities'][modalities[k]]['post_norm_mean'] = float(normalized_values.mean())
            stats['modalities'][modalities[k]]['post_norm_std'] = float(normalized_values.std())
        
        # Save as H5
        output_path = output_dir / f"{case_name}_norm.h5"
        
        with h5py.File(output_path, 'w') as f:
            # Save data with compression
            f.create_dataset('image', data=images, compression="gzip", compression_opts=4)
            f.create_dataset('label', data=label, compression="gzip", compression_opts=4)
            
            # Save metadata
            f.attrs['case_name'] = case_name
            f.attrs['task'] = task
            f.attrs['created'] = datetime.now().isoformat()
            f.attrs['shape_image'] = images.shape
            f.attrs['shape_label'] = label.shape
            f.attrs['unique_labels'] = unique_labels.tolist()
            
            # Save normalization stats as attributes
            if save_stats:
                for mod in modalities:
                    grp = f.create_group(f'stats_{mod}')
                    for key, value in stats['modalities'][mod].items():
                        if key != 'shape':
                            grp.attrs[key] = value
        
        return {
            'status': 'success',
            'case': case_name,
            'output': str(output_path),
            'image_shape': images.shape,
            'label_shape': label.shape,
            'unique_labels': unique_labels.tolist(),
            'stats': stats
        }
        
    except Exception as e:
        return {
            'status': 'error',
            'case': str(case_path),
            'message': str(e),
            'traceback': traceback.format_exc()
        }


def convert_dataset(input_dir, output_dir, task='pre', split='training', num_workers=4):
    """
    Convert a complete dataset split.
    
    Args:
        input_dir: Root directory of BraTS data
        output_dir: Root directory for H5 output
        task: 'pre' or 'post'
        split: 'training' or 'validation'
        num_workers: Number of parallel workers
    """
    # Setup paths
    input_path = Path(input_dir) / f"{task}_{split}"
    output_path = Path(output_dir) / f"{task}_{split}"
    
    if not input_path.exists():
        print(f"Error: Input directory does not exist: {input_path}")
        return False
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all cases
    cases = sorted([d for d in input_path.iterdir() if d.is_dir()])
    
    if not cases:
        print(f"No cases found in {input_path}")
        return False
    
    print(f"\nProcessing {len(cases)} cases from {task}_{split}")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Workers: {num_workers}")
    
    # Process with progress bar
    results = []
    failed_cases = []
    
    if num_workers > 1:
        # Parallel processing
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(process_case, case, output_path, task): case 
                for case in cases
            }
            
            with tqdm(total=len(cases), desc=f"Converting {task}_{split}") as pbar:
                for future in as_completed(futures):
                    result = future.result()
                    results.append(result)
                    
                    if result['status'] == 'error':
                        failed_cases.append(result)
                        pbar.set_description(f"Error: {result['case']}")
                    
                    pbar.update(1)
    else:
        # Sequential processing
        for case in tqdm(cases, desc=f"Converting {task}_{split}"):
            result = process_case(case, output_path, task)
            results.append(result)
            
            if result['status'] == 'error':
                failed_cases.append(result)
    
    # Save conversion log
    log_file = output_path / f"conversion_log_{split}.json"
    with open(log_file, 'w') as f:
        json.dump({
            'task': task,
            'split': split,
            'total_cases': len(cases),
            'successful': len(results) - len(failed_cases),
            'failed': len(failed_cases),
            'timestamp': datetime.now().isoformat(),
            'results': results
        }, f, indent=2)
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"Conversion Summary for {task}_{split}:")
    print(f"  Total cases: {len(cases)}")
    print(f"  Successful: {len(results) - len(failed_cases)}")
    print(f"  Failed: {len(failed_cases)}")
    print(f"  Log saved to: {log_file}")
    
    if failed_cases:
        print(f"\nFailed cases:")
        for case in failed_cases:
            print(f"  - {case['case']}: {case['message']}")
    
    print(f"{'='*60}\n")
    
    return len(failed_cases) == 0


def verify_h5_file(h5_path):
    """
    Verify an H5 file is valid and contains expected data.
    """
    try:
        with h5py.File(h5_path, 'r') as f:
            # Check datasets exist
            assert 'image' in f, "Missing 'image' dataset"
            assert 'label' in f, "Missing 'label' dataset"
            
            # Check shapes
            image_shape = f['image'].shape
            label_shape = f['label'].shape
            
            assert image_shape[0] == 4, f"Expected 4 channels, got {image_shape[0]}"
            assert image_shape[1:] == label_shape, "Image and label spatial dimensions don't match"
            
            # Check data can be loaded
            image_sample = f['image'][:, :10, :10, :10]
            label_sample = f['label'][:10, :10, :10]
            
            return True, "Valid"
    
    except Exception as e:
        return False, str(e)


def main():
    parser = argparse.ArgumentParser(description='Convert BraTS NIfTI files to H5 format')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Root directory of BraTS data')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for H5 files')
    parser.add_argument('--task', type=str, default='pre', choices=['pre', 'post', 'both'],
                        help='Task to process (pre, post, or both)')
    parser.add_argument('--splits', type=str, nargs='+', 
                        default=['training', 'validation'],
                        help='Splits to process')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of parallel workers')
    parser.add_argument('--verify', action='store_true',
                        help='Verify H5 files after conversion')
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("BraTS to H5 Converter")
    print("="*70)
    print(f"Input: {args.input_dir}")
    print(f"Output: {args.output_dir}")
    print(f"Task: {args.task}")
    print(f"Splits: {args.splits}")
    print(f"Workers: {args.num_workers}")
    print("="*70 + "\n")
    
    # Process tasks
    tasks = ['pre', 'post'] if args.task == 'both' else [args.task]
    
    all_success = True
    for task in tasks:
        for split in args.splits:
            success = convert_dataset(
                args.input_dir,
                args.output_dir,
                task=task,
                split=split,
                num_workers=args.num_workers
            )
            all_success = all_success and success
    
    # Verify if requested
    if args.verify and all_success:
        print("\nVerifying H5 files...")
        output_path = Path(args.output_dir)
        h5_files = list(output_path.rglob("*.h5"))
        
        invalid_files = []
        for h5_file in tqdm(h5_files, desc="Verifying"):
            valid, message = verify_h5_file(h5_file)
            if not valid:
                invalid_files.append((h5_file, message))
        
        if invalid_files:
            print(f"\n{len(invalid_files)} invalid files found:")
            for file, message in invalid_files[:10]:  # Show first 10
                print(f"  - {file}: {message}")
        else:
            print(f"\nAll {len(h5_files)} H5 files are valid!")
    
    if all_success:
        print("\n Conversion completed successfully!")
    else:
        print("\n Some conversions failed. Check logs for details.")
        sys.exit(1)


if __name__ == "__main__":
    main()