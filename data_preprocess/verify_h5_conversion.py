#!/usr/bin/env python3
"""
verify_h5_conversion.py - Verify and compare H5 conversion results

This script:
1. Verifies H5 files are valid
2. Compares with original NIfTI files
3. Checks normalization statistics
4. Generates comparison report

Usage:
    python verify_h5_conversion.py --nifti_dir /path/to/NIfTI \
                                   --h5_dir /path/to/H5 \
                                   --num_samples 5
"""

import h5py
import numpy as np
import nibabel as nib
from pathlib import Path
import argparse
import json
import matplotlib.pyplot as plt
from tqdm import tqdm
import random


def load_nifti_case(case_dir):
    """Load a BraTS case from NIfTI files."""
    case_name = case_dir.name
    modalities = ['t1c', 't1n', 't2f', 't2w']
    
    images = []
    for mod in modalities:
        img_path = case_dir / f"{case_name}-{mod}.nii.gz"
        img = nib.load(str(img_path))
        images.append(img.get_fdata())
    
    seg_path = case_dir / f"{case_name}-seg.nii.gz"
    seg = nib.load(str(seg_path)).get_fdata()
    
    return np.stack(images, axis=0), seg


def load_h5_case(h5_path):
    """Load a case from H5 file."""
    with h5py.File(h5_path, 'r') as f:
        image = f['image'][:]
        label = f['label'][:]
        
        # Load metadata if available
        metadata = {}
        for key in f.attrs.keys():
            metadata[key] = f.attrs[key]
        
        # Load stats if available
        stats = {}
        for key in f.keys():
            if key.startswith('stats_'):
                mod_name = key.replace('stats_', '')
                stats[mod_name] = dict(f[key].attrs)
    
    return image, label, metadata, stats


def compare_normalization(original_images, h5_images, mask=None):
    """Compare normalization between original and H5 data."""
    results = {}
    
    if mask is None:
        mask = original_images.sum(0) > 0
    
    for i, mod in enumerate(['t1c', 't1n', 't2f', 't2w']):
        orig_vals = original_images[i][mask]
        h5_vals = h5_images[i][mask]
        
        results[mod] = {
            'original': {
                'mean': float(orig_vals.mean()),
                'std': float(orig_vals.std()),
                'min': float(orig_vals.min()),
                'max': float(orig_vals.max()),
            },
            'h5_normalized': {
                'mean': float(h5_vals.mean()),
                'std': float(h5_vals.std()),
                'min': float(h5_vals.min()),
                'max': float(h5_vals.max()),
            }
        }
    
    return results


def plot_comparison(original_images, h5_images, label, case_name, output_dir):
    """Create comparison plots."""
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    
    # Get middle slice
    slice_idx = original_images.shape[-1] // 2
    
    modalities = ['T1c', 'T1n', 'T2f', 'T2w']
    
    # Plot original images
    for i, mod in enumerate(modalities):
        axes[0, i].imshow(original_images[i, :, :, slice_idx], cmap='gray')
        axes[0, i].set_title(f'Original {mod}')
        axes[0, i].axis('off')
    
    # Plot normalized images
    for i, mod in enumerate(modalities):
        axes[1, i].imshow(h5_images[i, :, :, slice_idx], cmap='gray')
        axes[1, i].set_title(f'Normalized {mod}')
        axes[1, i].axis('off')
    
    # Plot difference maps
    for i, mod in enumerate(modalities):
        diff = h5_images[i, :, :, slice_idx] - original_images[i, :, :, slice_idx]
        im = axes[2, i].imshow(diff, cmap='RdBu', vmin=-3, vmax=3)
        axes[2, i].set_title(f'Difference {mod}')
        axes[2, i].axis('off')
        plt.colorbar(im, ax=axes[2, i], fraction=0.046)
    
    plt.suptitle(f'Comparison: {case_name}', fontsize=16)
    plt.tight_layout()
    
    output_path = Path(output_dir) / f"comparison_{case_name}.png"
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close()
    
    return str(output_path)


def verify_dataset(nifti_dir, h5_dir, task='pre', split='training', num_samples=5):
    """Verify a dataset split."""
    nifti_path = Path(nifti_dir) / f"{task}_{split}"
    h5_path = Path(h5_dir) / f"{task}_{split}"
    
    print(f"\n{'='*60}")
    print(f"Verifying {task}_{split}")
    print(f"NIfTI: {nifti_path}")
    print(f"H5: {h5_path}")
    print(f"{'='*60}")
    
    # Find all cases
    nifti_cases = sorted([d for d in nifti_path.iterdir() if d.is_dir()])
    h5_files = sorted(list(h5_path.glob("*.h5")))
    
    print(f"\nFound {len(nifti_cases)} NIfTI cases")
    print(f"Found {len(h5_files)} H5 files")
    
    if len(nifti_cases) != len(h5_files):
        print(f" Warning: Case count mismatch!")
    
    # Sample random cases for detailed comparison
    sample_indices = random.sample(range(len(nifti_cases)), 
                                  min(num_samples, len(nifti_cases)))
    
    results = []
    for idx in tqdm(sample_indices, desc="Verifying samples"):
        case_dir = nifti_cases[idx]
        case_name = case_dir.name
        h5_file = h5_path / f"{case_name}_norm.h5"
        
        if not h5_file.exists():
            print(f" Missing H5 file for {case_name}")
            continue
        
        # Load data
        orig_images, orig_seg = load_nifti_case(case_dir)
        h5_images, h5_seg, metadata, stats = load_h5_case(h5_file)
        
        # Basic checks
        assert orig_images.shape == h5_images.shape, f"Image shape mismatch for {case_name}"
        assert orig_seg.shape == h5_seg.shape, f"Label shape mismatch for {case_name}"
        assert np.array_equal(orig_seg, h5_seg), f"Labels don't match for {case_name}"
        
        # Compare normalization
        mask = orig_images.sum(0) > 0
        norm_stats = compare_normalization(orig_images, h5_images, mask)
        
        results.append({
            'case': case_name,
            'shape': orig_images.shape,
            'normalization': norm_stats,
            'metadata': metadata
        })
        
        print(f"\n{case_name}:")
        print(f"   Shape: {orig_images.shape}")
        print(f"   Unique labels: {np.unique(orig_seg).astype(int).tolist()}")
        
        for mod in ['t1c', 't1n', 't2f', 't2w']:
            orig_mean = norm_stats[mod]['original']['mean']
            orig_std = norm_stats[mod]['original']['std']
            h5_mean = norm_stats[mod]['h5_normalized']['mean']
            h5_std = norm_stats[mod]['h5_normalized']['std']
            
            print(f"   {mod}: Original (μ={orig_mean:.2f}, σ={orig_std:.2f}) "
                  f"-> H5 (μ={h5_mean:.3f}, σ={h5_std:.3f})")
    
    return results


def check_file_sizes(nifti_dir, h5_dir, task='pre', split='training'):
    """Compare file sizes between NIfTI and H5."""
    import os
    
    nifti_path = Path(nifti_dir) / f"{task}_{split}"
    h5_path = Path(h5_dir) / f"{task}_{split}"
    
    # Calculate total sizes
    nifti_size = 0
    for case_dir in nifti_path.iterdir():
        if case_dir.is_dir():
            for file in case_dir.glob("*.nii.gz"):
                nifti_size += file.stat().st_size
    
    h5_size = 0
    for h5_file in h5_path.glob("*.h5"):
        h5_size += h5_file.stat().st_size
    
    nifti_size_gb = nifti_size / (1024**3)
    h5_size_gb = h5_size / (1024**3)
    compression_ratio = nifti_size / h5_size if h5_size > 0 else 0
    
    print(f"\n{'='*60}")
    print(f"Storage Comparison for {task}_{split}:")
    print(f"  NIfTI total: {nifti_size_gb:.2f} GB")
    print(f"  H5 total: {h5_size_gb:.2f} GB")
    print(f"  Compression ratio: {compression_ratio:.2f}x")
    print(f"  Space saved: {nifti_size_gb - h5_size_gb:.2f} GB ({(1 - h5_size/nifti_size)*100:.1f}%)")
    print(f"{'='*60}")
    
    return nifti_size_gb, h5_size_gb


def generate_report(results, output_path):
    """Generate a verification report."""
    report = {
        'verification_results': results,
        'summary': {
            'total_verified': len(results),
            'all_shapes_match': all(r.get('shape') for r in results),
            'normalization_correct': all(
                abs(r['normalization'][mod]['h5_normalized']['mean']) < 0.1 and
                abs(r['normalization'][mod]['h5_normalized']['std'] - 1.0) < 0.1
                for r in results
                for mod in ['t1c', 't1n', 't2f', 't2w']
            )
        }
    }
    
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\nReport saved to: {output_path}")
    
    return report


def main():
    parser = argparse.ArgumentParser(description='Verify H5 conversion')
    parser.add_argument('--nifti_dir', type=str, required=True,
                        help='Root directory of original NIfTI data')
    parser.add_argument('--h5_dir', type=str, required=True,
                        help='Root directory of H5 data')
    parser.add_argument('--task', type=str, default='pre',
                        choices=['pre', 'post', 'both'])
    parser.add_argument('--splits', type=str, nargs='+',
                        default=['training', 'validation'])
    parser.add_argument('--num_samples', type=int, default=5,
                        help='Number of samples to verify in detail')
    parser.add_argument('--plot', action='store_true',
                        help='Generate comparison plots')
    parser.add_argument('--output_dir', type=str, default='./verification_output',
                        help='Output directory for reports and plots')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print("H5 Conversion Verification")
    print("="*70)
    
    tasks = ['pre', 'post'] if args.task == 'both' else [args.task]
    
    all_results = {}
    for task in tasks:
        for split in args.splits:
            # Verify dataset
            results = verify_dataset(
                args.nifti_dir,
                args.h5_dir,
                task=task,
                split=split,
                num_samples=args.num_samples
            )
            
            all_results[f"{task}_{split}"] = results
            
            # Check file sizes
            check_file_sizes(
                args.nifti_dir,
                args.h5_dir,
                task=task,
                split=split
            )
            
            # Generate plots if requested
            if args.plot and results:
                plot_dir = output_dir / 'plots' / f"{task}_{split}"
                plot_dir.mkdir(parents=True, exist_ok=True)
                
                print(f"\nGenerating comparison plots...")
                for result in results[:3]:  # Plot first 3 samples
                    case_name = result['case']
                    
                    # Load data for plotting
                    nifti_path = Path(args.nifti_dir) / f"{task}_{split}"
                    h5_path = Path(args.h5_dir) / f"{task}_{split}"
                    
                    case_dir = nifti_path / case_name
                    h5_file = h5_path / f"{case_name}_norm.h5"
                    
                    if case_dir.exists() and h5_file.exists():
                        orig_images, orig_seg = load_nifti_case(case_dir)
                        h5_images, h5_seg, _, _ = load_h5_case(h5_file)
                        
                        plot_path = plot_comparison(
                            orig_images, h5_images, orig_seg,
                            case_name, plot_dir
                        )
                        print(f"  Saved plot: {plot_path}")
    
    # Generate final report
    report_path = output_dir / "verification_report.json"
    report = generate_report(
        [r for results_list in all_results.values() for r in results_list],
        report_path
    )
    
    # Print summary
    print("\n" + "="*70)
    print("VERIFICATION SUMMARY")
    print("="*70)
    print(f"Total cases verified: {report['summary']['total_verified']}")
    print(f"All shapes match: {'true' if report['summary']['all_shapes_match'] else 'error'}")
    print(f"Normalization correct: {'true' if report['summary']['normalization_correct'] else 'error'}")
    print("="*70)
    
    if report['summary']['all_shapes_match'] and report['summary']['normalization_correct']:
        print("\n All verification checks passed!")
    else:
        print("\n Some verification checks failed. Review the report for details.")


if __name__ == "__main__":
    main()