# brats2025_metrics.py - BraTS 2025 Lesion-wise Evaluation Metrics
"""
BraTS 2025 Lesion-wise Dice Similarity Coefficient (DSC) implementation.

Sub-regions:
- ET: Enhancing Tumor (label 3)
- NETC: Non-Enhancing Tumor Core / Necrosis (label 1)
- SNFH: Surrounding Non-enhancing FLAIR Hyperintensity / Edema (label 2)
- RC: Resection Cavity (label 4, POST-operative only)

Composite regions:
- TC (Tumor Core): ET + NETC
- WT (Whole Tumor): ET + NETC + SNFH

Evaluation: Lesion-wise Dice (ignoring true negatives)
"""

import torch
import numpy as np
from scipy import ndimage
from typing import Dict, List, Tuple, Optional
import warnings


class BraTS2025Metrics:
    """
    BraTS 2025 Lesion-wise Dice metrics.
    
    Computes both voxel-wise and lesion-wise Dice scores for:
    - Individual regions: ET, NETC, SNFH, (RC for POST)
    - Composite regions: TC, WT
    """
    
    def __init__(self, task: str = "pre", connectivity: int = 3):
        """
        Initialize BraTS 2025 metrics.
        
        Args:
            task: "pre" or "post" (affects RC evaluation)
            connectivity: Connectivity for connected components (1, 2, or 3)
        """
        self.task = task.lower()
        self.connectivity = connectivity
        
        # Label mapping
        self.labels = {
            'NETC': 1,  # Non-Enhancing Tumor Core / Necrosis
            'SNFH': 2,  # Surrounding FLAIR Hyperintensity / Edema
            'ET': 3,    # Enhancing Tumor
            'RC': 4,    # Resection Cavity (POST only)
        }
        
        # Regions to evaluate
        if self.task == "pre":
            self.regions = ['ET', 'NETC', 'SNFH', 'TC', 'WT']
        else:  # post
            self.regions = ['ET', 'NETC', 'SNFH', 'RC', 'TC', 'WT']
    
    def get_region_mask(self, seg: np.ndarray, region: str) -> np.ndarray:
        """
        Extract binary mask for a specific region.
        
        Args:
            seg: Segmentation array (D, H, W) with label values
            region: Region name (ET, NETC, SNFH, RC, TC, WT)
            
        Returns:
            Binary mask for the region
        """
        if region == 'ET':
            return (seg == self.labels['ET']).astype(np.uint8)
        elif region == 'NETC':
            return (seg == self.labels['NETC']).astype(np.uint8)
        elif region == 'SNFH':
            return (seg == self.labels['SNFH']).astype(np.uint8)
        elif region == 'RC':
            return (seg == self.labels['RC']).astype(np.uint8)
        elif region == 'TC':  # Tumor Core: ET + NETC
            return ((seg == self.labels['ET']) | 
                    (seg == self.labels['NETC'])).astype(np.uint8)
        elif region == 'WT':  # Whole Tumor: ET + NETC + SNFH
            return ((seg == self.labels['ET']) | 
                    (seg == self.labels['NETC']) | 
                    (seg == self.labels['SNFH'])).astype(np.uint8)
        else:
            raise ValueError(f"Unknown region: {region}")
    
    def voxelwise_dice(self, pred: np.ndarray, target: np.ndarray, 
                       ignore_empty: bool = True) -> float:
        """
        Compute voxel-wise Dice coefficient.
        
        Args:
            pred: Predicted binary mask
            target: Ground truth binary mask
            ignore_empty: If True, return NaN for empty masks
            
        Returns:
            Dice score (0-1) or NaN if both masks are empty
        """
        pred_sum = pred.sum()
        target_sum = target.sum()
        
        if ignore_empty and (pred_sum == 0 and target_sum == 0):
            return np.nan
        
        if pred_sum == 0 and target_sum == 0:
            return 1.0  # Both empty = perfect match
        
        intersection = (pred * target).sum()
        dice = 2.0 * intersection / (pred_sum + target_sum + 1e-8)
        
        return float(dice)
    
    def get_connected_components(self, mask: np.ndarray) -> Tuple[np.ndarray, int]:
        """
        Get connected components from binary mask.
        
        Args:
            mask: Binary mask (D, H, W)
            
        Returns:
            Tuple of (labeled_mask, num_components)
        """
        # Use 3D connectivity
        if self.connectivity == 1:
            structure = ndimage.generate_binary_structure(3, 1)  # 6-connectivity
        elif self.connectivity == 2:
            structure = ndimage.generate_binary_structure(3, 2)  # 18-connectivity
        else:  # 3
            structure = ndimage.generate_binary_structure(3, 3)  # 26-connectivity
        
        labeled, num_features = ndimage.label(mask, structure=structure)
        return labeled, num_features
    
    def lesionwise_dice(self, pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
        """
        Compute lesion-wise Dice coefficient.
        
        For each lesion in target, find best matching lesion in pred.
        Average Dice across all target lesions.
        
        Args:
            pred: Predicted binary mask
            target: Ground truth binary mask
            
        Returns:
            Dictionary with lesion-wise metrics
        """
        # Get connected components
        target_labeled, num_target = self.get_connected_components(target)
        pred_labeled, num_pred = self.get_connected_components(pred)
        
        if num_target == 0 and num_pred == 0:
            # Both empty
            return {
                'lesionwise_dice': np.nan,
                'num_target_lesions': 0,
                'num_pred_lesions': 0,
                'avg_lesion_dice': np.nan,
            }
        
        if num_target == 0:
            # No target lesions, but predictions exist (false positives)
            return {
                'lesionwise_dice': 0.0,
                'num_target_lesions': 0,
                'num_pred_lesions': num_pred,
                'avg_lesion_dice': 0.0,
            }
        
        # For each target lesion, find best matching predicted lesion
        lesion_dices = []
        
        for target_lesion_id in range(1, num_target + 1):
            # Get target lesion mask
            target_lesion_mask = (target_labeled == target_lesion_id)
            
            if num_pred == 0:
                # No predictions for this lesion
                lesion_dices.append(0.0)
                continue
            
            # Find best matching predicted lesion
            best_dice = 0.0
            
            for pred_lesion_id in range(1, num_pred + 1):
                pred_lesion_mask = (pred_labeled == pred_lesion_id)
                
                # Compute Dice for this pair
                dice = self.voxelwise_dice(
                    pred_lesion_mask.astype(np.uint8),
                    target_lesion_mask.astype(np.uint8),
                    ignore_empty=False
                )
                
                if dice > best_dice:
                    best_dice = dice
            
            lesion_dices.append(best_dice)
        
        # Average across all target lesions
        avg_dice = np.mean(lesion_dices) if lesion_dices else 0.0
        
        return {
            'lesionwise_dice': float(avg_dice),
            'num_target_lesions': num_target,
            'num_pred_lesions': num_pred,
            'avg_lesion_dice': float(avg_dice),
            'per_lesion_dices': lesion_dices,
        }
    
    def compute_all_metrics(self, pred_seg: np.ndarray, 
                           target_seg: np.ndarray) -> Dict[str, Dict[str, float]]:
        """
        Compute all BraTS 2025 metrics for a case.
        
        Args:
            pred_seg: Predicted segmentation (D, H, W) with label values
            target_seg: Ground truth segmentation (D, H, W) with label values
            
        Returns:
            Dictionary of metrics for each region
        """
        results = {}
        
        for region in self.regions:
            # Get binary masks for this region
            pred_mask = self.get_region_mask(pred_seg, region)
            target_mask = self.get_region_mask(target_seg, region)
            
            # Compute voxel-wise Dice
            voxel_dice = self.voxelwise_dice(pred_mask, target_mask)
            
            # Compute lesion-wise Dice
            lesion_metrics = self.lesionwise_dice(pred_mask, target_mask)
            
            results[region] = {
                'voxelwise_dice': voxel_dice,
                'lesionwise_dice': lesion_metrics['lesionwise_dice'],
                'num_target_lesions': lesion_metrics['num_target_lesions'],
                'num_pred_lesions': lesion_metrics['num_pred_lesions'],
            }
        
        return results
    
    def compute_batch_metrics(self, pred_batch: torch.Tensor, 
                             target_batch: torch.Tensor) -> Dict[str, List[float]]:
        """
        Compute metrics for a batch of predictions.
        
        Args:
            pred_batch: Predicted segmentations (B, 1, D, H, W) with label values
            target_batch: Ground truth segmentations (B, 1, D, H, W) with label values
            
        Returns:
            Dictionary mapping region names to lists of Dice scores
        """
        batch_size = pred_batch.shape[0]
        
        # Initialize results
        voxel_results = {region: [] for region in self.regions}
        lesion_results = {region: [] for region in self.regions}
        
        # Process each sample in batch
        for i in range(batch_size):
            # Convert to numpy and remove channel dimension
            pred_np = pred_batch[i, 0].cpu().numpy()
            target_np = target_batch[i, 0].cpu().numpy()
            
            # Compute metrics
            metrics = self.compute_all_metrics(pred_np, target_np)
            
            # Store results
            for region in self.regions:
                voxel_results[region].append(metrics[region]['voxelwise_dice'])
                lesion_results[region].append(metrics[region]['lesionwise_dice'])
        
        return {
            'voxelwise': voxel_results,
            'lesionwise': lesion_results,
        }
    
    def aggregate_metrics(self, all_metrics: List[Dict]) -> Dict[str, float]:
        """
        Aggregate metrics across multiple batches/cases.
        
        Args:
            all_metrics: List of metric dictionaries from compute_batch_metrics
            
        Returns:
            Dictionary of mean metrics per region
        """
        # Collect all scores
        voxel_scores = {region: [] for region in self.regions}
        lesion_scores = {region: [] for region in self.regions}
        
        for metrics in all_metrics:
            for region in self.regions:
                voxel_scores[region].extend(metrics['voxelwise'][region])
                lesion_scores[region].extend(metrics['lesionwise'][region])
        
        # Compute means (ignoring NaN values)
        results = {}
        
        for region in self.regions:
            # Voxel-wise mean
            voxel_vals = [v for v in voxel_scores[region] if not np.isnan(v)]
            results[f'{region}_voxel_dice'] = np.mean(voxel_vals) if voxel_vals else 0.0
            
            # Lesion-wise mean
            lesion_vals = [v for v in lesion_scores[region] if not np.isnan(v)]
            results[f'{region}_lesion_dice'] = np.mean(lesion_vals) if lesion_vals else 0.0
        
        # Compute overall means
        all_voxel = [results[f'{r}_voxel_dice'] for r in self.regions]
        all_lesion = [results[f'{r}_lesion_dice'] for r in self.regions]
        
        results['mean_voxel_dice'] = np.mean(all_voxel)
        results['mean_lesion_dice'] = np.mean(all_lesion)
        
        return results
    
    def format_metrics_table(self, metrics: Dict[str, float]) -> str:
        """
        Format metrics as a nice table for display.
        
        Args:
            metrics: Dictionary of metrics from aggregate_metrics
            
        Returns:
            Formatted string table
        """
        lines = []
        lines.append("=" * 70)
        lines.append("BraTS 2025 EVALUATION METRICS")
        lines.append("=" * 70)
        lines.append(f"{'Region':<15} {'Voxel-wise Dice':>20} {'Lesion-wise Dice':>20}")
        lines.append("-" * 70)
        
        for region in self.regions:
            voxel_key = f'{region}_voxel_dice'
            lesion_key = f'{region}_lesion_dice'
            
            voxel_dice = metrics.get(voxel_key, 0.0)
            lesion_dice = metrics.get(lesion_key, 0.0)
            
            lines.append(f"{region:<15} {voxel_dice:>20.4f} {lesion_dice:>20.4f}")
        
        lines.append("-" * 70)
        lines.append(f"{'MEAN':<15} {metrics['mean_voxel_dice']:>20.4f} "
                    f"{metrics['mean_lesion_dice']:>20.4f}")
        lines.append("=" * 70)
        
        return "\n".join(lines)


def convert_model_output_to_labels(output: torch.Tensor, 
                                   num_classes: int = 4,
                                   task: str = "pre") -> torch.Tensor:
    """
    Convert model output (logits/probabilities) to label format.
    
    Args:
        output: Model output (B, C, D, H, W) where C = num_classes - 1 (no background)
        num_classes: Total number of classes including background
        task: "pre" or "post"
        
    Returns:
        Label tensor (B, 1, D, H, W) with values [0, 1, 2, 3] or [0, 1, 2, 3, 4]
    """
    # Apply sigmoid/softmax
    if output.shape[1] == 1:
        # Binary case
        probs = torch.sigmoid(output)
    else:
        # Multi-class: use sigmoid (multi-label) or softmax
        probs = torch.sigmoid(output)  # BraTS uses sigmoid for multi-label
    
    # Threshold
    binary = (probs > 0.5).float()
    
    # Convert to label format
    # Assuming: channel 0 = class 1 (NETC), channel 1 = class 2 (SNFH), channel 2 = class 3 (ET)
    batch_size = output.shape[0]
    spatial_dims = output.shape[2:]
    
    labels = torch.zeros((batch_size, 1, *spatial_dims), 
                        dtype=torch.long, device=output.device)
    
    if task == "pre":
        # 3 output channels: NETC, SNFH, ET
        if output.shape[1] >= 1:
            labels[binary[:, 0:1] == 1] = 1  # NETC
        if output.shape[1] >= 2:
            labels[binary[:, 1:2] == 1] = 2  # SNFH
        if output.shape[1] >= 3:
            labels[binary[:, 2:3] == 1] = 3  # ET
    else:  # post
        # 4 output channels: NETC, SNFH, ET, RC
        if output.shape[1] >= 1:
            labels[binary[:, 0:1] == 1] = 1  # NETC
        if output.shape[1] >= 2:
            labels[binary[:, 1:2] == 1] = 2  # SNFH
        if output.shape[1] >= 3:
            labels[binary[:, 2:3] == 1] = 3  # ET
        if output.shape[1] >= 4:
            labels[binary[:, 3:4] == 1] = 4  # RC
    
    return labels


if __name__ == "__main__":
    # Test the metrics
    print("Testing BraTS 2025 Metrics...")
    
    # Create dummy data
    pred = np.zeros((100, 100, 100), dtype=np.uint8)
    target = np.zeros((100, 100, 100), dtype=np.uint8)
    
    # Add some lesions
    pred[20:40, 20:40, 20:40] = 3  # ET
    pred[50:60, 50:60, 50:60] = 1  # NETC
    
    target[22:38, 22:38, 22:38] = 3  # ET (slightly different)
    target[50:60, 50:60, 50:60] = 1  # NETC (perfect match)
    target[70:80, 70:80, 70:80] = 2  # SNFH (missed)
    
    # Compute metrics
    metrics_calculator = BraTS2025Metrics(task="pre")
    results = metrics_calculator.compute_all_metrics(pred, target)
    
    print("\nResults:")
    for region, metrics in results.items():
        print(f"\n{region}:")
        print(f"  Voxel-wise Dice: {metrics['voxelwise_dice']:.4f}")
        print(f"  Lesion-wise Dice: {metrics['lesionwise_dice']:.4f}")
        print(f"  Target lesions: {metrics['num_target_lesions']}")
        print(f"  Predicted lesions: {metrics['num_pred_lesions']}")
    
    print("\n✓ BraTS 2025 metrics module working!")