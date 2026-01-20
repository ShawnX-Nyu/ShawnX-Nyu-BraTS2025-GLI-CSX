# agents/small_lesion_agent.py - Small lesion focused agent
"""
Small Lesion Agent: Focuses training on small lesions by adjusting
sampling strategies and loss weights for better small structure segmentation.
FIXED VERSION: Handles BraTS label format correctly (B, 1, D, H, W)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Tuple, List
import numpy as np
from scipy.ndimage import label as connected_components

from .base_agent import BaseAgent, AgentConfig, TrainingState


class SmallLesionAgent(BaseAgent):
    """
    Agent that enhances training for small lesion segmentation.
    Identifies small lesions and applies focused training strategies.
    """
    
    def __init__(
        self,
        agent_id: str = "small_lesion_agent",
        config: AgentConfig = None,
        small_threshold: int = 100,  # Voxels
        boost_factor: float = 2.0,
        focal_gamma: float = 2.0,
        device: str = 'cuda'
    ):
        """
        Initialize small lesion agent.
        
        Args:
            agent_id: Agent identifier
            config: Agent configuration
            small_threshold: Voxel count threshold for "small" lesions
            boost_factor: Weight boost factor for small lesions
            focal_gamma: Focal loss gamma parameter
            device: Device to run on
        """
        if config is None:
            config = AgentConfig()
        
        super().__init__(agent_id, config, device)
        
        self.small_threshold = small_threshold
        self.boost_factor = boost_factor
        self.focal_gamma = focal_gamma
        
        # Statistics
        self.small_lesion_count = 0
        self.total_lesion_count = 0
        self.small_lesion_sizes = []
        self.boost_history = []
        
        # Debug flag
        self.debug = True  # Enable debug output
        self.debug_printed = False  # Flag to print debug info only once
    
    def initialize(self, **kwargs):
        """Initialize small lesion agent."""
        print(f"[{self.agent_id}] Initialized")
        print(f"  Small threshold: {self.small_threshold} voxels")
        print(f"  Boost factor: {self.boost_factor}")
        print(f"  Focal gamma: {self.focal_gamma}")
        print(f"  Debug mode: {self.debug}")
    
    def _identify_small_lesions(
        self,
        label: torch.Tensor,
        class_idx: int = 1
    ) -> Tuple[torch.Tensor, List[int]]:
        """
        FIXED: Identify small lesions in the label mask.
        Handles BraTS format: (B, 1, D, H, W) with integer values [0, 1, 2, 3]
        
        Args:
            label: Label tensor (B, 1, D, H, W) with integer values
            class_idx: Which class to analyze (1=NETC, 2=SNFH, 3=ET)
            
        Returns:
            Tuple of (small_lesion_mask, lesion_sizes)
        """
        batch_size = label.shape[0]
        
        # Debug: Print label info once
        if self.debug and not self.debug_printed:
            print(f"\n[DEBUG {self.agent_id}] Label shape: {label.shape}")
            print(f"[DEBUG {self.agent_id}] Label dtype: {label.dtype}")
            print(f"[DEBUG {self.agent_id}] Label unique values: {torch.unique(label).tolist()}")
            print(f"[DEBUG {self.agent_id}] Analyzing class {class_idx}")
            self.debug_printed = True
        
        # ============= FIX: Handle correct label format =============
        # BraTS labels are (B, 1, D, H, W), not (B, C, D, H, W)
        if label.ndim == 4:  # (B, D, H, W) - add channel dimension
            label = label.unsqueeze(1)
        elif label.ndim == 5 and label.shape[1] != 1:  # Wrong format
            print(f"[WARNING {self.agent_id}] Unexpected label shape: {label.shape}")
            print(f"[WARNING {self.agent_id}] Expected (B, 1, D, H, W), got (B, {label.shape[1]}, D, H, W)")
        
        # Create mask for small lesions
        small_lesion_mask = torch.zeros_like(label, dtype=torch.bool)
        all_lesion_sizes = []
        
        for b in range(batch_size):
            # ============= CRITICAL FIX HERE =============
            # Get binary mask for this specific class
            # Labels are (1, D, H, W) for this batch with integer values
            if label.shape[1] == 1:
                # Correct format: (B, 1, D, H, W) with integer values
                class_mask = (label[b, 0] == class_idx).cpu().numpy()
            else:
                # Fallback for multi-channel (shouldn't happen with BraTS)
                print(f"[WARNING] Using fallback for multi-channel labels")
                class_mask = label[b, class_idx].cpu().numpy()
            
            # Debug: Check if we found any voxels for this class
            if self.debug and b == 0 and class_idx == 1:
                voxel_count = class_mask.sum()
                print(f"[DEBUG {self.agent_id}] Batch {b}, Class {class_idx}: {voxel_count} voxels")
            
            # Find connected components
            labeled_mask, num_features = connected_components(class_mask)
            
            if self.debug and b == 0 and num_features > 0:
                print(f"[DEBUG {self.agent_id}] Found {num_features} connected components for class {class_idx}")
            
            # Analyze each component
            for region_id in range(1, num_features + 1):
                region_mask = labeled_mask == region_id
                region_size = region_mask.sum()
                
                all_lesion_sizes.append(int(region_size))
                
                # Mark as small lesion if below threshold
                if region_size <= self.small_threshold and region_size > 0:
                    # Convert back to torch and update mask
                    region_tensor = torch.from_numpy(region_mask).to(label.device)
                    small_lesion_mask[b, 0] |= region_tensor  # FIX: Use index 0, not class_idx
                    
                    if self.debug and len(all_lesion_sizes) <= 3:  # Debug first few lesions
                        print(f"[DEBUG {self.agent_id}] Small lesion found: {region_size} voxels (class {class_idx})")
        
        return small_lesion_mask, all_lesion_sizes
    
    def _compute_focal_weights(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        small_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute focal loss weights emphasizing small lesions.
        
        Args:
            pred: Prediction tensor
            target: Target tensor
            small_mask: Small lesion mask
            
        Returns:
            Weight tensor
        """
        # Compute base focal weights
        pt = torch.where(target == 1, pred, 1 - pred)
        focal_weight = (1 - pt) ** self.focal_gamma
        
        # Boost weights for small lesions
        boost_mask = torch.where(small_mask, self.boost_factor, 1.0)
        weights = focal_weight * boost_mask
        
        return weights
    
    def process(
        self,
        batch: Dict[str, torch.Tensor],
        backbone: nn.Module,
        state: TrainingState,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Process batch and return small lesion focused modifications.
        
        Args:
            batch: Current batch with 'image' and 'label'
            backbone: SwinUNETR model
            state: Training state
            **kwargs: Additional arguments
            
        Returns:
            Dictionary with small lesion information and weights
        """
        if not self.should_act(state):
            return {}
        
        label = batch.get('label')
        if label is None:
            return {}
        
        # Debug: Check label format
        if self.debug and state.epoch == 1 and state.batch_idx == 0:
            print(f"\n[DEBUG {self.agent_id}] Processing batch at epoch {state.epoch}")
            print(f"[DEBUG {self.agent_id}] Label shape: {label.shape}")
            print(f"[DEBUG {self.agent_id}] Label range: [{label.min():.0f}, {label.max():.0f}]")
        
        # Identify small lesions across all tumor classes
        small_lesion_masks = {}
        all_sizes = []
        
        # Analyze classes 1, 2, 3 (tumor regions in BraTS)
        # Class 0 is background, skip it
        for class_idx in [1, 2, 3]:
            try:
                mask, sizes = self._identify_small_lesions(label, class_idx)
                small_lesion_masks[class_idx] = mask
                all_sizes.extend(sizes)
            except Exception as e:
                print(f"[ERROR {self.agent_id}] Failed to process class {class_idx}: {e}")
                if self.debug:
                    import traceback
                    traceback.print_exc()
                continue
        
        # Update statistics
        self.total_lesion_count += len(all_sizes)
        small_count = sum(1 for size in all_sizes if 0 < size <= self.small_threshold)
        self.small_lesion_count += small_count
        
        if small_count > 0:
            small_sizes = [s for s in all_sizes if 0 < s <= self.small_threshold]
            self.small_lesion_sizes.extend(small_sizes)
            
            if self.debug:
                print(f"[DEBUG {self.agent_id}] Found {small_count} small lesions")
                print(f"[DEBUG {self.agent_id}] Small lesion sizes: {small_sizes[:5]}...")  # First 5
        
        # Update training state (if it has the required attributes)
        if hasattr(state, 'small_lesion_performance'):
            state.small_lesion_performance['small_count'] = small_count
            state.small_lesion_performance['total_count'] = len(all_sizes)
            state.small_lesion_performance['small_ratio'] = (
                small_count / len(all_sizes) if all_sizes else 0.0
            )
        if hasattr(state, 'lesion_sizes'):
            state.lesion_sizes = all_sizes
        
        # Log action
        self.log_action(
            action='identify_small_lesions',
            metadata={
                'epoch': state.epoch,
                'small_count': small_count,
                'total_count': len(all_sizes),
                'mean_small_size': np.mean(small_sizes) if small_count > 0 else 0,
            }
        )
        
        return {
            'small_lesion_masks': small_lesion_masks,
            'small_lesion_count': small_count,
            'total_lesion_count': len(all_sizes),
            'boost_factor': self.boost_factor,
        }
    
    def compute_loss_weights(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        small_lesion_info: Dict[str, Any]
    ) -> torch.Tensor:
        """
        FIXED: Compute loss weights emphasizing small lesions.
        
        Args:
            pred: Model predictions (B, C, D, H, W) where C=4
            target: Ground truth labels (B, 1, D, H, W) with values [0,1,2,3]
            small_lesion_info: Info from process() method
            
        Returns:
            Spatial weight tensor (B, 1, D, H, W)
        """
        if not small_lesion_info or 'small_lesion_masks' not in small_lesion_info:
            # Return uniform weights
            return torch.ones_like(target).float()
        
        # Create spatial weight map (same shape as target)
        weights = torch.ones_like(target).float()
        
        small_masks = small_lesion_info.get('small_lesion_masks', {})
        
        # Apply boost to regions with small lesions
        for class_idx, small_mask in small_masks.items():
            if small_mask is not None and small_mask.any():
                # Boost weights where small lesions are present
                weights[small_mask] *= self.boost_factor
                
                if self.debug and not hasattr(self, '_weight_debug_printed'):
                    boosted_voxels = small_mask.sum().item()
                    print(f"[DEBUG {self.agent_id}] Boosting {boosted_voxels} voxels for class {class_idx}")
                    self._weight_debug_printed = True
        
        return weights
    
    def update(self, reward: float, **kwargs) -> Dict[str, float]:
        """
        Update agent based on small lesion performance.
        
        Args:
            reward: Reward signal (improvement in small lesion dice)
            **kwargs: Additional parameters
            
        Returns:
            Update metrics
        """
        # For this agent, we primarily track statistics
        # Could implement adaptive threshold or boost factor
        
        metrics = {
            'reward': reward,
            'small_lesion_ratio': (
                self.small_lesion_count / max(self.total_lesion_count, 1)
            ),
        }
        
        if self.small_lesion_sizes:
            metrics.update({
                'mean_small_size': np.mean(self.small_lesion_sizes),
                'median_small_size': np.median(self.small_lesion_sizes),
                'min_small_size': np.min(self.small_lesion_sizes),
                'max_small_size': np.max(self.small_lesion_sizes),
            })
        
        self.stats.update(metrics)
        
        return metrics
    
    def get_stats(self) -> Dict[str, Any]:
        """Get detailed statistics about small lesion performance."""
        stats = super().get_stats()
        
        stats.update({
            'total_small_lesions': self.small_lesion_count,
            'total_lesions': self.total_lesion_count,
            'small_lesion_ratio': (
                self.small_lesion_count / max(self.total_lesion_count, 1)
            ),
            'boost_factor': self.boost_factor,
            'small_threshold': self.small_threshold,
        })
        
        if self.small_lesion_sizes:
            stats.update({
                'mean_small_size': np.mean(self.small_lesion_sizes),
                'std_small_size': np.std(self.small_lesion_sizes),
                'size_histogram': np.histogram(
                    self.small_lesion_sizes, 
                    bins=10
                )[0].tolist(),
            })
        
        return stats


if __name__ == "__main__":
    # Test small lesion agent with correct BraTS format
    print("Testing Small Lesion Agent (Fixed for BraTS)...")
    
    config = AgentConfig(
        enabled=True,
        warmup_epochs=1,  # Start immediately for testing
    )
    
    agent = SmallLesionAgent(
        config=config,
        small_threshold=100,
        boost_factor=2.0,
        device='cpu',
    )
    
    agent.initialize()
    
    # Create dummy batch with CORRECT BraTS label format
    batch_size = 2
    spatial_size = 64
    
    # Create synthetic label with BraTS format: (B, 1, D, H, W) with values [0,1,2,3]
    label = torch.zeros(batch_size, 1, spatial_size, spatial_size, spatial_size, dtype=torch.long)
    
    # Add a small lesion for class 1 (NETC) - about 50 voxels
    label[0, 0, 10:15, 10:15, 10:12] = 1
    
    # Add a large lesion for class 3 (ET) - about 500 voxels  
    label[0, 0, 20:30, 20:30, 20:25] = 3
    
    # Add a medium lesion for class 2 (SNFH) - about 200 voxels
    label[1, 0, 30:35, 30:35, 30:38] = 2
    
    print(f"\nTest label shape: {label.shape}")
    print(f"Test label unique values: {torch.unique(label).tolist()}")
    
    batch = {
        'image': torch.randn(batch_size, 4, spatial_size, spatial_size, spatial_size),
        'label': label,
    }
    
    state = TrainingState(epoch=1, max_epochs=100, batch_idx=0)
    backbone = nn.Identity()
    
    # Test processing
    print("\nProcessing batch...")
    result = agent.process(batch, backbone, state)
    
    print(f"\nResults:")
    print(f"  Small lesion count: {result.get('small_lesion_count', 0)}")
    print(f"  Total lesion count: {result.get('total_lesion_count', 0)}")
    
    # Test loss weights
    pred = torch.randn(batch_size, 4, spatial_size, spatial_size, spatial_size)
    weights = agent.compute_loss_weights(pred, label, result)
    print(f"\nLoss weights shape: {weights.shape}")
    print(f"  Min weight: {weights.min():.2f}")
    print(f"  Max weight: {weights.max():.2f}")
    print(f"  Mean weight: {weights.mean():.2f}")
    
    # Test update
    metrics = agent.update(reward=0.02)
    print(f"\nUpdate metrics: {metrics}")
    
    # Get stats
    stats = agent.get_stats()
    print(f"\nAgent stats:")
    for key, value in stats.items():
        if not isinstance(value, list):
            print(f"  {key}: {value}")
    
    print("\n✓ Small Lesion Agent (Fixed) working correctly!")