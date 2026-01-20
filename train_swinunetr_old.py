# train_swinunetr.py - Main training pipeline for SwinUNETR with agents
"""
Complete training pipeline for SwinUNETR with multi-agent reinforcement learning.
Includes data loading, training loops, validation, and checkpointing.
"""

import sys
import os
import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

from monai.data import Dataset, CacheDataset
from monai.losses import DiceLoss, DiceCELoss
from monai.metrics import DiceMetric
from monai.transforms import Compose
from monai.inferers import sliding_window_inference

# Import our modules
from swinunetr_backbone import create_swinunetr_backbone
from data_transforms import TransformConfig
from agents import (
    create_agent_system,
    TrainingState,
    print_agent_info,
    get_available_modes,
)
from brats2025_metrics import BraTS2025Metrics, convert_model_output_to_labels
from h5_dataloader_simple import create_h5_dataloaders
from schedulers import CosineWarmupScheduler
from losses import DynamicDiceCELoss


class SwinUNETRTrainer:
    """
    Trainer class for SwinUNETR with agent system and BraTS 2025 metrics.
    """
    
    def __init__(
        self,
        config: Dict[str, Any],
        device: str = 'cuda'
    ):
        """
        Initialize trainer.
        
        Args:
            config: Training configuration dictionary
            device: Device to train on
        """
        self.config = config
        self.device = device
        self.task = config.get('task', 'pre')
        
        # Create output directory
        self.output_dir = Path(config['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save configuration
        with open(self.output_dir / 'config.json', 'w') as f:
            json.dump(config, f, indent=2)
        
        # Initialize components
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.loss_function = None
        self.dice_metric = None
        self.agent_manager = None
        self.training_state = None
        
        # Training parameters
        self.max_epochs = config['max_epochs']
        self.validation_interval = config.get('validation_interval', 5)
        self.save_interval = config.get('save_interval', 10)
        
        # Training history
        self.history = {
            'train_losses': [],
            'val_losses': [],
            'val_dice_scores': [],
            'val_brats_metrics': [],
            'best_epoch': 0,
            'best_metric': 0.0,
        }
        
        self.best_metric = 0.0
        self.best_epoch = 0
    
        # BraTS 2025 metrics calculator
        self.brats_metrics = BraTS2025Metrics(
            task=self.task, 
            connectivity=config.get('connectivity', 3)
        )
        self.use_brats_metrics = config.get('use_brats_metrics', True)
        
    def setup_model(self):
        """Setup SwinUNETR model."""
        print("\nSetting up SwinUNETR model...")
        
        self.model = create_swinunetr_backbone(
            spatial_size=tuple(self.config['spatial_size']),
            in_channels=self.config['in_channels'],
            out_channels=self.config['out_channels'],
            feature_size=self.config.get('feature_size', 48),
            dropout_rate=self.config.get('dropout_rate', 0.2),
            use_checkpoint=self.config.get('use_checkpoint', False),
        ).to(self.device)
        
        num_params = self.model.get_num_parameters()
        print(f"Model created with {num_params:,} parameters")
        
        # Print model configuration
        model_config = self.model.get_config()
        print(f"Configuration: {model_config}")
    
    def setup_optimizer(self):
        """Setup optimizer and learning rate scheduler."""
        print("\nSetting up optimizer...")
        
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=self.config.get('weight_decay', 1e-5),
        )
        
        # Cosine annealing scheduler
        self.scheduler = CosineWarmupScheduler(
            self.optimizer,
            base_lr=self.config['learning_rate'],
            final_lr=self.config.get('min_lr', 1e-5),
            epochs=self.config['max_epochs'],
            steps_per_epoch=len(self.train_loader),  # Set after dataloaders created
            warmup_epochs=self.config.get('warmup_epochs', 30)
        )
        
        print(f"Optimizer: AdamW (lr={self.config['learning_rate']})")
        print(f"Scheduler: CosineAnnealingLR")
    
    def setup_loss_and_metrics(self):
        """Setup loss function and metrics."""
        print("\nSetting up loss and metrics...")
        
        # FIXED: Use DiceLoss with to_onehot_y=True to handle class indices
        self.loss_function = DiceLoss(
            include_background=False,  # Skip background class 0
            to_onehot_y=True,          # CRITICAL: Convert [B,1,D,H,W] to [B,C,D,H,W]
            sigmoid=True,
            squared_pred=True,
        )
        
        # Dice metric for validation
        self.dice_metric = DiceMetric(
            include_background=False,
            reduction="mean_batch",
            get_not_nans=False,
        )
        
        print("Loss: DiceLoss (to_onehot_y=True)")
        print("Metric: Dice Score")
    
    def setup_agents(self):
        """Setup agent system."""
        print("\nSetting up agent system...")
        
        self.agent_manager = create_agent_system(
            mode=self.config.get('agent_mode', 'all'),
            num_classes=self.config['out_channels'],
            device=self.device,
            warmup_epochs=self.config.get('agent_warmup_epochs', 200),
            weight_lr=self.config.get('agent_lr', 1e-3),
            small_threshold=self.config.get('small_lesion_threshold', 100),
            boost_factor=self.config.get('small_lesion_boost', 2.0),
        )
        
        self.agent_manager.initialize_all()
        print_agent_info(self.agent_manager)
    
    def setup_training_state(self):
        """Initialize training state."""
        self.training_state = TrainingState(
            epoch=0,
            max_epochs=self.config['max_epochs'],
        )
    
    def train_epoch(self, train_loader: DataLoader, epoch: int) -> float:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
            
        Returns:
            Average training loss
        """
        self.model.train()
        epoch_loss = 0.0
        step = 0
        
        # Update training state
        self.training_state.epoch = epoch
        self.training_state.total_batches = len(train_loader)
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, batch in enumerate(progress_bar):
            step += 1
            self.training_state.batch_idx = batch_idx
            
            # Move data to device
            inputs = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)
            
            # Debug: Print shapes on first batch of first epoch
            if epoch == 1 and batch_idx == 0:
                print(f"\n[DEBUG] Batch shapes:")
                print(f"  Input: {inputs.shape}")
                print(f"  Label: {labels.shape}")
                print(f"  Label unique values: {torch.unique(labels)}")
                print(f"  Label range: [{labels.min():.2f}, {labels.max():.2f}]")
            
            # Process through agent system
            agent_decisions = self.agent_manager.process_batch(
                batch=batch,
                backbone=self.model,
                state=self.training_state,
            )
            
            # Forward pass
            self.optimizer.zero_grad()

            roi_size = tuple(self.config.get('spatial_size', [96, 96, 96]))
            sw_batch_size = self.config.get('sw_batch_size', 4)

            outputs = sliding_window_inference(
                inputs=inputs,
                roi_size=roi_size,
                sw_batch_size=sw_batch_size,
                predictor=self.model,
                overlap=0.5,
                mode='gaussian',
                sigma_scale=0.125,
                padding_mode='constant',
                cval=0.0,
            )
            
            # Debug: Print output shape on first batch
            if epoch == 1 and batch_idx == 0:
                print(f"  Model output: {outputs.shape}")
            
            # Compute loss
            loss_weights = agent_decisions.get('loss_weights')
            
            if loss_weights is not None:
                # Apply class weights
                loss = self.loss_function(outputs, labels)
                # Weight loss by class weights (simplified)
                loss = loss * loss_weights.mean()
            else:
                loss = self.loss_function(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.get('grad_clip', 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['grad_clip']
                )
            
            self.optimizer.step()
            
            # Update metrics
            epoch_loss += loss.item()
            self.training_state.current_loss = loss.item()
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'avg_loss': f"{epoch_loss / step:.4f}",
            })
            
            # Update agents with reward (based on loss improvement)
            if step > 1:
                reward = -(loss.item() - self.training_state.current_loss)
                self.agent_manager.update_all(reward=reward)
            
            # Clear CUDA cache periodically
            if batch_idx % 10 == 0:
                torch.cuda.empty_cache()
        
        return epoch_loss / step
    
    def validate_epoch(
        self, 
        val_loader: DataLoader, 
        epoch: int
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Validate model with both standard and BraTS 2025 metrics.
        
        Args:
            val_loader: Validation data loader
            epoch: Current epoch number
            
        Returns:
            Tuple of (val_loss, metrics_dict)
        """
        self.model.eval()
        val_loss = 0.0
        
        # Reset standard metrics
        self.dice_metric.reset()
        
        # Collect BraTS 2025 metrics
        all_brats_metrics = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(val_loader, desc="Validation")):
                inputs = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)
                
                # Sliding window inference for large volumes
                roi_size = tuple(self.config['spatial_size'])
                sw_batch_size = self.config.get('sw_batch_size', 4)
                
                outputs = sliding_window_inference(
                    inputs,
                    roi_size,
                    sw_batch_size,
                    self.model,
                    overlap=0.5,
                )
                
                # Compute loss
                loss = self.loss_function(outputs, labels)
                val_loss += loss.item()
                
                # Apply activation for metrics
                outputs_activated = torch.softmax(outputs, dim=1)
                outputs_argmax = torch.argmax(outputs_activated, dim=1, keepdim=True)
                
                # One-hot encoding for dice metric
                num_classes = outputs.shape[1]  # Should be 4 for BraTS

                # One-hot encode predictions
                outputs_one_hot = torch.nn.functional.one_hot(
                    outputs_argmax.squeeze(1),
                    num_classes=num_classes
                ).permute(0, 4, 1, 2, 3).float()

                # One-hot encode labels
                labels_one_hot = torch.nn.functional.one_hot(
                    labels.squeeze(1).long(),
                    num_classes=num_classes
                ).permute(0, 4, 1, 2, 3).float()


                # Standard MONAI Dice metric
                self.dice_metric(
                    y_pred=outputs_one_hot[:, 1:],  # Skip channel 0 (background)
                    y=labels_one_hot[:, 1:]
                )
                
                # BraTS 2025 lesion-wise metrics
                if self.use_brats_metrics:
                    # Convert model output to label format
                    pred_labels = outputs_argmax
                    
                    # Compute BraTS metrics for this batch
                    batch_metrics = self.brats_metrics.compute_batch_metrics(
                        pred_labels,
                        labels
                    )
                    all_brats_metrics.append(batch_metrics)
        
        # Aggregate metrics
        val_loss = val_loss / len(val_loader)
        
        # Standard Dice scores
        dice_scores = self.dice_metric.aggregate()

        # Handle different shapes of dice_scores
        if dice_scores.ndim == 0:
            dice_mean = float(dice_scores.item())
            dice_per_class = [dice_mean] * 3  # For 3 tumor classes
        else:
            dice_per_class = dice_scores.cpu().numpy().tolist()
            dice_mean = float(dice_scores.mean().item())
        
        # Build results dictionary
        results = {
            'val_loss': val_loss,
            'dice_mean': dice_mean,
            'dice_scores': dice_scores.cpu().numpy().tolist(),
        }
        
        # Per-class dice scores
        for i, score in enumerate(dice_scores):
            results[f'dice_class_{i}'] = float(score)
            if hasattr(self.training_state, 'class_dice_scores'):
                self.training_state.class_dice_scores[i] = float(score)
        
        # BraTS 2025 aggregated metrics
        if self.use_brats_metrics and all_brats_metrics:
            brats_results = self.brats_metrics.aggregate_metrics(all_brats_metrics)
            results['brats_metrics'] = brats_results
            
            # Use lesion-wise Dice as primary metric
            if 'mean_lesion_dice' in brats_results:
                results['primary_metric'] = brats_results['mean_lesion_dice']
            else:
                results['primary_metric'] = dice_mean
        else:
            results['primary_metric'] = dice_mean
        
        self.dice_metric.reset()
        
        return val_loss, results
    
    def display_validation_results(self, epoch: int, results: Dict[str, Any]):
        """Display validation results in a nice format."""
        print(f"\n{'='*70}")
        print(f"Epoch {epoch} Validation Results")
        print(f"{'='*70}")
        print(f"Val Loss:   {results['val_loss']:.4f}")
        print(f"Dice Mean:  {results['dice_mean']:.4f}")
        
        # Per-class dice
        print("\nPer-class Dice (Standard):")
        for i in range(self.config['out_channels']):
            dice_key = f'dice_class_{i}'
            if dice_key in results:
                print(f"  Class {i+1}: {results[dice_key]:.4f}")
        
        # BraTS 2025 metrics
        if 'brats_metrics' in results:
            print("\n" + self.brats_metrics.format_metrics_table(results['brats_metrics']))
    
    def save_checkpoint(
        self,
        epoch: int,
        metrics: Dict[str, float],
        is_best: bool = False
    ):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'config': self.config,
            'best_metric': self.best_metric,
            'best_epoch': self.best_epoch,
            'history': self.history,
        }
        
        # Save latest checkpoint
        checkpoint_path = self.output_dir / 'checkpoint_latest.pt'
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.output_dir / 'checkpoint_best.pt'
            torch.save(checkpoint, best_path)
            print(f"\n✓ Saved best checkpoint: {metrics.get('primary_metric', 0):.4f}")
        
        # Save agent states
        if self.agent_manager is not None:
            agent_dir = self.output_dir / 'agents'
            agent_dir.mkdir(exist_ok=True)
            self.agent_manager.save_all_states(str(agent_dir))
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader):
        """
        Main training loop with configurable validation frequency.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
        """
        print("\n" + "="*70)
        print("STARTING TRAINING WITH BRATS 2025 METRICS")
        print("="*70)
        print(f"Task: {self.task.upper()}")
        print(f"Max Epochs: {self.max_epochs}")
        print(f"Validation Interval: Every {self.validation_interval} epochs")
        print(f"Regions evaluated: {', '.join(self.brats_metrics.regions)}")
        print("="*70 + "\n")
        
        for epoch in range(1, self.max_epochs + 1):
            print(f"\nEpoch {epoch}/{self.max_epochs}")
            print("-" * 70)
            
            # Training
            train_loss = self.train_epoch(train_loader, epoch)
            self.history['train_losses'].append(train_loss)
            
            # Validation - only every N epochs or at the end
            should_validate = (
                epoch % self.validation_interval == 0 or  # Every N epochs
                epoch == self.max_epochs                  # Always at the end
            )
            
            if should_validate:
                print(f"\n[Validation at epoch {epoch}]")
                val_loss, val_results = self.validate_epoch(val_loader, epoch)
                
                # Store history
                self.history['val_losses'].append(val_loss)
                self.history['val_dice_scores'].append(val_results['dice_mean'])
                if 'brats_metrics' in val_results:
                    self.history['val_brats_metrics'].append(val_results['brats_metrics'])
                
                # Display results
                self.display_validation_results(epoch, val_results)
                
                # Check if best model (use primary metric)
                current_metric = val_results['primary_metric']
                is_best = current_metric > self.best_metric
                
                if is_best:
                    self.best_metric = current_metric
                    self.best_epoch = epoch
                    print(f"\n✓ New best model! Metric: {current_metric:.4f}")
                
                # Save checkpoint
                self.save_checkpoint(epoch, val_results, is_best)
            else:
                # Skip validation
                print(f"\nEpoch {epoch} Results:")
                print(f"  Train Loss: {train_loss:.4f}")
                next_val = epoch + (self.validation_interval - epoch % self.validation_interval)
                print(f"  (Validation skipped - next at epoch {min(next_val, self.max_epochs)})")
            
            # Update learning rate
            self.scheduler.step()
            current_lr = self.scheduler.get_last_lr()[0]
            
            # Print agent statistics periodically
            if epoch % 20 == 0 and self.agent_manager is not None:
                print("\nAgent Statistics:")
                agent_stats = self.agent_manager.get_all_stats()
                for agent_id, stats in agent_stats.items():
                    print(f"  {agent_id}:")
                    for key, value in list(stats.items())[:5]:  # First 5 stats
                        if isinstance(value, (int, float)):
                            print(f"    {key}: {value:.4f}" if isinstance(value, float) else f"    {key}: {value}")
            
            # Periodic checkpoint
            if epoch % self.save_interval == 0 and not should_validate:
                checkpoint_path = self.output_dir / f'checkpoint_epoch_{epoch}.pt'
                checkpoint_metrics = {
                    'primary_metric': self.best_metric,
                    'val_dice': self.best_metric,
                    'train_loss': train_loss,
                    'epoch': epoch
                }
                torch.save({
                    'epoch': epoch,
                    'metrics': checkpoint_metrics,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                }, checkpoint_path)
        
        # Training completed
        print("\n" + "="*70)
        print("TRAINING COMPLETED")
        print("="*70)
        print(f"Best Epoch: {self.best_epoch}")
        print(f"Best Metric: {self.best_metric:.4f}")
        print(f"Results saved to: {self.output_dir}")
        
        # Save final training history
        self.history['best_epoch'] = self.best_epoch
        self.history['best_metric'] = self.best_metric
        
        history_path = self.output_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        print(f"Training history saved to: {history_path}")
        print("="*70 + "\n")


def create_dataloaders(
    data_dir: str,
    batch_size: int = 2,
    num_workers: int = 4,
    cache_rate: float = 0.0,
    spatial_size: Tuple[int, int, int] = (128, 128, 128),
    seed: int = 42,
    enable_augmentation: bool = True,
    task: str = "pre",
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation data loaders for BraTS data.
    
    Args:
        data_dir: Path to BraTS data directory
        batch_size: Batch size
        num_workers: Number of worker processes
        cache_rate: Cache rate for CacheDataset (0.0 = no caching)
        spatial_size: Target spatial size
        seed: Random seed
        enable_augmentation: Enable data augmentation
        task: "pre" or "post" for pre-operative or post-operative data
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Import BraTS dataloader
    from brats_dataloader import create_brats_dataloaders
    
    # Create dataloaders using BraTS-specific implementation
    train_loader, val_loader = create_brats_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        cache_rate=cache_rate,
        spatial_size=spatial_size,
        seed=seed,
        enable_augmentation=enable_augmentation,
        persistent_workers=(num_workers > 0),
        task=task,
    )
    
    return train_loader, val_loader


def main():
    """Main training script."""
    parser = argparse.ArgumentParser(
        description="Train SwinUNETR with multi-agent RL system and BraTS 2025 metrics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to training data')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Path to output directory')
    parser.add_argument('--task', type=str, default='pre', choices=['pre', 'post'],
                        help='Task: pre or post operative')
    
    # Model arguments
    parser.add_argument('--spatial_size', type=int, nargs=3, default=[96, 96, 96],
                        help='Input spatial size (D H W)')
    parser.add_argument('--in_channels', type=int, default=4,
                        help='Number of input channels')
    parser.add_argument('--out_channels', type=int, default=3,
                        help='Number of output channels (excluding background)')
    parser.add_argument('--feature_size', type=int, default=48,
                        help='Feature size for SwinUNETR')
    parser.add_argument('--dropout_rate', type=float, default=0.2,
                        help='Dropout rate')
    parser.add_argument('--use_checkpoint', action='store_true',
                        help='Use gradient checkpointing to save memory')
    
    # Training arguments
    parser.add_argument('--max_epochs', type=int, default=300,
                        help='Maximum number of epochs')
    parser.add_argument('--validation_interval', type=int, default=5,
                        help='Validate every N epochs')
    parser.add_argument('--batch_size', type=int, default=2,
                        help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Gradient clipping value (0 = no clipping)')
    parser.add_argument('--min_lr', type=float, default=1e-6,
                        help='Minimum learning rate for scheduler')
    
    # Agent arguments
    parser.add_argument('--agent_mode', type=str, default='all',
                        choices=get_available_modes(),
                        help='Agent mode: none, weight, lesion, or all')
    parser.add_argument('--agent_warmup_epochs', type=int, default=50,
                        help='Agent warmup epochs')
    parser.add_argument('--agent_lr', type=float, default=1e-3,
                        help='Agent learning rate')
    parser.add_argument('--small_lesion_threshold', type=int, default=100,
                        help='Small lesion threshold in voxels')
    parser.add_argument('--small_lesion_boost', type=float, default=2.0,
                        help='Small lesion boost factor')
    
    # Data arguments
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--cache_rate', type=float, default=0.0,
                        help='Dataset cache rate (0.0 = no caching)')
    parser.add_argument('--sw_batch_size', type=int, default=4,
                        help='Sliding window batch size for inference')
    
    # BraTS 2025 metrics arguments
    parser.add_argument('--use_brats_metrics', action='store_true', default=True,
                        help='Use BraTS 2025 lesion-wise metrics')
    parser.add_argument('--connectivity', type=int, default=3, choices=[1, 2, 3],
                        help='Connectivity for connected components (1=6, 2=18, 3=26)')
    
    # Other arguments
    parser.add_argument('--save_interval', type=int, default=50,
                        help='Checkpoint save interval (epochs)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    # H5 data arguments
    parser.add_argument('--data_format', type=str, default='nifti',
                    choices=['nifti', 'h5'],
                    help='Data format to use (nifti or h5)')
    parser.add_argument('--h5_data_dir', type=str,
                    default='/scratch/jx2011/BraTS2025-H5',
                    help='Path to H5 data directory')

    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Create config dictionary
    config = vars(args)
    
    # Create trainer
    print("\n" + "="*70)
    print("INITIALIZING SWINUNETR TRAINER")
    print("="*70)
    print(f"Output directory: {args.output_dir}")
    print(f"Task: {args.task}")
    print(f"Device: {args.device}")
    print("="*70 + "\n")
    
    trainer = SwinUNETRTrainer(config, device=args.device)
    
    # Setup all components
    trainer.setup_model()
    trainer.setup_optimizer()
    trainer.setup_loss_and_metrics()
    trainer.setup_agents()
    trainer.setup_training_state()
    
    # Create data loaders
    print("\nCreating BraTS data loaders...")
    train_loader, val_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        cache_rate=args.cache_rate,
        spatial_size=tuple(args.spatial_size),
        seed=args.seed,
        enable_augmentation=True,
        task=args.task,
    )
    
    # Start training
    try:
        trainer.train(train_loader, val_loader)
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        print("Saving current state...")
        trainer.save_checkpoint(
            epoch=trainer.training_state.epoch,
            metrics={'interrupted': True},
            is_best=False
        )
        print("State saved. Exiting...")
    except Exception as e:
        print(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()
        print("\nSaving current state before exit...")
        try:
            trainer.save_checkpoint(
                epoch=trainer.training_state.epoch,
                metrics={'error': str(e)},
                is_best=False
            )
        except:
            print("Could not save checkpoint")
        raise


if __name__ == "__main__":
    main()