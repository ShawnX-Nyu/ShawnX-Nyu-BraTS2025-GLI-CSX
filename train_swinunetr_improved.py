# train_swinunetr.py - Main training pipeline for SwinUNETR with agents
"""
Complete training pipeline for SwinUNETR with multi-agent reinforcement learning.
Includes H5 data loading, improved schedulers, dynamic loss, and image-wise metrics.

IMPROVEMENTS INTEGRATED:
1. H5 data format support for faster loading
2. Cosine warmup scheduler for better convergence
3. Dynamic loss option for balanced training
4. Removed lesion-wise metrics (using only image-wise Dice)
5. Per-iteration learning rate updates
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

# Import improvements
from h5_dataloader_simple import create_h5_dataloaders
from schedulers import CosineWarmupScheduler
from losses import DynamicDiceCELoss


class SwinUNETRTrainer:
    """
    Trainer class for SwinUNETR with agent system and improved training dynamics.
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
        self.train_loader = None  # Store for scheduler setup
        self.val_loader = None
        
        # Training parameters
        self.max_epochs = config['max_epochs']
        self.validation_interval = config.get('validation_interval', 5)
        self.save_interval = config.get('save_interval', 10)
        
        # Training history
        self.history = {
            'train_losses': [],
            'val_losses': [],
            'val_dice_scores': [],
            'learning_rates': [],  # Track LR changes
            'best_epoch': 0,
            'best_metric': 0.0,
        }
        
        self.best_metric = 0.0
        self.best_epoch = 0
        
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
        """Setup optimizer and learning rate scheduler with improvements."""
        print("\nSetting up optimizer with improved scheduler...")
        
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=self.config.get('weight_decay', 1e-5),
        )
        
        # For warmup scheduler, we need to know steps_per_epoch
        if self.config.get('use_warmup_scheduler', True):
            # Calculate steps per epoch
            if hasattr(self, 'train_loader') and self.train_loader is not None:
                steps_per_epoch = len(self.train_loader)
            else:
                # Estimate based on known dataset sizes
                if self.task == 'pre':
                    estimated_samples = 735  # Pre-task training samples
                else:
                    estimated_samples = 500  # Post-task estimate
                steps_per_epoch = estimated_samples // self.config.get('batch_size', 2)
                print(f"Warning: Estimating {steps_per_epoch} steps per epoch")
            
            print(f"Using Cosine Warmup Scheduler")
            print(f"  Steps per epoch: {steps_per_epoch}")
            print(f"  Total epochs: {self.config['max_epochs']}")
            print(f"  Warmup epochs: {self.config.get('warmup_epochs', 30)}")
            
            try:
                self.scheduler = CosineWarmupScheduler(
                    self.optimizer,
                    base_lr=self.config['learning_rate'],
                    final_lr=self.config.get('min_lr', 1e-5),
                    epochs=self.config['max_epochs'],
                    steps_per_epoch=steps_per_epoch,
                    warmup_epochs=self.config.get('warmup_epochs', 30),
                    start_warmup_lr=self.config.get('start_warmup_lr', 0)
                )
                print("  Warmup scheduler created successfully")
            except Exception as e:
                print(f"  Failed to create warmup scheduler: {e}")
                print("  Falling back to standard CosineAnnealingLR")
                self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=self.config['max_epochs'],
                    eta_min=self.config.get('min_lr', 1e-6),
                )
        else:
            print("Using standard CosineAnnealingLR")
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config['max_epochs'],
                eta_min=self.config.get('min_lr', 1e-6),
            )
        
        print(f"Optimizer: AdamW (initial lr={self.config['learning_rate']})")
    
    def setup_loss_and_metrics(self):
        """Setup loss function and metrics with improvements."""
        print("\nSetting up loss and metrics...")
        actual_num_classes = 4  # Assuming 4 classes including background
        
        # IMPROVEMENT: Option to use Dynamic Loss for better balance
        if self.config.get('use_dynamic_loss', False):
            print("Using Dynamic Dice-CE Loss")
            self.loss_function = DynamicDiceCELoss(
                n_classes=self.config['out_channels'] + 1,  # +1 for background
                include_background=False,
            )
        else:
            # Standard Dice loss
            print("Using standard Dice Loss")
            self.loss_function = DiceLoss(
                include_background=False,
                to_onehot_y=True,
                sigmoid=False,  # Use softmax instead
                softmax=True,
                squared_pred=True,
            )
        
        # Dice metric for validation (image-wise only)
        self.dice_metric = DiceMetric(
            include_background=False,
            reduction="mean_batch",
            get_not_nans=False,
        )
        
        print("Metrics: Image-wise Dice Score")
    
    def setup_agents(self):
        """Setup agent system."""
        print("\nSetting up agent system...")
        
        self.agent_manager = create_agent_system(
            mode=self.config.get('agent_mode', 'all'),
            num_classes=self.config['out_channels'],
            device=self.device,
            warmup_epochs=self.config.get('agent_warmup_epochs', 50),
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
        Train for one epoch with per-iteration LR updates.
        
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
            # IMPROVEMENT: Per-iteration learning rate update
            if self.config.get('use_warmup_scheduler', True):
                current_step = (epoch - 1) * len(train_loader) + batch_idx
                self.scheduler.step(current_step)
                current_lr = self.scheduler.get_last_lr()[0]
            else:
                current_lr = self.optimizer.param_groups[0]['lr']
            
            step += 1
            self.training_state.batch_idx = batch_idx
            
            # Move data to device
            inputs = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)
            
            # CRITICAL FIX: Ensure labels are in correct range
            # Labels should be integers from 0 to 3
            labels = labels.long()
            unique_labels = torch.unique(labels)
            
            # Check label range
            if unique_labels.max() >= 4:
                print(f"WARNING: Label values out of range: {unique_labels.tolist()}")
                # Clip labels to valid range
                labels = torch.clamp(labels, 0, 3)

            # Debug: Print shapes on first batch of first epoch
            if epoch == 1 and batch_idx == 0:
                print(f"\n[DEBUG] Batch shapes and values:")
                print(f"  Input: {inputs.shape}")
                print(f"  Label: {labels.shape}")
                print(f"  Label unique values: {unique_labels.tolist()}")
                print(f"  Label dtype: {labels.dtype}")
                print(f"  Model output channels: {self.model.out_channels}")
                
            # Process through agent system
            agent_decisions = self.agent_manager.process_batch(
                batch=batch,
                backbone=self.model,
                state=self.training_state,
            )
            
            # Forward pass with sliding window inference for training
            self.optimizer.zero_grad()
            
            if self.config.get('use_sliding_window_training', True):
                roi_size = tuple(self.config.get('spatial_size', [128, 128, 128]))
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
            else:
                # Direct forward pass (faster but may use more memory)
                outputs = self.model(inputs)
            
            # Compute loss
            if self.config.get('use_dynamic_loss', False):
                # Dynamic loss returns multiple values
                loss, dice_loss, ce_loss, alpha = self.loss_function(outputs, labels)
                if epoch == 1 and batch_idx % 50 == 0:
                    print(f"  Dynamic Loss - Total: {loss:.4f}, Dice: {dice_loss:.4f}, CE: {ce_loss:.4f}, Alpha: {alpha:.4f}")
            else:
                # Standard loss
                loss_weights = agent_decisions.get('loss_weights')
                loss = self.loss_function(outputs, labels)
                
                if loss_weights is not None:
                    # Apply agent-determined class weights
                    loss = loss * loss_weights.mean()
            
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
                'lr': f"{current_lr:.2e}"
            })
            
            # Update agents with reward
            if step > 1:
                reward = -(loss.item() - self.training_state.current_loss)
                self.agent_manager.update_all(reward=reward)
            
            # Clear CUDA cache periodically
            if batch_idx % 10 == 0:
                torch.cuda.empty_cache()
        
        # Update scheduler if not using per-iteration updates
        if not self.config.get('use_warmup_scheduler', True):
            self.scheduler.step()
        
        return epoch_loss / step
    
    def validate_epoch(
        self, 
        val_loader: DataLoader, 
        epoch: int
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Validate model with image-wise Dice metrics only.
        
        Args:
            val_loader: Validation data loader
            epoch: Current epoch number
            
        Returns:
            Tuple of (val_loss, metrics_dict)
        """
        self.model.eval()
        val_loss = 0.0
        
        # Reset metrics
        self.dice_metric.reset()
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(val_loader, desc="Validation")):
                inputs = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)
                
                # CRITICAL FIX: Ensure labels are in correct range
                labels = labels.long()
                labels = torch.clamp(labels, 0, 3)

                # Sliding window inference for validation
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
                if self.config.get('use_dynamic_loss', False):
                    loss, _, _, _ = self.loss_function(outputs, labels)
                else:
                    loss = self.loss_function(outputs, labels)
                val_loss += loss.item()
                
                # Apply activation and get predictions
                outputs_activated = torch.softmax(outputs, dim=1)
                outputs_argmax = torch.argmax(outputs_activated, dim=1, keepdim=True)
                
                # Prepare for dice metric computation
                num_classes = outputs.shape[1]
                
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
                
                # Compute image-wise Dice
                self.dice_metric(
                    y_pred=outputs_one_hot[:, 1:],  # Skip background
                    y=labels_one_hot[:, 1:]
                )
        
        # Aggregate metrics
        val_loss = val_loss / len(val_loader)
        
        # Get dice scores
        dice_scores = self.dice_metric.aggregate()
        
        # Handle different shapes of dice_scores
        if dice_scores.ndim == 0:
            dice_mean = float(dice_scores.item())
            dice_per_class = [dice_mean] * (self.config['out_channels'])
        else:
            dice_per_class = dice_scores.cpu().numpy().tolist()
            dice_mean = float(dice_scores.mean().item())
        
        # Build results dictionary
        results = {
            'val_loss': val_loss,
            'dice_mean': dice_mean,
            'dice_scores': dice_per_class,
            'primary_metric': dice_mean,  # Use image-wise dice as primary metric
        }
        
        # Per-class dice scores
        for i in range(len(dice_per_class)):
            results[f'dice_class_{i}'] = float(dice_per_class[i])
            if hasattr(self.training_state, 'class_dice_scores'):
                if not hasattr(self.training_state, 'class_dice_scores'):
                    self.training_state.class_dice_scores = {}
                self.training_state.class_dice_scores[i] = float(dice_per_class[i])
        
        self.dice_metric.reset()
        
        return val_loss, results
    
    def display_validation_results(self, epoch: int, results: Dict[str, Any]):
        """Display validation results in a nice format."""
        print(f"\n{'='*70}")
        print(f"Epoch {epoch} Validation Results")
        print(f"{'='*70}")
        print(f"Val Loss:        {results['val_loss']:.4f}")
        print(f"Mean Dice Score: {results['dice_mean']:.4f}")
        
        # Per-class dice scores
        print("\nPer-class Dice Scores:")
        class_names = ['TC (Tumor Core)', 'WT (Whole Tumor)', 'ET (Enhancing Tumor)']
        for i in range(min(len(results['dice_scores']), len(class_names))):
            print(f"  {class_names[i]:20s}: {results['dice_scores'][i]:.4f}")
        print("="*70)
    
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
            print(f"\nSaved best checkpoint: Dice={metrics.get('primary_metric', 0):.4f}")
        
        # Save agent states
        if self.agent_manager is not None:
            agent_dir = self.output_dir / 'agents'
            agent_dir.mkdir(exist_ok=True)
            self.agent_manager.save_all_states(str(agent_dir))
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader):
        """
        Main training loop with improvements.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
        """
        # Store loaders for scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Reinitialize scheduler with correct steps_per_epoch
        if self.config.get('use_warmup_scheduler', True):
            self.setup_optimizer()
        
        print("\n" + "="*70)
        print("STARTING TRAINING WITH IMPROVED PIPELINE")
        print("="*70)
        print(f"Task: {self.task.upper()}")
        print(f"Data Format: {self.config.get('data_format', 'nifti').upper()}")
        print(f"Max Epochs: {self.max_epochs}")
        print(f"Validation Interval: Every {self.validation_interval} epochs")
        print(f"Primary Metric: Image-wise Dice Score")
        print("="*70 + "\n")
        
        for epoch in range(1, self.max_epochs + 1):
            print(f"\nEpoch {epoch}/{self.max_epochs}")
            print("-" * 70)
            
            # Training
            train_loss = self.train_epoch(train_loader, epoch)
            self.history['train_losses'].append(train_loss)
            
            # Track learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['learning_rates'].append(current_lr)
            
            # Validation - only every N epochs or at the end
            should_validate = (
                epoch % self.validation_interval == 0 or
                epoch == self.max_epochs
            )
            
            if should_validate:
                print(f"\n[Validation at epoch {epoch}]")
                val_loss, val_results = self.validate_epoch(val_loader, epoch)
                
                # Store history
                self.history['val_losses'].append(val_loss)
                self.history['val_dice_scores'].append(val_results['dice_mean'])
                
                # Display results
                self.display_validation_results(epoch, val_results)
                
                # Check if best model
                current_metric = val_results['primary_metric']
                is_best = current_metric > self.best_metric
                
                if is_best:
                    self.best_metric = current_metric
                    self.best_epoch = epoch
                    print(f"\nNew best model! Dice: {current_metric:.4f}")
                
                # Save checkpoint
                self.save_checkpoint(epoch, val_results, is_best)
            else:
                # Skip validation
                print(f"\nEpoch {epoch} Results:")
                print(f"  Train Loss: {train_loss:.4f}")
                print(f"  Learning Rate: {current_lr:.2e}")
                next_val = epoch + (self.validation_interval - epoch % self.validation_interval)
                print(f"  (Validation skipped - next at epoch {min(next_val, self.max_epochs)})")
            
            # Print agent statistics periodically
            if epoch % 20 == 0 and self.agent_manager is not None:
                print("\nAgent Statistics:")
                agent_stats = self.agent_manager.get_all_stats()
                for agent_id, stats in agent_stats.items():
                    print(f"  {agent_id}:")
                    for key, value in list(stats.items())[:5]:
                        if isinstance(value, (int, float)):
                            print(f"    {key}: {value:.4f}" if isinstance(value, float) else f"    {key}: {value}")
            
            # Periodic checkpoint
            if epoch % self.save_interval == 0 and not should_validate:
                checkpoint_path = self.output_dir / f'checkpoint_epoch_{epoch}.pt'
                checkpoint_metrics = {
                    'primary_metric': self.best_metric,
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
        print(f"Best Dice Score: {self.best_metric:.4f}")
        print(f"Results saved to: {self.output_dir}")
        
        # Save final training history
        self.history['best_epoch'] = self.best_epoch
        self.history['best_metric'] = self.best_metric
        
        history_path = self.output_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        print(f"Training history saved to: {history_path}")
        print("="*70 + "\n")


def create_dataloaders_with_format(
    args,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create dataloaders based on selected data format (NIfTI or H5).
    
    Args:
        args: Parsed arguments containing data paths and settings
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    if args.data_format == 'h5':
        print("Using H5 data format (faster loading with z-score normalization)")
        
        train_loader, val_loader = create_h5_dataloaders(
            h5_dir=args.h5_data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            spatial_size=tuple(args.spatial_size),
            seed=args.seed,
            enable_augmentation=True,
            task=args.task,
            persistent_workers=(args.num_workers > 0),
            pin_memory=True,
        )
    else:
        print("Using NIfTI data format")
        
        from brats_dataloader import create_brats_dataloaders
        
        train_loader, val_loader = create_brats_dataloaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            cache_rate=args.cache_rate,
            spatial_size=tuple(args.spatial_size),
            seed=args.seed,
            enable_augmentation=True,
            persistent_workers=(args.num_workers > 0),
            task=args.task,
        )
    
    return train_loader, val_loader


def main():
    """Main training script with all improvements."""
    parser = argparse.ArgumentParser(
        description="Train SwinUNETR with multi-agent RL system and improved training dynamics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, default='/scratch/jx2011/BraTS2025-GLI-TrainingData',
                        help='Path to NIfTI training data')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Path to output directory')
    parser.add_argument('--task', type=str, default='pre', choices=['pre', 'post'],
                        help='Task: pre or post operative')
    
    # Data format selection
    parser.add_argument('--data_format', type=str, default='h5',
                        choices=['nifti', 'h5'],
                        help='Data format to use (h5 recommended for speed)')
    parser.add_argument('--h5_data_dir', type=str,
                        default='/scratch/jx2011/BraTS2025-H5',
                        help='Path to H5 data directory')
    
    # Model arguments
    parser.add_argument('--spatial_size', type=int, nargs=3, default=[128, 128, 128],
                        help='Input spatial size (D H W)')
    parser.add_argument('--in_channels', type=int, default=4,
                        help='Number of input channels')
    parser.add_argument('--out_channels', type=int, default=4,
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
    parser.add_argument('--learning_rate', type=float, default=0.005,
                        help='Learning rate (0.005 recommended with warmup)')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Gradient clipping value (0 = no clipping)')
    parser.add_argument('--min_lr', type=float, default=1e-5,
                        help='Minimum learning rate for scheduler')
    
    # Scheduler arguments
    parser.add_argument('--use_warmup_scheduler', action='store_true', default=True,
                        help='Use cosine warmup scheduler')
    parser.add_argument('--warmup_epochs', type=int, default=30,
                        help='Number of warmup epochs')
    parser.add_argument('--start_warmup_lr', type=float, default=0,
                        help='Starting learning rate for warmup')
    
    # Loss arguments
    parser.add_argument('--use_dynamic_loss', action='store_true',
                        help='Use dynamic Dice-CE loss')
    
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
    
    # Data loading arguments
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--cache_rate', type=float, default=0.0,
                        help='Dataset cache rate for NIfTI (0.0 = no caching)')
    parser.add_argument('--sw_batch_size', type=int, default=4,
                        help='Sliding window batch size for inference')
    parser.add_argument('--use_sliding_window_training', action='store_true', default=True,
                        help='Use sliding window inference during training')
    
    # Other arguments
    parser.add_argument('--save_interval', type=int, default=50,
                        help='Checkpoint save interval (epochs)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--no-use_warmup_scheduler', dest='use_warmup_scheduler', 
                    action='store_false', help='Disable warmup scheduler')
    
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
    print("INITIALIZING IMPROVED SWINUNETR TRAINER")
    print("="*70)
    print(f"Output directory: {args.output_dir}")
    print(f"Task: {args.task}")
    print(f"Data format: {args.data_format.upper()}")
    print(f"Device: {args.device}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Warmup epochs: {args.warmup_epochs if args.use_warmup_scheduler else 'None'}")
    print(f"Dynamic loss: {'Yes' if args.use_dynamic_loss else 'No'}")
    print("="*70 + "\n")
    
    trainer = SwinUNETRTrainer(config, device=args.device)
    
    # Create data loaders based on format
    print("\nCreating data loaders...")
    train_loader, val_loader = create_dataloaders_with_format(args)

    # Setup model FIRST
    trainer.setup_model()

    # Set loaders IMMEDIATELY after model setup, BEFORE optimizer setup
    trainer.train_loader = train_loader
    trainer.val_loader = val_loader

    # NOW setup optimizer (it can access train_loader)
    trainer.setup_optimizer()
    trainer.setup_loss_and_metrics()
    trainer.setup_agents()
    trainer.setup_training_state()
    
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