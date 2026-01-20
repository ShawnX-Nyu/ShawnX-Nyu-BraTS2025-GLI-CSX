#!/usr/bin/env python3
"""
Debug version of train_swinunetr.py with extensive logging
This will help identify why agents cause training to fail
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import json
import traceback
from typing import Dict, Any, Optional

class DebugSwinUNETRTrainer:
    """
    Debug trainer with extensive logging for agent issues
    """
    
    def __init__(self, config: Dict[str, Any], device: str = 'cuda'):
        self.config = config
        self.device = device
        self.debug_mode = True  # Enable debug logging
        
        # Create output directory
        self.output_dir = Path(config['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Debug log file
        self.debug_log = self.output_dir / 'debug_log.txt'
        self.log_debug("="*70)
        self.log_debug("DEBUG MODE ENABLED - EXTENSIVE LOGGING")
        self.log_debug("="*70)
        
        # Initialize components
        self.model = None
        self.agent_manager = None
        self.best_metric = 0.0
        
    def log_debug(self, message: str):
        """Write debug message to file and console"""
        with open(self.debug_log, 'a') as f:
            f.write(f"{message}\n")
        print(f"[DEBUG] {message}")
    
    def setup_model(self):
        """Setup model with shape verification"""
        from swinunetr_backbone import create_swinunetr_backbone
        
        self.log_debug("\n=== SETTING UP MODEL ===")
        self.log_debug(f"in_channels: {self.config['in_channels']}")
        self.log_debug(f"out_channels: {self.config['out_channels']}")
        
        # CRITICAL: Ensure out_channels is 4 for BraTS
        if self.config['out_channels'] != 4:
            self.log_debug(f"WARNING: out_channels is {self.config['out_channels']}, should be 4!")
            self.config['out_channels'] = 4
            self.log_debug("FIXED: Set out_channels to 4")
        
        self.model = create_swinunetr_backbone(
            spatial_size=tuple(self.config['spatial_size']),
            in_channels=self.config['in_channels'],
            out_channels=self.config['out_channels'],
            feature_size=self.config.get('feature_size', 48),
            dropout_rate=self.config.get('dropout_rate', 0.2),
        ).to(self.device)
        
        # Test model output shape
        with torch.no_grad():
            dummy_input = torch.randn(1, self.config['in_channels'], 64, 64, 64).to(self.device)
            dummy_output = self.model(dummy_input)
            self.log_debug(f"Model test - Input shape: {dummy_input.shape}")
            self.log_debug(f"Model test - Output shape: {dummy_output.shape}")
            
            if dummy_output.shape[1] != 4:
                raise ValueError(f"Model outputs {dummy_output.shape[1]} channels, expected 4!")
    
    def setup_agents_debug(self):
        """Setup agents with debugging to identify issues"""
        self.log_debug("\n=== SETTING UP AGENTS ===")
        self.log_debug(f"Agent mode: {self.config.get('agent_mode', 'none')}")
        
        agent_mode = self.config.get('agent_mode', 'none')
        
        if agent_mode == 'none':
            self.log_debug("No agents - baseline mode")
            self.agent_manager = None
            return
        
        try:
            # Import with error handling
            self.log_debug("Importing agent modules...")
            from agents import create_agent_system, AgentManager
            
            # Create agent system with debugging
            self.log_debug(f"Creating agent system with mode: {agent_mode}")
            self.agent_manager = create_agent_system(
                mode=agent_mode,
                num_classes=self.config['out_channels'],
                device=self.device,
                warmup_epochs=self.config.get('agent_warmup_epochs', 50),
                weight_lr=self.config.get('agent_lr', 1e-3),
                small_threshold=self.config.get('small_lesion_threshold', 100),
                boost_factor=self.config.get('small_lesion_boost', 2.0),
            )
            
            # Initialize agents
            self.log_debug("Initializing agents...")
            self.agent_manager.initialize_all()
            
            # Log agent details
            self.log_debug(f"Number of agents: {len(self.agent_manager)}")
            for agent_id, agent in self.agent_manager.agents.items():
                self.log_debug(f"  Agent: {agent_id}")
                self.log_debug(f"    Enabled: {agent.enabled}")
                self.log_debug(f"    Priority: {agent.config.priority}")
                self.log_debug(f"    Warmup: {agent.config.warmup_epochs}")
                
        except Exception as e:
            self.log_debug(f"ERROR setting up agents: {str(e)}")
            self.log_debug(f"Traceback: {traceback.format_exc()}")
            self.agent_manager = None
    
    def setup_loss_function_debug(self):
        """Setup loss function with correct configuration"""
        from monai.losses import DiceLoss, DiceCELoss
        from monai.metrics import DiceMetric
        
        self.log_debug("\n=== SETTING UP LOSS FUNCTION ===")
        
        # Use DiceCELoss for better performance
        self.loss_function = DiceCELoss(
            include_background=False,  # Exclude background
            to_onehot_y=True,          # Convert labels to one-hot
            sigmoid=False,             # Not sigmoid for multi-class
            softmax=True,              # Use softmax for multi-class
            batch=True,
            smooth_nr=1e-5,
            smooth_dr=1e-5,
        )
        
        self.log_debug("Loss function: DiceCELoss")
        self.log_debug("  include_background: False")
        self.log_debug("  to_onehot_y: True")
        self.log_debug("  softmax: True")
        
        # Setup metrics
        self.dice_metric = DiceMetric(
            include_background=False,
            reduction="mean_batch",
            get_not_nans=False,
        )
    
    def train_epoch_debug(self, train_loader, epoch):
        """Training epoch with detailed debugging"""
        self.model.train()
        epoch_loss = 0.0
        
        self.log_debug(f"\n=== TRAINING EPOCH {epoch} ===")
        
        from agents import TrainingState
        
        # Create training state
        training_state = TrainingState(
            epoch=epoch,
            max_epochs=self.config['max_epochs'],
        )
        
        for batch_idx, batch in enumerate(train_loader):
            if batch_idx >= 2 and self.debug_mode:  # Only process first 2 batches in debug
                break
                
            try:
                # Get data
                inputs = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)
                
                if batch_idx == 0:
                    self.log_debug(f"Batch {batch_idx} shapes:")
                    self.log_debug(f"  Input: {inputs.shape}")
                    self.log_debug(f"  Label: {labels.shape}")
                    self.log_debug(f"  Label unique values: {torch.unique(labels).tolist()}")
                
                # Process through agents if enabled
                agent_decisions = {}
                if self.agent_manager and epoch >= 1:  # Start agents from epoch 1
                    self.log_debug(f"Processing batch {batch_idx} through agents...")
                    
                    try:
                        # Update training state
                        training_state.batch_idx = batch_idx
                        training_state.total_batches = len(train_loader)
                        
                        # Get agent decisions
                        agent_decisions = self.agent_manager.process_batch(
                            batch=batch,
                            backbone=self.model,
                            state=training_state,
                        )
                        
                        self.log_debug(f"Agent decisions: {list(agent_decisions.keys())}")
                        
                        # Log loss weights if provided
                        if 'loss_weights' in agent_decisions:
                            weights = agent_decisions['loss_weights']
                            self.log_debug(f"  Loss weights shape: {weights.shape if hasattr(weights, 'shape') else 'scalar'}")
                            if hasattr(weights, 'shape') and weights.numel() <= 10:
                                self.log_debug(f"  Loss weights values: {weights.tolist()}")
                                
                    except Exception as e:
                        self.log_debug(f"ERROR in agent processing: {str(e)}")
                        self.log_debug(f"Traceback: {traceback.format_exc()}")
                        agent_decisions = {}
                
                # Forward pass
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                
                if batch_idx == 0:
                    self.log_debug(f"Model output shape: {outputs.shape}")
                    if outputs.shape[1] != 4:
                        self.log_debug(f"ERROR: Expected 4 output channels, got {outputs.shape[1]}")
                
                # Compute loss
                try:
                    # Check if we have loss weights from agents
                    if 'loss_weights' in agent_decisions:
                        loss_weights = agent_decisions['loss_weights']
                        # Apply weights carefully
                        base_loss = self.loss_function(outputs, labels)
                        
                        # Handle different weight formats
                        if isinstance(loss_weights, torch.Tensor):
                            if loss_weights.shape == torch.Size([4]):  # Per-class weights
                                # Create spatial weight map
                                weight_map = torch.ones_like(labels).float()
                                for i in range(1, 4):  # Skip background
                                    weight_map[labels == i] = loss_weights[i].item()
                                loss = base_loss * weight_map.mean()
                            else:
                                loss = base_loss * loss_weights.mean()
                        else:
                            loss = base_loss
                    else:
                        loss = self.loss_function(outputs, labels)
                    
                    if batch_idx == 0:
                        self.log_debug(f"Loss computed: {loss.item():.4f}")
                        
                except Exception as e:
                    self.log_debug(f"ERROR computing loss: {str(e)}")
                    self.log_debug(f"Output shape: {outputs.shape}")
                    self.log_debug(f"Label shape: {labels.shape}")
                    raise
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                if self.config.get('grad_clip', 0) > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config['grad_clip']
                    )
                
                self.optimizer.step()
                epoch_loss += loss.item()
                
                # Update agents with reward
                if self.agent_manager and epoch >= 1:
                    try:
                        # Simple reward based on loss decrease
                        reward = -loss.item()  # Negative loss as reward
                        self.agent_manager.update_all(reward=reward)
                    except Exception as e:
                        self.log_debug(f"ERROR updating agents: {str(e)}")
                
            except Exception as e:
                self.log_debug(f"ERROR in batch {batch_idx}: {str(e)}")
                self.log_debug(f"Traceback: {traceback.format_exc()}")
                raise
        
        avg_loss = epoch_loss / min(len(train_loader), 2 if self.debug_mode else len(train_loader))
        self.log_debug(f"Epoch {epoch} average loss: {avg_loss:.4f}")
        return avg_loss
    
    def validate_epoch_debug(self, val_loader, epoch):
        """Validation with proper metric calculation"""
        self.model.eval()
        val_loss = 0.0
        
        self.log_debug(f"\n=== VALIDATION EPOCH {epoch} ===")
        
        # Reset metrics
        self.dice_metric.reset()
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                if batch_idx >= 2 and self.debug_mode:  # Limit batches in debug mode
                    break
                    
                inputs = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)
                
                if batch_idx == 0:
                    self.log_debug(f"Validation batch shapes:")
                    self.log_debug(f"  Input: {inputs.shape}")
                    self.log_debug(f"  Label: {labels.shape}")
                
                from monai.inferers import sliding_window_inference
                # Forward pass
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
                
                # Compute loss
                loss = self.loss_function(outputs, labels)
                val_loss += loss.item()
                
                # Compute metrics properly
                try:
                    # Apply softmax
                    outputs_soft = torch.softmax(outputs, dim=1)
                    outputs_argmax = torch.argmax(outputs_soft, dim=1, keepdim=True)
                    
                    # Convert to one-hot for dice metric
                    num_classes = outputs.shape[1]
                    
                    if num_classes == 4:  # Correct for BraTS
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
                        
                        # Compute dice excluding background
                        self.dice_metric(
                            y_pred=outputs_one_hot[:, 1:],  # Skip channel 0 (background)
                            y=labels_one_hot[:, 1:]
                        )
                        
                        if batch_idx == 0:
                            self.log_debug(f"Dice metric updated successfully")
                            self.log_debug(f"  Prediction shape: {outputs_one_hot[:, 1:].shape}")
                            self.log_debug(f"  Label shape: {labels_one_hot[:, 1:].shape}")
                    else:
                        self.log_debug(f"ERROR: Model has {num_classes} output channels, expected 4!")
                        
                except Exception as e:
                    self.log_debug(f"ERROR computing metrics: {str(e)}")
                    self.log_debug(f"Traceback: {traceback.format_exc()}")
        
        # Aggregate metrics
        val_loss = val_loss / min(len(val_loader), 2 if self.debug_mode else len(val_loader))
        
        # Get dice scores
        dice_scores = self.dice_metric.aggregate()
        
        if isinstance(dice_scores, torch.Tensor):
            if dice_scores.numel() == 1:
                dice_mean = float(dice_scores.item())
                dice_per_class = [dice_mean] * 3
            else:
                dice_per_class = dice_scores.cpu().numpy().tolist()
                dice_mean = float(dice_scores.mean().item())
        else:
            dice_mean = 0.0
            dice_per_class = [0.0] * 3
        
        self.log_debug(f"Validation results:")
        self.log_debug(f"  Loss: {val_loss:.4f}")
        self.log_debug(f"  Dice mean: {dice_mean:.4f}")
        self.log_debug(f"  Dice per class: {dice_per_class}")
        
        results = {
            'val_loss': val_loss,
            'dice_mean': dice_mean,
            'dice_scores': dice_per_class,
            'primary_metric': dice_mean,
        }
        
        self.dice_metric.reset()
        
        return val_loss, results
    
    def run_debug_training(self, train_loader, val_loader):
        """Run debug training for a few epochs"""
        self.log_debug("\n=== STARTING DEBUG TRAINING ===")
        
        # Setup optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config['learning_rate']
        )
        
        # Train for 2 epochs in debug mode
        max_debug_epochs = 2
        
        for epoch in range(1, max_debug_epochs + 1):
            self.log_debug(f"\n{'='*50}")
            self.log_debug(f"EPOCH {epoch}/{max_debug_epochs}")
            self.log_debug(f"{'='*50}")
            
            # Train
            train_loss = self.train_epoch_debug(train_loader, epoch)
            
            # Validate
            val_loss, val_results = self.validate_epoch_debug(val_loader, epoch)
            
            # Check if metrics are updating
            if val_results['dice_mean'] == 0.0:
                self.log_debug("WARNING: Dice metric is 0.0 - metrics not updating!")
            else:
                self.log_debug(f"SUCCESS: Dice metric updated to {val_results['dice_mean']:.4f}")
        
        self.log_debug("\n=== DEBUG TRAINING COMPLETED ===")
        self.log_debug("Check debug_log.txt for full details")


def main():
    """Main debug function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Debug SwinUNETR training")
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--agent_mode', type=str, default='none',
                        choices=['none', 'weight', 'lesion', 'all'])
    parser.add_argument('--debug_batches', type=int, default=2,
                        help='Number of batches to process in debug mode')
    
    args = parser.parse_args()
    
    # Configuration
    config = {
        'data_dir': args.data_dir,
        'output_dir': args.output_dir,
        'task': 'pre',
        'spatial_size': [96, 96, 96],
        'in_channels': 4,
        'out_channels': 4,  # CRITICAL: Must be 4!
        'feature_size': 48,
        'dropout_rate': 0.2,
        'max_epochs': 2,
        'batch_size': 2,
        'learning_rate': 1e-4,
        'grad_clip': 1.0,
        'agent_mode': args.agent_mode,
        'agent_warmup_epochs': 0,  # Start agents immediately for debugging
        'agent_lr': 1e-3,
        'small_lesion_threshold': 100,
        'small_lesion_boost': 2.0,
    }
    
    print("="*70)
    print("DEBUG MODE - SWINUNETR WITH AGENTS")
    print("="*70)
    print(f"Agent mode: {args.agent_mode}")
    print(f"Output dir: {args.output_dir}")
    print("="*70)
    
    # Create trainer
    trainer = DebugSwinUNETRTrainer(config)
    
    # Setup components
    trainer.setup_model()
    trainer.setup_agents_debug()
    trainer.setup_loss_function_debug()
    
    # Create simple data loaders for testing
    from brats_dataloader import create_brats_dataloaders
    
    train_loader, val_loader = create_brats_dataloaders(
        data_dir=args.data_dir,
        batch_size=2,
        num_workers=0,
        cache_rate=0.0,
        spatial_size=(96, 96, 96),
        task='pre',
    )
    
    # Run debug training
    trainer.run_debug_training(train_loader, val_loader)
    
    print("\n" + "="*70)
    print("DEBUG COMPLETED")
    print(f"Check {trainer.debug_log} for detailed logs")
    print("="*70)


if __name__ == "__main__":
    main()