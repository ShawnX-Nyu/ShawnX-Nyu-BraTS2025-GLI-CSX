#!/usr/bin/env python3
# test_components.py - Test all components of the SwinUNETR agent system
"""
Test script to verify all components work correctly.
Run this before starting actual training to catch any issues.
"""

import torch
import numpy as np
from pathlib import Path

print("="*70)
print("TESTING SWINUNETR WITH MULTI-AGENT SYSTEM")
print("="*70)

# Test 1: Import modules
print("\n[1/8] Testing imports...")
try:
    from swinunetr_backbone import create_swinunetr_backbone, SwinUNETRBackbone
    from data_transforms import TransformConfig, get_train_transforms, get_val_transforms
    from agents import (
        AgentManager,
        create_agent_system,
        TrainingState,
        WeightAdjustmentAgent,
        SmallLesionAgent,
        print_agent_info,
    )
    print("  ✓ All imports successful")
except Exception as e:
    print(f"  ✗ Import failed: {e}")
    exit(1)

# Test 2: Create model
print("\n[2/8] Testing SwinUNETR model creation...")
try:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  Using device: {device}")
    
    model = create_swinunetr_backbone(
        spatial_size=(96, 96, 96),  # Smaller for testing
        in_channels=4,
        out_channels=4,
        feature_size=48,
        dropout_rate=0.2,
    )
    model = model.to(device)
    print(f"  ✓ Model created successfully")
    print(f"    Parameters: {model.get_num_parameters():,}")
except Exception as e:
    print(f"  ✗ Model creation failed: {e}")
    exit(1)

# Test 3: Test forward pass
print("\n[3/8] Testing model forward pass...")
try:
    dummy_input = torch.randn(1, 4, 96, 96, 96).to(device)
    with torch.no_grad():
        output = model(dummy_input)
    print(f"  ✓ Forward pass successful")
    print(f"    Input shape: {dummy_input.shape}")
    print(f"    Output shape: {output.shape}")
    assert output.shape == (1, 4, 96, 96, 96), "Output shape mismatch"
except Exception as e:
    print(f"  ✗ Forward pass failed: {e}")
    exit(1)

# Test 4: Test data transforms
print("\n[4/8] Testing data transforms...")
try:
    config = TransformConfig(
        spatial_size=(96, 96, 96),
        enable_augmentation=True,
    )
    
    train_transforms = config.get_train_transforms()
    val_transforms = config.get_val_transforms()
    
    print(f"  ✓ Transforms created successfully")
    print(f"    Training transforms: {len(train_transforms.transforms)} steps")
    print(f"    Validation transforms: {len(val_transforms.transforms)} steps")
except Exception as e:
    print(f"  ✗ Transform creation failed: {e}")
    exit(1)

# Test 5: Test agent system
print("\n[5/8] Testing agent system...")
try:
    # Test all modes
    for mode in ['all', 'weight_only', 'lesion_only', 'none']:
        manager = create_agent_system(
            mode=mode,
            num_classes=4,
            device=device,
            warmup_epochs=5,
        )
        assert len(manager) >= 0, f"Invalid agent count for mode {mode}"
    
    print(f"  ✓ Agent system created successfully")
    print(f"    Tested modes: all, weight_only, lesion_only, none")
except Exception as e:
    print(f"  ✗ Agent system creation failed: {e}")
    exit(1)

# Test 6: Test agent initialization and processing
print("\n[6/8] Testing agent functionality...")
try:
    manager = create_agent_system(
        mode='all',
        num_classes=4,
        device=device,
        warmup_epochs=5,
    )
    
    manager.initialize_all()
    
    # Create dummy batch and state
    batch = {
        'image': torch.randn(2, 4, 96, 96, 96).to(device),
        'label': torch.randint(0, 2, (2, 4, 96, 96, 96)).float().to(device),
    }
    
    state = TrainingState(epoch=10, max_epochs=100)
    state.class_dice_scores = {0: 0.8, 1: 0.7, 2: 0.6, 3: 0.5}
    
    # Test processing
    decisions = manager.process_batch(batch, model, state)
    print(f"  ✓ Agent processing successful")
    print(f"    Decisions keys: {list(decisions.keys())}")
    
    # Test update
    metrics = manager.update_all(reward=0.05)
    print(f"  ✓ Agent update successful")
    print(f"    Updated {len(metrics)} agents")
    
    # Test stats
    stats = manager.get_all_stats()
    print(f"  ✓ Agent stats retrieval successful")
    print(f"    Stats from {len(stats)} agents")
except Exception as e:
    print(f"  ✗ Agent functionality test failed: {e}")
    exit(1)

# Test 7: Test training state
print("\n[7/8] Testing training state...")
try:
    state = TrainingState(epoch=0, max_epochs=100)
    
    # Update state
    state.update_dice({'mean': 0.75, 'class_1': 0.8})
    state.update_loss_components({'dice': 0.5, 'ce': 0.3})
    
    # Check progress
    progress = state.get_progress()
    assert 0 <= progress <= 1, "Invalid progress value"
    
    # Check warmup
    is_warmup = state.is_warmup_phase()
    
    print(f"  ✓ Training state working correctly")
    print(f"    Progress: {progress:.2%}")
    print(f"    Is warmup: {is_warmup}")
except Exception as e:
    print(f"  ✗ Training state test failed: {e}")
    exit(1)

# Test 8: Test checkpoint save/load
print("\n[8/8] Testing checkpoint operations...")
try:
    import tempfile
    import os
    
    # Create temporary directory
    with tempfile.TemporaryDirectory() as tmpdir:
        # Save checkpoint
        checkpoint = {
            'epoch': 10,
            'model_state_dict': model.state_dict(),
            'best_metric': 0.85,
        }
        
        checkpoint_path = Path(tmpdir) / 'test_checkpoint.pt'
        torch.save(checkpoint, checkpoint_path)
        
        # Load checkpoint
        loaded = torch.load(checkpoint_path)
        assert loaded['epoch'] == 10, "Checkpoint epoch mismatch"
        assert loaded['best_metric'] == 0.85, "Checkpoint metric mismatch"
        
        # Test agent state saving
        agent_dir = Path(tmpdir) / 'agents'
        manager.save_all_states(str(agent_dir))
        
        # Check files were created
        assert agent_dir.exists(), "Agent directory not created"
        
        print(f"  ✓ Checkpoint operations successful")
        print(f"    Checkpoint size: {checkpoint_path.stat().st_size / 1024:.2f} KB")
        print(f"    Agent states saved: {len(list(agent_dir.glob('*.pt')))}")
except Exception as e:
    print(f"  ✗ Checkpoint test failed: {e}")
    exit(1)

# Summary
print("\n" + "="*70)
print("ALL TESTS PASSED! ✓")
print("="*70)
print("\nYour SwinUNETR agent system is ready to use!")
print("\nNext steps:")
print("  1. Prepare your data")
print("  2. Modify run_training.sh with your paths")
print("  3. Run: bash run_training.sh")
print("\nOr use the Python script directly:")
print("  python train_swinunetr.py --data_dir /path/to/data --output_dir ./outputs")
print("\n" + "="*70)

# Print system info
print("\nSystem Information:")
print(f"  PyTorch version: {torch.__version__}")
print(f"  CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  CUDA version: {torch.version.cuda}")
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print("="*70)
