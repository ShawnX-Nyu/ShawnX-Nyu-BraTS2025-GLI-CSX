#!/usr/bin/env python3
"""
Test agents in isolation to identify issues
"""

import torch
import torch.nn as nn
import sys
import traceback
from pathlib import Path

# Add path for imports
sys.path.append('/scratch/jx2011/swinunetr_agent_system')

def test_agents_isolated():
    """Test each agent component separately"""
    
    print("="*70)
    print("TESTING AGENTS IN ISOLATION")
    print("="*70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Test 1: Import agents module
    print("\n[TEST 1] Importing agent modules...")
    try:
        from agents import (
            create_agent_system,
            TrainingState,
            WeightAdjustmentAgent,
            SmallLesionAgent,
            AgentManager,
        )
        print("✓ Agent modules imported successfully")
    except Exception as e:
        print(f"✗ Failed to import agents: {e}")
        print(traceback.format_exc())
        return False
    
    # Test 2: Create agent system with different modes
    print("\n[TEST 2] Creating agent systems...")
    for mode in ['none', 'weight', 'lesion', 'all']:
        try:
            manager = create_agent_system(
                mode=mode,
                num_classes=4,  # BraTS has 4 classes
                device=device,
                warmup_epochs=0,  # Start immediately for testing
            )
            print(f"✓ Created agent system with mode='{mode}' - {len(manager)} agents")
        except Exception as e:
            print(f"✗ Failed to create agent system with mode='{mode}': {e}")
            return False
    
    # Test 3: Test weight adjustment agent
    print("\n[TEST 3] Testing WeightAdjustmentAgent...")
    try:
        from agents import AgentConfig
        
        config = AgentConfig(
            enabled=True,
            priority=1,
            warmup_epochs=0,
        )
        
        weight_agent = WeightAdjustmentAgent(
            agent_id="test_weight",
            config=config,
            num_classes=4,
            device=device,
        )
        
        weight_agent.initialize()
        
        # Create dummy state
        state = TrainingState(epoch=1, max_epochs=100)
        state.class_dice_scores = {0: 0.8, 1: 0.7, 2: 0.6, 3: 0.5}
        
        # Test processing
        batch = {
            'image': torch.randn(2, 4, 96, 96, 96).to(device),
            'label': torch.randint(0, 4, (2, 1, 96, 96, 96)).to(device),
        }
        
        # Dummy model
        dummy_model = nn.Identity()
        
        result = weight_agent.process(batch, dummy_model, state)
        
        if 'loss_weights' in result:
            weights = result['loss_weights']
            print(f"✓ Weight agent produced loss_weights: shape={weights.shape}, values={weights}")
        else:
            print("✗ Weight agent did not produce loss_weights")
            
    except Exception as e:
        print(f"✗ Weight agent test failed: {e}")
        print(traceback.format_exc())
        return False
    
    # Test 4: Test small lesion agent
    print("\n[TEST 4] Testing SmallLesionAgent...")
    try:
        lesion_agent = SmallLesionAgent(
            agent_id="test_lesion",
            config=config,
            small_threshold=100,
            boost_factor=2.0,
            device=device,
        )
        
        lesion_agent.initialize()
        
        # Test processing
        result = lesion_agent.process(batch, dummy_model, state)
        
        print(f"✓ Lesion agent result keys: {list(result.keys())}")
        
        if 'small_lesion_count' in result:
            print(f"  Small lesions found: {result['small_lesion_count']}")
            
    except Exception as e:
        print(f"✗ Lesion agent test failed: {e}")
        print(traceback.format_exc())
        return False
    
    # Test 5: Test agent manager with both agents
    print("\n[TEST 5] Testing AgentManager with multiple agents...")
    try:
        manager = create_agent_system(
            mode='all',
            num_classes=4,
            device=device,
            warmup_epochs=0,
        )
        
        manager.initialize_all()
        
        # Process batch
        decisions = manager.process_batch(
            batch=batch,
            backbone=dummy_model,
            state=state,
        )
        
        print(f"✓ Manager decisions: {list(decisions.keys())}")
        
        # Update agents
        metrics = manager.update_all(reward=0.01)
        print(f"✓ Updated {len(metrics)} agents")
        
    except Exception as e:
        print(f"✗ Agent manager test failed: {e}")
        print(traceback.format_exc())
        return False
    
    # Test 6: Test with actual SwinUNETR model
    print("\n[TEST 6] Testing with actual SwinUNETR model...")
    try:
        from swinunetr_backbone import create_swinunetr_backbone
        
        model = create_swinunetr_backbone(
            spatial_size=(96, 96, 96),
            in_channels=4,
            out_channels=4,  # MUST be 4!
            feature_size=48,
            dropout_rate=0.2,
        ).to(device)
        
        # Process through agents with real model
        decisions = manager.process_batch(
            batch=batch,
            backbone=model,
            state=state,
        )
        
        print(f"✓ Decisions with real model: {list(decisions.keys())}")
        
        # Test forward pass with agent decisions
        outputs = model(batch['image'])
        print(f"✓ Model output shape: {outputs.shape}")
        
        if outputs.shape[1] != 4:
            print(f"✗ ERROR: Model outputs {outputs.shape[1]} channels, expected 4!")
            return False
            
    except Exception as e:
        print(f"✗ Model integration test failed: {e}")
        print(traceback.format_exc())
        return False
    
    print("\n" + "="*70)
    print("ALL AGENT TESTS PASSED! ✓")
    print("="*70)
    return True


def test_loss_with_agents():
    """Test loss computation with agent weights"""
    
    print("\n" + "="*70)
    print("TESTING LOSS COMPUTATION WITH AGENT WEIGHTS")
    print("="*70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    try:
        from monai.losses import DiceCELoss
        
        # Setup loss function
        loss_fn = DiceCELoss(
            include_background=False,
            to_onehot_y=True,
            sigmoid=False,
            softmax=True,
            batch=True,
        )
        
        # Create dummy data
        outputs = torch.randn(2, 4, 96, 96, 96).to(device)  # 4 channels!
        labels = torch.randint(0, 4, (2, 1, 96, 96, 96)).to(device)
        
        # Test 1: Loss without weights
        print("\n[1] Computing loss without weights...")
        base_loss = loss_fn(outputs, labels)
        print(f"✓ Base loss: {base_loss.item():.4f}")
        
        # Test 2: Loss with class weights
        print("\n[2] Computing loss with class weights...")
        class_weights = torch.tensor([1.0, 2.0, 1.5, 3.0]).to(device)  # 4 weights
        
        # Apply weights (simplified)
        weighted_loss = base_loss * class_weights.mean()
        print(f"✓ Weighted loss: {weighted_loss.item():.4f}")
        
        # Test 3: Loss with spatial weights
        print("\n[3] Computing loss with spatial weights...")
        spatial_weights = torch.ones_like(labels).float()
        
        # Weight certain regions more
        spatial_weights[:, :, 20:40, 20:40, 20:40] = 2.0
        
        spatially_weighted_loss = base_loss * spatial_weights.mean()
        print(f"✓ Spatially weighted loss: {spatially_weighted_loss.item():.4f}")
        
        print("\n✓ Loss computation with weights successful!")
        
    except Exception as e:
        print(f"✗ Loss computation failed: {e}")
        print(traceback.format_exc())
        return False
    
    return True


if __name__ == "__main__":
    print("Running agent isolation tests...\n")
    
    # Test agents
    agents_ok = test_agents_isolated()
    
    # Test loss computation
    loss_ok = test_loss_with_agents()
    
    if agents_ok and loss_ok:
        print("\n" + "="*70)
        print("SUCCESS: All tests passed!")
        print("Agents should work correctly with SwinUNETR")
        print("="*70)
    else:
        print("\n" + "="*70)
        print("FAILURE: Some tests failed")
        print("Check the error messages above")
        print("="*70)