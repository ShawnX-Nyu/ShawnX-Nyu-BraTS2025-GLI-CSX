# SwinUNETR Multi-Agent System - Implementation Summary

## Overview
This is a complete implementation of SwinUNETR with a multi-agent reinforcement learning system, adapted from your previous UNet-Agent architecture. The system includes comprehensive data augmentation with dropout rate of 0.2 as requested.

## What's Included

### Core Files

1. **swinunetr_backbone.py** (6.6 KB)
   - SwinUNETR model wrapper with configurable parameters
   - Dropout rate: 0.2 (configurable)
   - Feature extraction capabilities for agent system
   - Easy-to-use factory function
   - Model introspection utilities

2. **data_transforms.py** (11.5 KB)
   - Comprehensive 3D data augmentation pipeline
   - Spatial augmentations: flipping, rotation, affine transforms
   - Intensity augmentations: scaling, shifting, noise, smoothing, contrast
   - Separate train/val/inference transforms
   - TransformConfig class for easy management

3. **train_swinunetr.py** (20.7 KB)
   - Complete training pipeline
   - Integrated agent system
   - Mixed Dice + Cross-Entropy loss
   - Cosine annealing scheduler
   - Sliding window inference for validation
   - Comprehensive checkpointing
   - Command-line interface

### Agent System (agents/)

4. **agents/base_agent.py** (7.4 KB)
   - Abstract base class for all agents
   - AgentConfig for configuration
   - TrainingState for shared state
   - Priority system for execution order

5. **agents/weight_adjustment_agent.py** (10.0 KB)
   - Dynamically adjusts loss weights based on class performance
   - Uses policy network with RL
   - Tracks weight history and statistics
   - Adapted from your previous implementation

6. **agents/small_lesion_agent.py** (12.1 KB)
   - **NEW**: Focuses training on small lesions
   - Identifies lesions < 100 voxels (configurable)
   - Applies focal loss with 2x boost (configurable)
   - Tracks lesion statistics
   - Uses connected component analysis

7. **agents/agent_manager.py** (10.1 KB)
   - Coordinates multiple agents
   - Priority-based execution
   - Aggregates decisions from all agents
   - Save/load agent states

8. **agents/__init__.py** (0.9 KB)
   - Package exports and version info

### Configuration & Documentation

9. **README.md** (10.0 KB)
   - Comprehensive documentation
   - Installation instructions
   - Quick start guide
   - Configuration parameters
   - Modification examples
   - Troubleshooting

10. **config_example.json** (1.8 KB)
    - Complete example configuration
    - All parameters documented
    - Ready to modify for your data

11. **requirements.txt** (0.6 KB)
    - All Python dependencies
    - Version specifications
    - Optional dependencies noted

### Utility Scripts

12. **run_training.sh** (2.6 KB)
    - Convenient bash script to run training
    - All parameters in one place
    - Easy to modify

13. **test_components.py** (7.2 KB)
    - Comprehensive test suite
    - Tests all components
    - Verifies system is working
    - **Run this first before training!**

## Key Features Implemented

### ✅ SwinUNETR Architecture
- State-of-the-art Swin Transformer encoder
- U-Net decoder with skip connections
- Dropout rate: 0.2 (as requested)
- Feature size: 48 (configurable)
- Gradient checkpointing support

### ✅ Data Augmentation (as requested)
- **Spatial augmentations**:
  - Random flipping (3 axes, 10% each)
  - Random 90° rotation (10%)
  - Affine transforms (20%): rotation, scaling
  
- **Intensity augmentations**:
  - Random intensity scaling (15%)
  - Random intensity shifting (15%)
  - Gaussian noise (15%)
  - Gaussian smoothing (15%)
  - Contrast adjustment (15%)

All augmentation probabilities are configurable!

### ✅ Dropout Rate = 0.2 (as requested)
- Integrated into SwinUNETR architecture
- Applied in transformer blocks
- Additional dropout before final output
- Configurable via `--dropout_rate` parameter

### ✅ Multi-Agent System
**Adapted from your previous work:**
- Weight Adjustment Agent (from your UNet implementation)
- Small Lesion Agent (NEW - as you requested!)

**Agent Modes**:
- `all`: Both agents active (recommended)
- `weight_only`: Only weight adjustment
- `lesion_only`: Only small lesion focus
- `none`: Baseline without agents

### ✅ Easy Modification
- Modular design with clear separation
- Well-documented code
- Configuration via JSON or command-line
- Factory functions for easy creation
- Template classes for adding new agents

## How to Use

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Test System
```bash
python test_components.py
```

### Step 3: Configure Training
Edit `run_training.sh` or `config_example.json` with your paths and parameters.

### Step 4: Train Model
```bash
# Using bash script
bash run_training.sh

# Or directly with Python
python train_swinunetr.py \
    --data_dir /path/to/data \
    --output_dir ./outputs/exp1 \
    --dropout_rate 0.2 \
    --agent_mode all \
    --max_epochs 300
```

## Key Differences from Original UNet

| Feature | Original UNet | SwinUNETR |
|---------|--------------|-----------|
| Encoder | CNN-based | Swin Transformer |
| Receptive Field | Local | Global attention |
| Parameters | ~31M | ~62M |
| Memory | Lower | Higher |
| Performance | Good | State-of-the-art |

## Agent Configuration

### Weight Adjustment Agent
```python
# Automatically adjusts class weights based on performance
# Activates after warmup (default: 50 epochs)
# Learning rate: 1e-3 (configurable)
```

### Small Lesion Agent  
```python
# Focuses on lesions < 100 voxels (configurable)
# Boost factor: 2.0x (configurable)
# Uses focal loss with gamma=2.0
# Tracks small lesion statistics
```

## File Structure
```
swinunetr_agent_system/
├── swinunetr_backbone.py      # Model definition
├── data_transforms.py          # Augmentation
├── train_swinunetr.py         # Training pipeline
├── agents/                     # Agent system
│   ├── __init__.py
│   ├── base_agent.py
│   ├── weight_adjustment_agent.py
│   ├── small_lesion_agent.py
│   └── agent_manager.py
├── README.md                   # Documentation
├── config_example.json        # Example config
├── requirements.txt           # Dependencies
├── run_training.sh           # Run script
└── test_components.py        # Test suite
```

## Outputs During Training

```
output_dir/
├── config.json                # Your configuration
├── checkpoint_latest.pt       # Latest checkpoint
├── checkpoint_best.pt         # Best model
├── training_history.json      # Loss/metrics history
└── agents/                    # Agent states
    ├── weight_agent_state.pt
    └── small_lesion_agent_state.pt
```

## Adaptation Notes

### From Your Previous UNet
I've adapted the following components:
- ✅ Agent system architecture
- ✅ Weight adjustment agent logic
- ✅ Training state management
- ✅ Loss computation pipeline
- ✅ Checkpoint saving/loading

### New Components
- ✅ SwinUNETR backbone (replacing UNet)
- ✅ Small lesion focused agent (as requested)
- ✅ Enhanced data augmentation
- ✅ Dropout integration
- ✅ Transform configuration system

## Testing Checklist

Before training on real data:
- [ ] Run `python test_components.py` - all tests pass
- [ ] Verify GPU is available and working
- [ ] Check data directory structure
- [ ] Modify paths in `run_training.sh`
- [ ] Test with small subset first
- [ ] Monitor first few epochs

## Modification Guide

### Adding a New Agent
1. Create `agents/my_agent.py` inheriting from `BaseAgent`
2. Implement `initialize()`, `process()`, `update()`
3. Add to `agents/__init__.py`
4. Register in `agent_manager.py`

### Changing Augmentation
Edit `data_transforms.py`:
```python
# Add your augmentation
RandMyAugmentation(
    keys=["image", "label"],
    prob=0.15,
    # ... parameters
)
```

### Adjusting Dropout
```bash
--dropout_rate 0.3  # Increase dropout
--dropout_rate 0.1  # Decrease dropout
```

## Performance Tips

For best results:
1. Start with `--cache_rate 0.1` for faster data loading
2. Use `--batch_size 2` on 24GB GPU
3. Enable `--use_checkpoint` for large models
4. Monitor agent statistics every 10 epochs
5. Adjust agent warmup based on convergence

## Common Issues & Solutions

**Out of Memory**
```bash
--batch_size 1 --spatial_size 96 96 96
```

**Agents Not Acting**
- Check epoch > warmup_epochs
- Verify agent_mode is not "none"

**Slow Training**
```bash
--num_workers 8 --cache_rate 0.1
```

## Citation

Based on:
- SwinUNETR (Hatamizadeh et al., 2022)
- Your previous UNet-Agent implementation
- MONAI framework

## Next Steps

1. ✅ **Test**: Run `python test_components.py`
2. 🔧 **Configure**: Edit paths in `run_training.sh`
3. 🚀 **Train**: Execute `bash run_training.sh`
4. 📊 **Monitor**: Check outputs and agent statistics
5. 🎯 **Optimize**: Adjust hyperparameters based on results

## Questions?

The code is well-documented with:
- Docstrings in every function
- Inline comments explaining logic
- Type hints for clarity
- Example usage in `__main__` blocks

Read the comments in each file for detailed explanations!

---

**Total Lines of Code**: ~1,500 lines
**Estimated Training Time**: 2-3 days on single GPU (24GB) for 300 epochs
**GPU Memory**: 10-16 GB (batch_size=2, spatial_size=128³)

**Status**: ✅ Ready to use!
