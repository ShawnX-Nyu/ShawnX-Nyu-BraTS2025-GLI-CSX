# SwinUNETR with Multi-Agent Reinforcement Learning

A comprehensive implementation of SwinUNETR for 3D medical image segmentation with an integrated multi-agent reinforcement learning system. This codebase includes:

- **SwinUNETR Architecture**: State-of-the-art Swin Transformer-based U-Net with configurable dropout (0.2)
- **Advanced Data Augmentation**: Comprehensive 3D augmentation pipeline
- **Multi-Agent RL System**: 
  - Weight Adjustment Agent: Dynamically adjusts class weights
  - Small Lesion Agent: Focuses training on small lesions
- **Easy Configuration**: Modular design for simple modification

## Features

### 🏗️ Architecture
- **SwinUNETR backbone** with Swin Transformer encoder
- **Configurable dropout rate** (default: 0.2)
- **Feature size**: 48 (adjustable)
- **Gradient checkpointing** support for memory efficiency

### 🔄 Data Augmentation
- Spatial augmentations: Flipping, rotation, affine transforms
- Intensity augmentations: Scaling, shifting, noise, smoothing, contrast
- Configurable augmentation probability
- Smart cropping with foreground focus

### 🤖 Agent System
- **Weight Adjustment Agent**: 
  - Uses policy network to learn optimal class weights
  - Adapts based on per-class performance
  - Priority: HIGH
  
- **Small Lesion Agent**:
  - Identifies small lesions (< 100 voxels)
  - Applies focal loss with boost factor (2.0x)
  - Tracks small lesion statistics
  - Priority: NORMAL

### 📊 Training Features
- Mixed Dice + Cross-Entropy loss
- Cosine annealing learning rate schedule
- Gradient clipping
- Sliding window inference for validation
- Comprehensive checkpointing
- Training history logging

## Installation

```bash
# Install dependencies
pip install torch torchvision
pip install monai
pip install scipy numpy tqdm

# Clone or download this repository
git clone <your-repo-url>
cd swinunetr-agent
```

## Project Structure

```
swinunetr-agent/
├── swinunetr_backbone.py      # SwinUNETR model definition
├── data_transforms.py          # Data augmentation & preprocessing
├── train_swinunetr.py         # Main training script
├── agents/
│   ├── __init__.py            # Agent package
│   ├── base_agent.py          # Base agent classes
│   ├── weight_adjustment_agent.py  # Weight adjustment agent
│   ├── small_lesion_agent.py  # Small lesion focused agent
│   └── agent_manager.py       # Agent coordination
├── config_example.json        # Example configuration
└── README.md                  # This file
```

## Quick Start

### 1. Prepare Your Data

Organize your data in the following structure:
```
data/
├── train/
│   ├── case_001/
│   │   ├── image.nii.gz
│   │   └── label.nii.gz
│   ├── case_002/
│   │   ├── image.nii.gz
│   │   └── label.nii.gz
│   └── ...
```

### 2. Configure Training

Edit `config_example.json` or pass arguments via command line:

```json
{
  "data_dir": "/path/to/data",
  "output_dir": "./outputs/experiment_1",
  "spatial_size": [128, 128, 128],
  "in_channels": 4,
  "out_channels": 4,
  "dropout_rate": 0.2,
  "max_epochs": 300,
  "batch_size": 2,
  "learning_rate": 0.0001,
  "agent_mode": "all",
  "agent_warmup_epochs": 50
}
```

### 3. Train the Model

```bash
python train_swinunetr.py \
    --data_dir /path/to/data \
    --output_dir ./outputs/exp1 \
    --spatial_size 128 128 128 \
    --in_channels 4 \
    --out_channels 4 \
    --dropout_rate 0.2 \
    --max_epochs 300 \
    --batch_size 2 \
    --learning_rate 1e-4 \
    --agent_mode all \
    --agent_warmup_epochs 50 \
    --small_lesion_threshold 100 \
    --small_lesion_boost 2.0
```

## Agent Modes

The system supports four agent modes:

1. **`all`** (recommended): Enable all agents
   ```bash
   --agent_mode all
   ```

2. **`weight_only`**: Only weight adjustment agent
   ```bash
   --agent_mode weight_only
   ```

3. **`lesion_only`**: Only small lesion agent
   ```bash
   --agent_mode lesion_only
   ```

4. **`none`**: No agents (baseline training)
   ```bash
   --agent_mode none
   ```

## Configuration Parameters

### Model Parameters
- `spatial_size`: Input volume size (D, H, W) - default: [128, 128, 128]
- `in_channels`: Input channels - default: 4
- `out_channels`: Output classes - default: 4
- `feature_size`: Swin feature dimension - default: 48
- `dropout_rate`: Dropout rate - default: 0.2
- `use_checkpoint`: Enable gradient checkpointing - default: False

### Training Parameters
- `max_epochs`: Training epochs - default: 300
- `batch_size`: Batch size - default: 2
- `learning_rate`: Initial learning rate - default: 1e-4
- `weight_decay`: Weight decay - default: 1e-5
- `grad_clip`: Gradient clipping value - default: 1.0
- `min_lr`: Minimum learning rate - default: 1e-6

### Agent Parameters
- `agent_mode`: Agent configuration - default: "all"
- `agent_warmup_epochs`: Warmup before agents activate - default: 50
- `agent_lr`: Agent learning rate - default: 1e-3
- `small_lesion_threshold`: Small lesion threshold (voxels) - default: 100
- `small_lesion_boost`: Boost factor for small lesions - default: 2.0

### Data Parameters
- `num_workers`: Data loading workers - default: 4
- `cache_rate`: Dataset cache rate (0.0-1.0) - default: 0.0
- `val_split`: Validation split ratio - default: 0.2
- `enable_augmentation`: Enable data augmentation - default: True

## Modifying the Code

### Adding a New Agent

1. Create a new agent class in `agents/`:

```python
# agents/my_new_agent.py
from .base_agent import BaseAgent, AgentConfig, TrainingState

class MyNewAgent(BaseAgent):
    def initialize(self, **kwargs):
        # Initialize your agent
        pass
    
    def process(self, batch, backbone, state, **kwargs):
        # Process batch and return decisions
        return {}
    
    def update(self, reward, **kwargs):
        # Update agent based on reward
        return {}
```

2. Register in `agents/__init__.py`:

```python
from .my_new_agent import MyNewAgent

__all__ = [
    # ... existing exports
    'MyNewAgent',
]
```

3. Add to agent manager in `agents/agent_manager.py`:

```python
def create_agent_system(...):
    # ... existing code
    
    my_agent = MyNewAgent(
        config=my_config,
        device=device,
    )
    manager.add_agent(my_agent)
```

### Modifying Data Augmentation

Edit `data_transforms.py`:

```python
def get_train_transforms(...):
    augmentation_transforms = [
        # Add your custom augmentation
        RandMyCustomAugmentd(
            keys=["image", "label"],
            prob=0.15,
            # ... parameters
        ),
        # ... existing augmentations
    ]
```

### Changing the Loss Function

Edit `train_swinunetr.py`:

```python
def setup_loss_and_metrics(self):
    # Replace with your preferred loss
    self.loss_function = MyCustomLoss(
        # ... parameters
    )
```

## Output Files

Training produces the following outputs:

```
output_dir/
├── config.json                 # Training configuration
├── checkpoint_latest.pt        # Latest checkpoint
├── checkpoint_best.pt          # Best model checkpoint
├── training_history.json       # Loss and metric history
└── agents/                     # Agent states
    ├── weight_agent_state.pt
    └── small_lesion_agent_state.pt
```

## Checkpoint Contents

Each checkpoint includes:
- `model_state_dict`: Model weights
- `optimizer_state_dict`: Optimizer state
- `scheduler_state_dict`: LR scheduler state
- `metrics`: Validation metrics
- `config`: Training configuration
- `best_metric`: Best validation metric

## Loading a Trained Model

```python
import torch
from swinunetr_backbone import create_swinunetr_backbone

# Create model
model = create_swinunetr_backbone(
    spatial_size=(128, 128, 128),
    in_channels=4,
    out_channels=4,
    dropout_rate=0.2,
)

# Load checkpoint
checkpoint = torch.load('checkpoint_best.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Use for inference
with torch.no_grad():
    output = model(input_tensor)
```

## Advanced Features

### Memory Optimization

For limited GPU memory:
```bash
python train_swinunetr.py \
    --batch_size 1 \
    --use_checkpoint \
    --cache_rate 0.0
```

### Custom Warmup Schedule

Modify agent warmup in `train_swinunetr.py`:

```python
def should_act(self, state: TrainingState) -> bool:
    # Custom warmup logic
    if state.epoch < custom_warmup:
        return False
    return True
```

## Performance Tips

1. **Cache Dataset**: Use `--cache_rate 0.1` to cache 10% of data in memory
2. **Gradient Checkpointing**: Enable with `--use_checkpoint` for larger models
3. **Batch Size**: Adjust based on GPU memory
4. **Num Workers**: Set to number of CPU cores for faster data loading
5. **Mixed Precision**: Can be added by modifying the training loop

## Troubleshooting

### Out of Memory
- Reduce batch size: `--batch_size 1`
- Enable checkpointing: `--use_checkpoint`
- Reduce spatial size: `--spatial_size 96 96 96`

### Slow Training
- Increase num_workers: `--num_workers 8`
- Enable caching: `--cache_rate 0.1`
- Use smaller validation set

### Agent Not Acting
- Check warmup epochs: Agents activate after warmup
- Verify agent mode: Use `--agent_mode all`
- Check agent stats in output logs

## Citation

If you use this code, please cite:

```bibtex
@article{swinunetr,
  title={Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images},
  author={Hatamizadeh, Ali and others},
  journal={arXiv preprint arXiv:2201.01266},
  year={2022}
}
```

## License

This project is provided for research and educational purposes.

## Contact

For questions or issues, please open an issue on GitHub or contact the maintainers.

## Acknowledgments

- MONAI framework for medical imaging
- Swin Transformer architecture
- Original UNet-Agent implementation

---

**Happy Training! 🚀**
