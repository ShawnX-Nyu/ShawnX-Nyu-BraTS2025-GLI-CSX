# Quick Start Guide - SwinUNETR Multi-Agent System

## 5-Minute Setup

### 1. Install (2 minutes)
```bash
pip install torch torchvision monai numpy scipy tqdm
```

### 2. Test (1 minute)
```bash
python test_components.py
```

### 3. Configure (1 minute)
Edit `run_training.sh`:
```bash
DATA_DIR="/path/to/your/data"  # <-- Change this
OUTPUT_DIR="./outputs/exp1"     # <-- Change this
```

### 4. Train (1 minute to start)
```bash
bash run_training.sh
```

That's it! 🚀

---

## Understanding the Output

During training, you'll see:
```
Epoch 1/300
-------------------------------------------------
  Train Loss: 0.4523
  Val Loss:   0.4231  
  Dice Mean:  0.7634
    Class 1: 0.7823
    Class 2: 0.7654
    Class 3: 0.7425

Agent Statistics:
  weight_agent:
    mean_reward: 0.0234
    current_weights: [1.02, 0.98, 1.05, 0.95]
  small_lesion_agent:
    small_lesion_ratio: 0.234
    mean_small_size: 67.3
```

---

## What Each Agent Does

### 🎯 Weight Adjustment Agent
- Watches class performance (Dice scores)
- Adjusts loss weights to focus on weak classes
- **When it helps**: Imbalanced classes, one class lagging

### 🔬 Small Lesion Agent  
- Finds lesions < 100 voxels
- Applies 2x boost to small lesion loss
- **When it helps**: Missing small tumors, boundary detection

---

## Common Configurations

### High Memory GPU (>24GB)
```bash
--batch_size 4 --spatial_size 128 128 128
```

### Low Memory GPU (<16GB)
```bash
--batch_size 1 --spatial_size 96 96 96 --use_checkpoint
```

### Fast Iteration (Testing)
```bash
--max_epochs 50 --agent_warmup_epochs 10
```

### Production Training
```bash
--max_epochs 300 --agent_warmup_epochs 50 --cache_rate 0.1
```

---

## Agent Modes Explained

```bash
--agent_mode all          # Both agents (recommended)
--agent_mode weight_only  # Only weight adjustment  
--agent_mode lesion_only  # Only small lesion focus
--agent_mode none         # Baseline (no agents)
```

**Tip**: Start with `all` mode for best results.

---

## Monitoring Training

Watch these metrics:
- **Dice Mean**: Overall segmentation quality (higher = better)
- **Class Dice**: Per-class performance
- **Agent Rewards**: Should be positive and increasing
- **Weight History**: Should adapt over time

---

## When to Stop Training

✅ Good signs:
- Validation Dice > 0.85
- Stable for 20+ epochs
- Agent rewards plateaued

⚠️ Warning signs:
- Validation loss increasing (overfitting)
- Dice scores decreasing
- Large gap between train/val metrics

---

## Quick Troubleshooting

**GPU Out of Memory**
```bash
--batch_size 1 --spatial_size 96 96 96
```

**Training Too Slow**
```bash
--num_workers 8 --cache_rate 0.2
```

**Agents Not Helping**
- Check: epoch > warmup (default 50)
- Try: Increase warmup to 100
- Or: Start with `--agent_mode none` as baseline

**Model Not Converging**
```bash
--learning_rate 1e-3  # Increase LR
--agent_warmup_epochs 100  # More warmup
```

---

## File Locations

After training:
```
outputs/exp1/
├── checkpoint_best.pt      ← Use this for inference
├── checkpoint_latest.pt    ← For resuming training
├── training_history.json   ← Metrics over time
└── agents/                 ← Agent states
```

---

## Loading Trained Model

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

# Load weights
checkpoint = torch.load('outputs/exp1/checkpoint_best.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Inference
with torch.no_grad():
    prediction = model(input_volume)
```

---

## Next Steps After Training

1. **Evaluate**: Test on held-out test set
2. **Analyze**: Check which classes are weak
3. **Tune**: Adjust agent parameters
4. **Retrain**: With optimized settings
5. **Deploy**: Use best checkpoint for inference

---

## Getting Help

1. Check `README.md` for detailed docs
2. Read `SUMMARY.md` for implementation details
3. Review code comments - they're extensive!
4. Check error messages - they're descriptive
5. Run `test_components.py` to verify setup

---

## Pro Tips

💡 **Cache your data**: Use `--cache_rate 0.1` for 10x faster loading

💡 **Start small**: Test with 10 epochs first, then scale up

💡 **Watch agents**: They activate after warmup (epoch 50 by default)

💡 **Save everything**: Checkpoints include all training state

💡 **Monitor early**: First 10 epochs show if something is wrong

---

## Typical Training Timeline

```
Epoch 1-50:   Baseline training (agents warming up)
Epoch 51-100: Agents activate, rapid improvement
Epoch 101-200: Steady improvement, fine-tuning
Epoch 201-300: Convergence, diminishing returns
```

---

## Success Metrics

| Metric | Good | Great | Excellent |
|--------|------|-------|-----------|
| Dice Mean | >0.80 | >0.85 | >0.90 |
| Class 1 | >0.75 | >0.80 | >0.85 |
| Class 2 | >0.75 | >0.80 | >0.85 |
| Class 3 | >0.70 | >0.75 | >0.80 |

---

**Ready to train? Run `python test_components.py` first!**

Good luck! 🍀
