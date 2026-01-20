#!/bin/bash
#SBATCH --job-name=swin_train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=v100
#SBATCH --output=logs/test_%j.out
#SBATCH --error=logs/test_%j.err

# ==============================================================================
# SwinUNETR Training with Multi-Agent System
# ==============================================================================

echo "=========================================="
echo "Job Information"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "GPUs: $CUDA_VISIBLE_DEVICES"
echo "Start Time: $(date)"
echo "=========================================="

# Load required modules
module purge
module load anaconda3/2020.07
module load cuda/11.8.0
module load cudnn/8.6.0.163-cuda11

# Activate your conda environment
source activate /scratch/jx2011/conda_envs/swinunetr
# Or if using base environment with pip:
# export PATH=/scratch/jx2011/.local/bin:$PATH
# export PYTHONPATH=/scratch/jx2011/.local/lib/python3.9/site-packages:$PYTHONPATH

# Set environment variables
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# Print environment info
echo ""
echo "Environment Information:"
echo "Python: $(which python)"
echo "Python version: $(python --version)"
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"
echo ""

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# Paths
DATA_DIR="/scratch/jx2011/BraTS2025-GLI-TrainingData"
OUTPUT_DIR="/scratch/jx2011/swinunetr_outputs/run_${SLURM_JOB_ID}"
CODE_DIR="/scratch/jx2011/swinunetr_agent_system"

# Task selection (pre or post)
TASK="pre"  # Change to "post" for post-operative

# Training parameters
MAX_EPOCHS=300
VALIDATION_INTERVAL=5
BATCH_SIZE=2
LEARNING_RATE=1e-4
WEIGHT_DECAY=1e-5

# Model parameters
SPATIAL_SIZE="128 128 128"
IN_CHANNELS=4
OUT_CHANNELS=4
FEATURE_SIZE=48
DROPOUT_RATE=0.2

# Agent parameters
AGENT_MODE="all"  # Options: none, weight, lesion, all
AGENT_WARMUP=50
AGENT_LR=1e-3
SMALL_LESION_THRESHOLD=100
SMALL_LESION_BOOST=2.0

# Data parameters
NUM_WORKERS=8
CACHE_RATE=0.0

# Other settings
SAVE_INTERVAL=10
EARLY_STOPPING_PATIENCE=30
SEED=42

# Create output directories
mkdir -p "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR/logs"
mkdir -p "$OUTPUT_DIR/checkpoints"
mkdir -p "$OUTPUT_DIR/agents"
mkdir -p "$OUTPUT_DIR/tensorboard"

# ==============================================================================
# RUN TRAINING
# ==============================================================================

cd "$CODE_DIR"

echo "Starting training with configuration:"
echo "  Data: $DATA_DIR"
echo "  Output: $OUTPUT_DIR"
echo "  Task: $TASK"
echo "  Epochs: $MAX_EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Agent Mode: $AGENT_MODE"
echo ""

# Run the training script
python train_swinunetr.py \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --task "$TASK" \
    --spatial_size $SPATIAL_SIZE \
    --in_channels $IN_CHANNELS \
    --out_channels $OUT_CHANNELS \
    --feature_size $FEATURE_SIZE \
    --dropout_rate $DROPOUT_RATE \
    --max_epochs $MAX_EPOCHS \
    --validation_interval $VALIDATION_INTERVAL \
    --batch_size $BATCH_SIZE \
    --learning_rate $LEARNING_RATE \
    --weight_decay $WEIGHT_DECAY \
    --agent_mode "$AGENT_MODE" \
    --agent_warmup_epochs $AGENT_WARMUP \
    --agent_lr $AGENT_LR \
    --small_lesion_threshold $SMALL_LESION_THRESHOLD \
    --small_lesion_boost $SMALL_LESION_BOOST \
    --num_workers $NUM_WORKERS \
    --cache_rate $CACHE_RATE \
    --save_interval $SAVE_INTERVAL \
    --seed $SEED \
    # --early_stopping_patiesnce $EARLY_STOPPING_PATIENCE \
    # --use_brats_metrics \
    
    2>&1 | tee "$OUTPUT_DIR/logs/training.log"

# Capture exit code
EXIT_CODE=${PIPESTATUS[0]}

# ==============================================================================
# POST-PROCESSING
# ==============================================================================

echo ""
echo "=========================================="
echo "Training completed with exit code: $EXIT_CODE"
echo "End Time: $(date)"
echo "=========================================="

# If successful, create summary
if [ $EXIT_CODE -eq 0 ]; then
    echo "SUCCESS" > "$OUTPUT_DIR/status.txt"
    
    # Create summary report
    python -c "
import json
import os
from pathlib import Path

output_dir = Path('$OUTPUT_DIR')
history_file = output_dir / 'training_history.json'

if history_file.exists():
    with open(history_file, 'r') as f:
        history = json.load(f)
    
    print('\nTraining Summary:')
    print(f'  Best Epoch: {history.get(\"best_epoch\", \"N/A\")}')
    print(f'  Best Dice: {history.get(\"best_metric\", \"N/A\")}')
    if 'train_losses' in history:
        print(f'  Final Train Loss: {history[\"train_losses\"][-1]:.4f}')
    if 'val_dice_scores' in history:
        print(f'  Final Val Dice: {history[\"val_dice_scores\"][-1]:.4f}')
"
    
    echo ""
    echo "Results saved to: $OUTPUT_DIR"
    echo "Best model: $OUTPUT_DIR/checkpoint_best.pt"
else
    echo "FAILED" > "$OUTPUT_DIR/status.txt"
    echo "Training failed. Check logs at: $OUTPUT_DIR/logs/"
fi

echo "=========================================="
echo "Job $SLURM_JOB_ID completed"
echo "=========================================="