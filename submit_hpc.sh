#!/bin/bash
#SBATCH --job-name=swinunetr_agent
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=v100
#SBATCH --output=logs/swinunetr_%j.out
#SBATCH --error=logs/swinunetr_%j.err

# =============================================================================
# NYU HPC - SwinUNETR with Multi-Agent Training
# =============================================================================

echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Starting at: $(date)"
echo "=========================================="

# Load modules
module purge
module load anaconda3/2020.07
module load cuda/11.8.0
module load cudnn/8.6.0.163-cuda11

# Activate conda environment (create one if needed)
# conda create -n swinunetr python=3.9
# conda activate swinunetr
# pip install -r requirements.txt
source activate swinunetr

# Print environment info
echo ""
echo "Environment Information:"
echo "  Python: $(which python)"
echo "  CUDA: $CUDA_HOME"
python -c "import torch; print(f'  PyTorch: {torch.__version__}'); print(f'  CUDA Available: {torch.cuda.is_available()}')"
echo ""

# =============================================================================
# CONFIGURATION - Modify these paths for your setup
# =============================================================================

# Data paths (modify for your data location)
DATA_DIR="/scratch/jx2011/BraTS2025-GLI-TrainingData"
OUTPUT_DIR="/scratch/jx2011/swinunetr_outputs/exp_${SLURM_JOB_ID}"
TASK="pre"  # Options: "pre" or "post"

# Create directories
mkdir -p "$OUTPUT_DIR"
mkdir -p logs

# Model parameters
SPATIAL_SIZE="96 96 96"
IN_CHANNELS=4
OUT_CHANNELS=4
FEATURE_SIZE=48
DROPOUT_RATE=0.2

# Training parameters
MAX_EPOCHS=300
BATCH_SIZE=2
LEARNING_RATE=1e-4
WEIGHT_DECAY=1e-5
GRAD_CLIP=1.0

# Agent parameters
AGENT_MODE="all"  # Options: all, weight_only, lesion_only, none
AGENT_WARMUP=50
AGENT_LR=1e-3
SMALL_THRESHOLD=100
SMALL_BOOST=2.0

# Data parameters
NUM_WORKERS=8  # Use more workers on HPC
CACHE_RATE=0.1  # Cache some data for speed

# Hardware
DEVICE="cuda"
SEED=42

# =============================================================================
# Run Training
# =============================================================================

echo "Configuration:"
echo "  Data Dir: $DATA_DIR"
echo "  Output Dir: $OUTPUT_DIR"
echo "  Spatial Size: $SPATIAL_SIZE"
echo "  Batch Size: $BATCH_SIZE"
echo "  Max Epochs: $MAX_EPOCHS"
echo "  Agent Mode: $AGENT_MODE"
echo "  Num Workers: $NUM_WORKERS"
echo ""

# Run training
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
    --batch_size $BATCH_SIZE \
    --learning_rate $LEARNING_RATE \
    --weight_decay $WEIGHT_DECAY \
    --grad_clip $GRAD_CLIP \
    --agent_mode $AGENT_MODE \
    --agent_warmup_epochs $AGENT_WARMUP \
    --agent_lr $AGENT_LR \
    --small_lesion_threshold $SMALL_THRESHOLD \
    --small_lesion_boost $SMALL_BOOST \
    --num_workers $NUM_WORKERS \
    --cache_rate $CACHE_RATE \
    --device $DEVICE \
    --seed $SEED

# =============================================================================
# Cleanup and Summary
# =============================================================================

echo ""
echo "=========================================="
echo "Job completed at: $(date)"
echo "Results saved to: $OUTPUT_DIR"
echo "=========================================="

# Print summary
if [ -f "$OUTPUT_DIR/training_history.json" ]; then
    echo ""
    echo "Training Summary:"
    python -c "
import json
with open('$OUTPUT_DIR/training_history.json', 'r') as f:
    history = json.load(f)
print(f\"  Best Epoch: {history['best_epoch']}\")
print(f\"  Best Dice: {history['best_metric']:.4f}\")
print(f\"  Final Train Loss: {history['train_losses'][-1]:.4f}\")
print(f\"  Final Val Loss: {history['val_losses'][-1]:.4f}\")
"
fi

echo ""
echo "Job logs: logs/swinunetr_${SLURM_JOB_ID}.out"
echo "Done!"
