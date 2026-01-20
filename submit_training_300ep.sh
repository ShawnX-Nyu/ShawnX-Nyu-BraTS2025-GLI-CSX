#!/bin/bash
#SBATCH --job-name=swin_h5_300ep
#SBATCH --output=/scratch/%u/logs/swin_h5_300ep_%j.out
#SBATCH --error=/scratch/%u/logs/swin_h5_300ep_%j.err
#SBATCH --time=48:00:00
#SBATCH --mem=64GB
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=v100

# =============================================================================
# SwinUNETR Full Training - 300 Epochs with H5 Data
# =============================================================================

echo "=========================================="
echo "SwinUNETR H5 Training - 300 Epochs"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Started: $(date)"
echo "=========================================="

# Set up environment
module purge
module load anaconda3/2020.07
module load cuda/11.8.0
module load cudnn/8.6.0.163-cuda11

# Activate conda environment
source activate /scratch/jx2011/conda_envs/swinunetr

# Verify environment
echo ""
echo "Environment Check:"
echo "  Python: $(which python)"
echo "  CUDA: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo ""

# Set paths
SCRIPT_DIR="/scratch/jx2011/swinunetr_agent_system"
OUTPUT_BASE="/scratch/jx2011/swinunetr_outputs"
DATA_DIR="/scratch/jx2011/BraTS2025-H5"

# Create unique output directory with timestamp
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="${OUTPUT_BASE}/h5_training_300ep_${TIMESTAMP}"
mkdir -p "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR/logs"
mkdir -p "$OUTPUT_DIR/checkpoints"

# Copy important scripts to output directory for reproducibility
cp "$SCRIPT_DIR/train_swinunetr_improved.py" "$OUTPUT_DIR/"
cp "$SCRIPT_DIR/h5_dataloader_simple.py" "$OUTPUT_DIR/"
cp "$SCRIPT_DIR/swinunetr_backbone.py" "$OUTPUT_DIR/"
cp "$SCRIPT_DIR/agents.py" "$OUTPUT_DIR/" 2>/dev/null || true

# Training configuration
TASK="pre"
MAX_EPOCHS=300
BATCH_SIZE=2
LEARNING_RATE=0.001  # Conservative LR without warmup
MIN_LR=1e-5
SPATIAL_SIZE="128 128 128"
IN_CHANNELS=4
OUT_CHANNELS=4  # Fixed for BraTS (4 classes including background)
FEATURE_SIZE=48
DROPOUT_RATE=0.2
VALIDATION_INTERVAL=5
SAVE_INTERVAL=20
NUM_WORKERS=8
GRAD_CLIP=1.0
WEIGHT_DECAY=1e-5

# Agent configuration
AGENT_MODE="all"
AGENT_WARMUP=50
AGENT_LR=1e-3
SMALL_THRESHOLD=100
SMALL_BOOST=2.0

# Save configuration to file
cat > "$OUTPUT_DIR/training_config.txt" << EOF
========================================
SwinUNETR Training Configuration
========================================
Date: $(date)
Job ID: $SLURM_JOB_ID
Node: $SLURM_NODELIST

Data Configuration:
  Format: H5
  Directory: $DATA_DIR
  Task: $TASK
  
Model Configuration:
  Architecture: SwinUNETR
  Input channels: $IN_CHANNELS
  Output channels: $OUT_CHANNELS
  Feature size: $FEATURE_SIZE
  Dropout rate: $DROPOUT_RATE
  Spatial size: $SPATIAL_SIZE
  
Training Configuration:
  Max epochs: $MAX_EPOCHS
  Batch size: $BATCH_SIZE
  Learning rate: $LEARNING_RATE
  Min LR: $MIN_LR
  Weight decay: $WEIGHT_DECAY
  Gradient clipping: $GRAD_CLIP
  Validation interval: $VALIDATION_INTERVAL
  Save interval: $SAVE_INTERVAL
  Workers: $NUM_WORKERS
  
Agent Configuration:
  Mode: $AGENT_MODE
  Warmup epochs: $AGENT_WARMUP
  Agent LR: $AGENT_LR
  Small lesion threshold: $SMALL_THRESHOLD
  Small lesion boost: $SMALL_BOOST
  
Output Directory: $OUTPUT_DIR
========================================
EOF

echo "Configuration saved to: $OUTPUT_DIR/training_config.txt"
echo ""

# Navigate to script directory
cd "$SCRIPT_DIR"

# Run training with error handling
echo "Starting training..."
echo "Output directory: $OUTPUT_DIR"
echo ""

python -u train_swinunetr_improved.py \
    --data_format h5 \
    --h5_data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --task $TASK \
    --spatial_size $SPATIAL_SIZE \
    --in_channels $IN_CHANNELS \
    --out_channels $OUT_CHANNELS \
    --feature_size $FEATURE_SIZE \
    --dropout_rate $DROPOUT_RATE \
    --max_epochs $MAX_EPOCHS \
    --validation_interval $VALIDATION_INTERVAL \
    --save_interval $SAVE_INTERVAL \
    --batch_size $BATCH_SIZE \
    --learning_rate $LEARNING_RATE \
    --min_lr $MIN_LR \
    --weight_decay $WEIGHT_DECAY \
    --grad_clip $GRAD_CLIP \
    --agent_mode $AGENT_MODE \
    --agent_warmup_epochs $AGENT_WARMUP \
    --agent_lr $AGENT_LR \
    --small_lesion_threshold $SMALL_THRESHOLD \
    --small_lesion_boost $SMALL_BOOST \
    --num_workers $NUM_WORKERS \
    --device cuda \
    --seed 42 \
    --no-use_warmup_scheduler \
    --no-use_dynamic_loss \
    --sw_batch_size 4

EXIT_CODE=$?

# Training completed
echo ""
echo "=========================================="
echo "Training Completed"
echo "=========================================="
echo "Exit Code: $EXIT_CODE"
echo "Finished: $(date)"
echo ""

if [ $EXIT_CODE -eq 0 ]; then
    echo "SUCCESS: Training completed normally"
    
    # List checkpoint files
    echo ""
    echo "Checkpoint files:"
    ls -lh "$OUTPUT_DIR"/checkpoint*.pt 2>/dev/null || echo "No checkpoints found"
    
    # Show final metrics if available
    if [ -f "$OUTPUT_DIR/training_history.json" ]; then
        echo ""
        echo "Final metrics:"
        python -c "
import json
with open('$OUTPUT_DIR/training_history.json', 'r') as f:
    history = json.load(f)
    print(f'  Best epoch: {history.get(\"best_epoch\", \"N/A\")}')
    print(f'  Best dice: {history.get(\"best_metric\", \"N/A\")}')
    if 'val_dice_scores' in history and history['val_dice_scores']:
        print(f'  Final val dice: {history[\"val_dice_scores\"][-1]:.4f}')
" 2>/dev/null || echo "Could not read metrics"
    fi
    
    # Create success marker
    touch "$OUTPUT_DIR/TRAINING_COMPLETED"
    
else
    echo "FAILED: Training did not complete successfully"
    echo "Check the log files for errors:"
    echo "  Output: $OUTPUT_DIR/../logs/swin_h5_300ep_${SLURM_JOB_ID}.out"
    echo "  Error: $OUTPUT_DIR/../logs/swin_h5_300ep_${SLURM_JOB_ID}.err"
    
    # Create failure marker
    touch "$OUTPUT_DIR/TRAINING_FAILED"
fi

# Final summary
echo ""
echo "=========================================="
echo "Job Summary"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Total runtime: $SECONDS seconds"
echo "Output saved to: $OUTPUT_DIR"
echo ""

# Send notification (if you have mail configured)
echo "Training job $SLURM_JOB_ID completed with exit code $EXIT_CODE" | \
    mail -s "SwinUNETR Training Completed" jx2011@nyu.edu 2>/dev/null || true

echo "=========================================="