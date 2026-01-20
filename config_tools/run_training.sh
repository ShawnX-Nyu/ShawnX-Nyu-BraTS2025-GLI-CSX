#!/bin/bash
# run_training.sh - Convenient script to run SwinUNETR training

# =============================================================================
# CONFIGURATION - Modify these variables according to your setup
# =============================================================================

# Data paths
DATA_DIR="/path/to/your/data"
OUTPUT_DIR="./outputs/swinunetr_exp_$(date +%Y%m%d_%H%M%S)"

# Model parameters
SPATIAL_SIZE="128 128 128"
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
NUM_WORKERS=4
CACHE_RATE=0.1
VAL_SPLIT=0.2

# Hardware
DEVICE="cuda"
SEED=42

# =============================================================================
# DO NOT MODIFY BELOW THIS LINE (unless you know what you're doing)
# =============================================================================

echo "=========================================="
echo "SwinUNETR Multi-Agent Training"
echo "=========================================="
echo ""
echo "Configuration:"
echo "  Data Dir: $DATA_DIR"
echo "  Output Dir: $OUTPUT_DIR"
echo "  Spatial Size: $SPATIAL_SIZE"
echo "  Dropout Rate: $DROPOUT_RATE"
echo "  Max Epochs: $MAX_EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Agent Mode: $AGENT_MODE"
echo "  Agent Warmup: $AGENT_WARMUP epochs"
echo ""
echo "=========================================="
echo ""

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Run training
python train_swinunetr.py \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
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
    --val_split $VAL_SPLIT \
    --device $DEVICE \
    --seed $SEED

echo ""
echo "=========================================="
echo "Training completed!"
echo "Results saved to: $OUTPUT_DIR"
echo "=========================================="
