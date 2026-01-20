#!/bin/bash
#SBATCH --job-name=swin_test
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=1:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=rtx8000
#SBATCH --output=logs/test_%j.out
#SBATCH --error=logs/test_%j.err

# =============================================================================
# Quick Test Job for NYU HPC - SwinUNETR Agent System
# Run this first to verify everything works before full training
# =============================================================================

echo "=========================================="
echo "Quick Test Job"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "=========================================="

# Load modules
module purge
module load anaconda3/2020.07
module load cuda/11.8.0
module load cudnn/8.6.0.163-cuda11

# Activate environment
source activate swinunetr

# Test 1: Check Python environment
echo ""
echo "[1/5] Testing Python environment..."
python -c "
import torch
import monai
print(f'  ✓ PyTorch {torch.__version__}')
print(f'  ✓ CUDA Available: {torch.cuda.is_available()}')
print(f'  ✓ MONAI {monai.__version__}')
"

# Test 2: Run component tests
echo ""
echo "[2/5] Running component tests..."
python test_components.py

# Test 3: Verify data
echo ""
echo "[3/5] Verifying BraTS data..."
DATA_DIR="/scratch/$USER/BraTS2025-GLI-TrainingData"
TASK="pre"  # Change to "post" if needed
python brats_dataloader.py "$DATA_DIR" "$TASK"

# Test 4: Quick training test (1 epoch)
echo ""
echo "[4/5] Quick training test (1 epoch)..."
python train_swinunetr.py \
    --data_dir "$DATA_DIR" \
    --output_dir "/scratch/$USER/swinunetr_outputs/test_${SLURM_JOB_ID}" \
    --task "$TASK" \
    --spatial_size 96 96 96 \
    --in_channels 4 \
    --out_channels 4 \
    --dropout_rate 0.2 \
    --max_epochs 1 \
    --batch_size 1 \
    --learning_rate 1e-4 \
    --agent_mode none \
    --num_workers 4 \
    --cache_rate 0.0 \
    --device cuda \
    --seed 42

# Test 5: GPU info
echo ""
echo "[5/5] GPU Information:"
nvidia-smi

echo ""
echo "=========================================="
echo "Test completed successfully!"
echo "Ready to submit full training job."
echo "=========================================="
