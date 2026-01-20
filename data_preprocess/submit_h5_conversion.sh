#!/bin/bash
#SBATCH --job-name=brats_h5_convert
#SBATCH --output=/scratch/%u/logs/h5_convert_%j.out
#SBATCH --error=/scratch/%u/logs/h5_convert_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=rtx8000

echo "=========================================="
echo "BraTS to H5 Conversion"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Started: $(date)"
echo "=========================================="

# Method 1: Direct execution with full path to python
PYTHON_EXEC="/scratch/jx2011/conda_envs/swinunetr/bin/python"

# Verify python exists
if [ ! -f "$PYTHON_EXEC" ]; then
    echo "ERROR: Python not found at $PYTHON_EXEC"
    exit 1
fi

echo ""
echo "Using Python: $PYTHON_EXEC"
$PYTHON_EXEC --version

# Set paths
INPUT_DIR="/scratch/jx2011/BraTS2025-GLI-TrainingData"
OUTPUT_DIR="/scratch/jx2011/BraTS2025-H5"
LOG_DIR="/scratch/jx2011/logs"
SCRIPT_DIR="/scratch/jx2011/swinunetr_agent_system/data_preprocess"

# Create directories
mkdir -p "$OUTPUT_DIR"
mkdir -p "$LOG_DIR"

# Configuration
TASK="pre"
NUM_WORKERS=8

echo ""
echo "Configuration:"
echo "  Input: $INPUT_DIR"
echo "  Output: $OUTPUT_DIR"
echo "  Task: $TASK"
echo "  Workers: $NUM_WORKERS"
echo "  Script: $SCRIPT_DIR/convert_brats_to_h5.py"
echo ""

# Test imports before running
echo "Testing required imports..."
$PYTHON_EXEC -c "
import sys
print(f'Python: {sys.executable}')
try:
    import nibabel
    print(f'  nibabel: OK ({nibabel.__version__})')
except ImportError as e:
    print(f'  nibabel: FAILED - {e}')
    sys.exit(1)
    
try:
    import h5py
    print(f'  h5py: OK ({h5py.__version__})')
except ImportError as e:
    print(f'  h5py: FAILED - {e}')
    sys.exit(1)
    
try:
    import numpy
    print(f'  numpy: OK ({numpy.__version__})')
except ImportError as e:
    print(f'  numpy: FAILED - {e}')
    sys.exit(1)
    
try:
    import tqdm
    print('  tqdm: OK')
except ImportError as e:
    print(f'  tqdm: FAILED - {e}')
    sys.exit(1)

print('All imports successful!')
"

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to import required packages"
    exit 1
fi

# Change to script directory
cd "$SCRIPT_DIR"

# Run conversion using full path to python
echo ""
echo "Starting conversion..."
$PYTHON_EXEC convert_brats_to_h5.py \
    --input_dir "$INPUT_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --task "$TASK" \
    --splits training validation \
    --num_workers "$NUM_WORKERS" \
    --verify

# Check exit status
EXIT_CODE=$?

echo ""
echo "=========================================="
echo "Conversion completed at: $(date)"
echo "Exit code: $EXIT_CODE"

if [ $EXIT_CODE -eq 0 ]; then
    echo "SUCCESS: All files converted"
    
    # Calculate statistics
    echo ""
    echo "Output statistics:"
    echo "  Total H5 files: $(find $OUTPUT_DIR -name "*.h5" 2>/dev/null | wc -l)"
    echo "  Total size: $(du -sh $OUTPUT_DIR 2>/dev/null | cut -f1)"
    
else
    echo "FAILED: Check error log for details"
fi

echo "=========================================="