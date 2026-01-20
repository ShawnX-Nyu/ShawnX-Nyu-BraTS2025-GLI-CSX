# NYU HPC Setup Guide - SwinUNETR Multi-Agent System

Complete guide for running on NYU Greene HPC cluster.

## 📋 Prerequisites

- NYU HPC account with Greene access
- Access to `/scratch/$USER` storage
- BraTS data uploaded to HPC

## 🚀 Quick Setup (5 steps)

### Step 1: Connect to NYU HPC

```bash
ssh YOUR_NETID@greene.hpc.nyu.edu
```

### Step 2: Copy Files to HPC

On your local machine:
```bash
# Create a tarball of all files
tar -czf swinunetr_agent.tar.gz swinunetr_agent_system/

# Copy to HPC
scp swinunetr_agent.tar.gz YOUR_NETID@greene.hpc.nyu.edu:/scratch/$USER/

# SSH to HPC and extract
ssh YOUR_NETID@greene.hpc.nyu.edu
cd /scratch/$USER
tar -xzf swinunetr_agent.tar.gz
cd swinunetr_agent_system
```

### Step 3: Create Conda Environment

```bash
# Load anaconda module
module load anaconda3/2020.07

# Create environment
conda create -n swinunetr python=3.9 -y
conda activate swinunetr

# Install PyTorch with CUDA 11.8
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

# Install other dependencies
pip install monai nibabel scipy scikit-image tqdm
```

### Step 4: Configure Job Script

Edit `submit_hpc.sh`:
```bash
# Change these lines:
#SBATCH --mail-user=YOUR_EMAIL@nyu.edu  # Your email

# And these paths:
DATA_DIR="/scratch/$USER/BraTS2025-GLI-TrainingData"
OUTPUT_DIR="/scratch/$USER/swinunetr_outputs/exp_${SLURM_JOB_ID}"
```

### Step 5: Submit Job

```bash
# Create logs directory
mkdir -p logs

# Submit job
sbatch submit_hpc.sh
```

## 📊 Monitoring Your Job

### Check Job Status
```bash
# View your jobs
squeue -u $USER

# Detailed job info
scontrol show job JOB_ID

# Cancel job if needed
scancel JOB_ID
```

### Monitor Training Output
```bash
# Watch output in real-time
tail -f logs/swinunetr_JOB_ID.out

# Check error log
tail -f logs/swinunetr_JOB_ID.err

# View GPU usage
ssh COMPUTE_NODE
nvidia-smi
```

### Check Progress
```bash
# See latest checkpoint
ls -lh /scratch/$USER/swinunetr_outputs/exp_JOB_ID/

# Quick metrics check
tail -100 logs/swinunetr_JOB_ID.out | grep "Dice Mean"
```

## 🔧 HPC-Specific Configurations

### For Different GPU Types

**RTX 8000 (48GB) - Maximum Performance**
```bash
#SBATCH --gres=gpu:rtx8000:1
#SBATCH --mem=128GB

# In submit_hpc.sh:
BATCH_SIZE=4
SPATIAL_SIZE="160 160 160"
NUM_WORKERS=16
```

**V100 (32GB) - Standard**
```bash
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=64GB

# In submit_hpc.sh:
BATCH_SIZE=2
SPATIAL_SIZE="128 128 128"
NUM_WORKERS=8
```

**A100 (40GB/80GB) - Best Performance**
```bash
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=128GB

# In submit_hpc.sh:
BATCH_SIZE=4
SPATIAL_SIZE="144 144 144"
NUM_WORKERS=16
```

### Memory-Constrained Settings

For smaller GPUs or limited memory:
```bash
# In submit_hpc.sh:
BATCH_SIZE=1
SPATIAL_SIZE="96 96 96"
CACHE_RATE=0.0  # Disable caching
USE_CHECKPOINT=true  # Enable gradient checkpointing
```

Add to Python command:
```bash
python train_swinunetr.py \
    ... \
    --use_checkpoint  # Add this flag
```

## 📁 Data Management on HPC

### Best Practices

1. **Use /scratch for data and outputs**
   ```bash
   /scratch/$USER/
   ├── BraTS2025-GLI-TrainingData/  # Your data
   ├── swinunetr_agent_system/       # Code
   └── swinunetr_outputs/            # Results
   ```

2. **Clean up /tmp after jobs**
   ```bash
   # Add to end of submit_hpc.sh:
   rm -rf /tmp/*${SLURM_JOB_ID}*
   ```

3. **Backup important results**
   ```bash
   # Copy to persistent storage
   cp -r /scratch/$USER/swinunetr_outputs/exp_12345 \
         /home/$USER/results/
   ```

### Data Loading Optimization

For faster data loading on HPC:
```bash
# In submit_hpc.sh:
NUM_WORKERS=8   # Match CPU cores
CACHE_RATE=0.1  # Cache 10% of frequently used data

# For large datasets, use persistent workers
# Add to train_swinunetr.py DataLoader:
persistent_workers=True
```

## 🎯 Job Arrays for Multiple Experiments

Run multiple configurations simultaneously:

```bash
# submit_array.sh
#!/bin/bash
#SBATCH --array=0-3
#SBATCH --job-name=swin_array
# ... other SLURM parameters

# Define configurations
AGENT_MODES=("all" "weight_only" "lesion_only" "none")
AGENT_MODE=${AGENT_MODES[$SLURM_ARRAY_TASK_ID]}

OUTPUT_DIR="/scratch/$USER/swinunetr_outputs/agent_${AGENT_MODE}_${SLURM_JOB_ID}"

# Run with specific configuration
python train_swinunetr.py \
    --agent_mode $AGENT_MODE \
    --output_dir "$OUTPUT_DIR" \
    # ... other parameters
```

Submit array job:
```bash
sbatch submit_array.sh
```

## 🐛 Troubleshooting on HPC

### Module Not Found
```bash
# Ensure modules are loaded
module list

# If missing, load:
module load anaconda3/2020.07
module load cuda/11.8.0
```

### CUDA Out of Memory
```bash
# Solution 1: Reduce batch size
BATCH_SIZE=1

# Solution 2: Reduce spatial size
SPATIAL_SIZE="96 96 96"

# Solution 3: Enable checkpointing
python train_swinunetr.py --use_checkpoint ...
```

### Job Killed (Out of Time)
```bash
# Request more time
#SBATCH --time=72:00:00

# Or reduce epochs
MAX_EPOCHS=100
```

### Slow Data Loading
```bash
# Increase workers
NUM_WORKERS=16

# Enable caching
CACHE_RATE=0.2

# Use persistent workers
persistent_workers=True
```

### Import Errors
```bash
# Verify conda environment
conda activate swinunetr
python -c "import torch; import monai; print('OK')"

# If missing packages:
pip install monai nibabel scipy
```

## 📊 Efficient Resource Usage

### Check Queue Wait Times
```bash
# See partition status
sinfo -p gpu

# Check your priority
sprio -u $USER
```

### Optimal Job Submission Times
- **Best**: Late evening, weekends
- **Busy**: Weekdays 9am-5pm
- **Tip**: Submit long jobs Friday evening

### Resource Requests
```bash
# Don't over-request (wastes credits):
#SBATCH --mem=64GB       # Not 256GB if you only need 64GB
#SBATCH --time=48:00:00  # Not 96:00:00 if 48h is enough

# Request exactly what you need
```

## 🔐 Data Security

```bash
# Set proper permissions
chmod 700 /scratch/$USER/BraTS2025-GLI-TrainingData

# For outputs
chmod 755 /scratch/$USER/swinunetr_outputs
```

## 💾 Checkpoint Management

### Automatic Checkpoint Saving
Already configured in `train_swinunetr.py`:
- Saves every 10 epochs
- Keeps best model
- Includes agent states

### Manual Checkpoint Resume
```bash
# Modify train_swinunetr.py to add resume capability
python train_swinunetr.py \
    --resume /path/to/checkpoint_latest.pt \
    # ... other parameters
```

## 📧 Email Notifications

Configure in submit_hpc.sh:
```bash
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=YOUR_EMAIL@nyu.edu
```

Types:
- `BEGIN`: Job starts
- `END`: Job completes
- `FAIL`: Job fails
- `ALL`: All events

## 🚨 Emergency Job Management

### Job Won't Start
```bash
# Check reason
squeue -u $USER -o "%.18i %.9P %.8j %.8u %.2t %.10M %.6D %.20R"

# Common reasons:
# - QOSMaxJobsPerUserLimit: Too many jobs, wait for some to finish
# - Resources: Requested resources unavailable
# - Priority: Lower priority, will start eventually
```

### Cancel All Your Jobs
```bash
scancel -u $USER
```

### Interactive Session for Testing
```bash
srun --pty --gres=gpu:1 --mem=32GB --time=2:00:00 /bin/bash
module load anaconda3/2020.07
conda activate swinunetr
python test_components.py
```

## 📈 Performance Monitoring

### Create Monitoring Script
```bash
# monitor_training.sh
#!/bin/bash
JOB_ID=$1
while true; do
    clear
    echo "=== Job $JOB_ID Status ==="
    squeue -j $JOB_ID
    echo ""
    echo "=== Latest Metrics ==="
    tail -50 logs/swinunetr_${JOB_ID}.out | grep -E "Epoch|Dice|Loss"
    sleep 60
done
```

Usage:
```bash
bash monitor_training.sh JOB_ID
```

## 🎓 NYU HPC Resources

- **Documentation**: https://sites.google.com/nyu.edu/nyu-hpc
- **Office Hours**: Check HPC website
- **Support**: hpc@nyu.edu
- **Status Page**: Check cluster status

## ✅ Pre-Submission Checklist

Before submitting your job:
- [ ] Conda environment created and tested
- [ ] Data accessible in /scratch/$USER
- [ ] Email address configured in submit_hpc.sh
- [ ] Paths updated in submit_hpc.sh
- [ ] logs/ directory created
- [ ] Tested with `python test_components.py`
- [ ] Estimated job will finish in requested time
- [ ] Requested resources appropriate for task

## 🎯 Recommended Workflow

1. **Interactive Testing** (30 min)
   ```bash
   srun --pty --gres=gpu:1 --time=1:00:00 /bin/bash
   python test_components.py
   # Test with 1-2 epochs
   ```

2. **Short Test Job** (2 hours)
   ```bash
   # Modify submit_hpc.sh:
   MAX_EPOCHS=10
   sbatch submit_hpc.sh
   ```

3. **Full Training** (48 hours)
   ```bash
   # Restore full settings:
   MAX_EPOCHS=300
   sbatch submit_hpc.sh
   ```

## 📝 Example Session

```bash
# 1. Login
ssh netid@greene.hpc.nyu.edu

# 2. Setup
cd /scratch/$USER/swinunetr_agent_system
module load anaconda3/2020.07
conda activate swinunetr

# 3. Test
python test_components.py

# 4. Submit
sbatch submit_hpc.sh

# 5. Monitor
watch -n 60 'squeue -u $USER'
tail -f logs/swinunetr_*.out

# 6. Check results
ls -lh /scratch/$USER/swinunetr_outputs/exp_*/
```

---

**Ready to run on NYU HPC!** 🚀

For questions: hpc@nyu.edu or check HPC documentation.
