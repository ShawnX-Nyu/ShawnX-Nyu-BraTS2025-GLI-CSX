# NYU HPC Quick Reference - SwinUNETR Agent System

## 🚀 5-Minute HPC Setup

### 1. Upload to HPC
```bash
# On your local machine:
tar -czf swinunetr.tar.gz swinunetr_agent_system/
scp swinunetr.tar.gz netid@greene.hpc.nyu.edu:/scratch/$USER/

# On HPC:
cd /scratch/$USER
tar -xzf swinunetr.tar.gz
cd swinunetr_agent_system
```

### 2. Setup Environment (One Time)
```bash
module load anaconda3/2020.07
conda create -n swinunetr python=3.9 -y
conda activate swinunetr
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia -y
pip install monai nibabel scipy scikit-image tqdm
```

### 3. Test Everything
```bash
mkdir -p logs
sbatch quick_test_hpc.sh
# Wait ~5 minutes, check: tail -f logs/test_*.out
```

### 4. Submit Full Training
```bash
# Edit submit_hpc.sh first (email, paths)
sbatch submit_hpc.sh
```

---

## 📁 Required File Structure on HPC

```
/scratch/$USER/
├── BraTS2025-GLI-TrainingData/    ← Your data here
│   ├── BraTS-GLI-00000-000/
│   ├── BraTS-GLI-00001-000/
│   └── ...
├── swinunetr_agent_system/         ← This code
│   ├── submit_hpc.sh
│   ├── quick_test_hpc.sh
│   ├── train_swinunetr.py
│   ├── brats_dataloader.py
│   └── ...
└── swinunetr_outputs/              ← Results (auto-created)
```

---

## 🎯 Essential Commands

### Submit Jobs
```bash
sbatch submit_hpc.sh        # Full training
sbatch quick_test_hpc.sh    # Quick test
```

### Monitor Jobs
```bash
squeue -u $USER                    # Check status
tail -f logs/swinunetr_*.out      # Watch training
scancel JOB_ID                     # Cancel job
```

### Check Results
```bash
ls -lh /scratch/$USER/swinunetr_outputs/exp_*/
cat /scratch/$USER/swinunetr_outputs/exp_*/training_history.json
```

---

## 📝 Before First Submission

Edit `submit_hpc.sh`:
1. Line 10: Your email
   ```bash
   #SBATCH --mail-user=YOUR_EMAIL@nyu.edu
   ```

2. Lines 38-39: Data paths
   ```bash
   DATA_DIR="/scratch/$USER/BraTS2025-GLI-TrainingData"
   OUTPUT_DIR="/scratch/$USER/swinunetr_outputs/exp_${SLURM_JOB_ID}"
   ```

---

## ⚙️ Common Configurations

### Standard Training (24GB GPU)
```bash
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=64GB
BATCH_SIZE=2
SPATIAL_SIZE="128 128 128"
```

### Large GPU (48GB)
```bash
#SBATCH --gres=gpu:rtx8000:1
#SBATCH --mem=128GB
BATCH_SIZE=4
SPATIAL_SIZE="160 160 160"
```

### Memory-Limited
```bash
#SBATCH --gres=gpu:1
#SBATCH --mem=32GB
BATCH_SIZE=1
SPATIAL_SIZE="96 96 96"
```

---

## 🐛 Troubleshooting

| Problem | Solution |
|---------|----------|
| "Module not found" | `conda activate swinunetr` |
| "CUDA out of memory" | Reduce `BATCH_SIZE` or `SPATIAL_SIZE` |
| "Job pending" | Wait, or try different time |
| "Data not found" | Check `DATA_DIR` path |
| "Import error" | Reinstall: `pip install monai` |

---

## 📊 Expected Timeline

- **Test job**: ~5 minutes
- **1 epoch**: ~5-10 minutes
- **Full training (300 epochs)**: ~30-48 hours

---

## 💾 Output Files

After training completes:
```
/scratch/$USER/swinunetr_outputs/exp_123456/
├── checkpoint_best.pt         ← Use this!
├── checkpoint_latest.pt
├── training_history.json
├── config.json
└── agents/
    ├── weight_agent_state.pt
    └── small_lesion_agent_state.pt
```

---

## 📧 Email Notifications

You'll receive emails for:
- ✉️ Job starts
- ✉️ Job completes  
- ✉️ Job fails

Configure in `submit_hpc.sh` line 10.

---

## 🔍 Check Training Progress

```bash
# Method 1: Watch output
tail -f logs/swinunetr_*.out

# Method 2: Grep for metrics
grep "Dice Mean" logs/swinunetr_*.out | tail -20

# Method 3: Check history file
python -c "
import json
with open('/scratch/$USER/swinunetr_outputs/exp_*/training_history.json') as f:
    h = json.load(f)
print(f'Best: {h[\"best_metric\"]:.4f} at epoch {h[\"best_epoch\"]}')
"
```

---

## ⚡ Quick Test Before Full Run

Always run quick test first:
```bash
sbatch quick_test_hpc.sh
```

This tests:
1. ✓ Environment setup
2. ✓ All imports working
3. ✓ Data accessible
4. ✓ GPU available
5. ✓ 1 training epoch

Takes ~5 minutes, saves hours of debugging!

---

## 🎓 Support

- **HPC Issues**: hpc@nyu.edu
- **Documentation**: https://sites.google.com/nyu.edu/nyu-hpc
- **This Code**: Check README.md and HPC_SETUP.md

---

## ✅ Pre-Flight Checklist

Before submitting full job:
- [ ] Data in `/scratch/$USER/BraTS2025-GLI-TrainingData/`
- [ ] Environment created: `swinunetr`
- [ ] Email configured in `submit_hpc.sh`
- [ ] Paths updated in `submit_hpc.sh`
- [ ] `logs/` directory exists
- [ ] Test job completed: `sbatch quick_test_hpc.sh`
- [ ] Test passed ✓

Then: `sbatch submit_hpc.sh` 🚀

---

**Ready to go!** Start with the test job.
