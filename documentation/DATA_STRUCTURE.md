# BraTS 2025 Data Structure - Important Update

## ✅ Your Data Structure is Handled!

Your BraTS data is **pre-separated** into train/validation/test directories. The code has been **updated** to handle this structure automatically.

## 📁 Your Data Structure

```
/scratch/jx2011/BraTS2025-GLI-TrainingData/
├── pre_training/          # Pre-operative training data
│   ├── BraTS-GLI-00000-000/
│   │   ├── *-t1n.nii.gz
│   │   ├── *-t1c.nii.gz
│   │   ├── *-t2w.nii.gz
│   │   ├── *-t2f.nii.gz
│   │   └── *-seg.nii.gz
│   └── ...
├── pre_validation/        # Pre-operative validation data
│   └── ...
├── pre_testing/           # Pre-operative test data
│   └── ...
├── pre_result/            # (Results directory)
├── post_training/         # Post-operative training data
│   └── ...
├── post_validation/       # Post-operative validation data
│   └── ...
├── post_testing/          # Post-operative test data
│   └── ...
└── post_result/           # (Results directory)
```

## 🎯 How the Code Handles This

### Automatic Directory Detection
The updated `brats_dataloader.py` now:
1. ✅ Automatically finds `{task}_training` and `{task}_validation` directories
2. ✅ No manual train/val splitting needed
3. ✅ Supports both "pre" and "post" tasks
4. ✅ Validates data structure before training

### Task Selection
You can train on PRE or POST data:

```bash
# For PRE-operative training
python train_swinunetr.py --task pre ...

# For POST-operative training
python train_swinunetr.py --task post ...
```

## 🔧 Updated Configuration

### In `submit_hpc.sh`:
```bash
# Line 38-40:
DATA_DIR="/scratch/$USER/BraTS2025-GLI-TrainingData"
OUTPUT_DIR="/scratch/$USER/swinunetr_outputs/exp_${SLURM_JOB_ID}"
TASK="pre"  # Change to "post" for post-operative data
```

### In Training Command:
```bash
python train_swinunetr.py \
    --data_dir "/scratch/jx2011/BraTS2025-GLI-TrainingData" \
    --task "pre" \  # <-- NEW PARAMETER
    --output_dir "./outputs/exp1" \
    # ... other parameters
```

## 📊 What Changed

### Removed:
- ❌ `--val_split` parameter (no longer needed)
- ❌ Manual train/val splitting
- ❌ Random shuffling of data

### Added:
- ✅ `--task` parameter ("pre" or "post")
- ✅ Automatic directory detection
- ✅ Pre-separated data handling
- ✅ Data structure verification

## 🧪 Testing Your Data

Run this to verify your data structure:

```bash
# Test PRE data
python brats_dataloader.py /scratch/jx2011/BraTS2025-GLI-TrainingData pre

# Test POST data
python brats_dataloader.py /scratch/jx2011/BraTS2025-GLI-TrainingData post
```

Expected output:
```
Verifying BraTS data structure for PRE task...
  ✓ Found directory: pre_training
  ✓ Found directory: pre_validation
  ✓ Found XXX valid training cases
  ✓ Found YYY valid validation cases
  ✓ Data structure is valid
```

## 🚀 Training Examples

### Train on PRE-operative data:
```bash
sbatch submit_hpc.sh  # Default task is "pre"
```

### Train on POST-operative data:
Edit `submit_hpc.sh`:
```bash
TASK="post"  # Change line 40
```
Then submit:
```bash
sbatch submit_hpc.sh
```

### Train both tasks separately:
```bash
# PRE task
python train_swinunetr.py \
    --data_dir /scratch/jx2011/BraTS2025-GLI-TrainingData \
    --task pre \
    --output_dir ./outputs/pre_exp1 \
    # ... other parameters

# POST task
python train_swinunetr.py \
    --data_dir /scratch/jx2011/BraTS2025-GLI-TrainingData \
    --task post \
    --output_dir ./outputs/post_exp1 \
    # ... other parameters
```

## 📋 Directory Requirements

For the code to work, these directories **must exist**:
- `{DATA_DIR}/pre_training/` ✅ You have this
- `{DATA_DIR}/pre_validation/` ✅ You have this
- `{DATA_DIR}/post_training/` ✅ You have this
- `{DATA_DIR}/post_validation/` ✅ You have this

Testing directories are optional (not used during training).

## 🔍 Data Validation

The code will automatically:
1. Check if directories exist
2. Count cases in train/val
3. Verify file structure (4 modalities + segmentation)
4. Report any missing files

If validation fails, you'll see clear error messages indicating what's wrong.

## 💡 Benefits of Pre-Separated Data

Your data structure has advantages:
- ✅ **Reproducibility**: Everyone uses same train/val split
- ✅ **Fair comparison**: Consistent evaluation across experiments
- ✅ **No randomness**: No need to set split seeds
- ✅ **Official split**: Likely the official BraTS challenge split

## ⚠️ Important Notes

1. **No validation split parameter**: The `--val_split` parameter has been **removed** since data is already split

2. **Task selection**: Always specify `--task pre` or `--task post`

3. **Data paths**: Use the root directory (BraTS2025-GLI-TrainingData), not subdirectories

4. **Testing data**: `pre_testing` and `post_testing` are not used during training (they're for final evaluation)

## ✅ Quick Verification Checklist

Before training, verify:
- [ ] Data is at `/scratch/jx2011/BraTS2025-GLI-TrainingData/`
- [ ] Directories `pre_training` and `pre_validation` exist
- [ ] Cases have all 4 modalities + segmentation
- [ ] Run `python brats_dataloader.py /path/to/data pre`
- [ ] No errors in verification output

## 🎯 Summary

**What you need to know:**
1. Your data structure is **perfect** for the challenge
2. The code has been **updated** to handle it automatically
3. Use `--task pre` or `--task post` when training
4. No `--val_split` parameter needed
5. Everything else works the same way

**Ready to go!** 🚀

Just run `sbatch submit_hpc.sh` and training will start using your pre-separated data structure.
