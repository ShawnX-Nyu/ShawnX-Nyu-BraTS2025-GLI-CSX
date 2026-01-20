import sys
sys.path.insert(0, '/scratch/jx2011/swinunetr_agent_system')
import torch
import nibabel as nib
from pathlib import Path

# Load one raw label file
data_dir = Path("/scratch/jx2011/BraTS2025-GLI-TrainingData/pre_training")
case = list(data_dir.iterdir())[0]
label_file = case / f"{case.name}-seg.nii.gz"

print(f"Loading: {label_file}")
label_nii = nib.load(str(label_file))
label_data = label_nii.get_fdata()

print(f"\nRaw label shape: {label_data.shape}")
print(f"Unique values: {sorted(set(label_data.flatten().astype(int)))}")

# Now test with MONAI
from monai.transforms import LoadImaged, EnsureChannelFirstd, Compose

transforms = Compose([
    LoadImaged(keys=["label"]),
    EnsureChannelFirstd(keys=["label"]),
])

data_dict = {"label": str(label_file)}
result = transforms(data_dict)

print(f"\nAfter LoadImaged + EnsureChannelFirstd:")
print(f"Label shape: {result['label'].shape}")
print(f"Label type: {type(result['label'])}")
print(f"Unique values: {torch.unique(result['label'])}")

# The issue: labels should be (1, D, H, W) but might be (D, H, W) or (0, D, H, W)
