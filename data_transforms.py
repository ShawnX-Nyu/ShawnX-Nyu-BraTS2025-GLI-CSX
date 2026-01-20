# data_transforms.py - Data augmentation and preprocessing transforms
"""
Comprehensive data transforms for 3D medical image segmentation.
Includes data augmentation, preprocessing, and post-processing transforms.
"""

from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    ScaleIntensityRanged,
    CropForegroundd,
    RandSpatialCropd,
    RandFlipd,
    RandRotate90d,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandAffined,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandAdjustContrastd,
    EnsureTyped,
    Activations,
    AsDiscrete,
    ToTensord,
    MapTransform,
)
import numpy as np
import torch
from typing import Dict, List, Tuple, Optional


class PrintShapesd(MapTransform):
    """Debug transform to print shapes of tensors."""
    
    def __init__(self, keys: List[str], label: str = ""):
        super().__init__(keys)
        self.label = label
    
    def __call__(self, data):
        for key in self.keys:
            if key in data:
                print(f"{self.label} {key}: {data[key].shape}")
        return data


def get_train_transforms(
    spatial_size: Tuple[int, int, int] = (128, 128, 128),
    pixdim: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    a_min: float = -175.0,
    a_max: float = 250.0,
    b_min: float = 0.0,
    b_max: float = 1.0,
    clip: bool = True,
    num_samples: int = 4,
    pos_sample_rate: float = 0.5,
    enable_augmentation: bool = True,
) -> Compose:
    """
    Get training transforms with data augmentation.
    
    Args:
        spatial_size: Target spatial size (D, H, W)
        pixdim: Target pixel spacing (D, H, W)
        a_min: Minimum value for intensity scaling
        a_max: Maximum value for intensity scaling
        b_min: Minimum value after scaling
        b_max: Maximum value after scaling
        clip: Whether to clip values outside [a_min, a_max]
        num_samples: Number of samples per image for random cropping
        pos_sample_rate: Ratio of samples centered on foreground
        enable_augmentation: Whether to enable data augmentation
        
    Returns:
        Composed training transforms
    """
    
    # Base preprocessing transforms
    base_transforms = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(
            keys=["image", "label"],
            pixdim=pixdim,
            mode=("bilinear", "nearest"),
        ),
        ScaleIntensityRanged(
            keys=["image"],
            a_min=a_min,
            a_max=a_max,
            b_min=b_min,
            b_max=b_max,
            clip=clip,
        ),
        CropForegroundd(keys=["image", "label"], source_key="image"),
        RandSpatialCropd(
            keys=["image", "label"],
            roi_size=spatial_size,
            random_size=False,
        ),
    ]
    
    # Data augmentation transforms
    augmentation_transforms = []
    if enable_augmentation:
        augmentation_transforms = [
            # Spatial augmentations
            RandFlipd(
                keys=["image", "label"],
                spatial_axis=[0],
                prob=0.10,
            ),
            RandFlipd(
                keys=["image", "label"],
                spatial_axis=[1],
                prob=0.10,
            ),
            RandFlipd(
                keys=["image", "label"],
                spatial_axis=[2],
                prob=0.10,
            ),
            RandRotate90d(
                keys=["image", "label"],
                prob=0.10,
                max_k=3,
            ),
            RandAffined(
                keys=["image", "label"],
                prob=0.2,
                rotate_range=(0.1, 0.1, 0.1),  # Small rotation in radians
                scale_range=(0.1, 0.1, 0.1),    # 10% scale change
                mode=("bilinear", "nearest"),
                padding_mode="border",
            ),
            
            # Intensity augmentations (only for image)
            RandScaleIntensityd(
                keys=["image"],
                factors=0.1,  # ±10% intensity scaling
                prob=0.15,
            ),
            RandShiftIntensityd(
                keys=["image"],
                offsets=0.1,  # ±10% intensity shift
                prob=0.15,
            ),
            RandGaussianNoised(
                keys=["image"],
                prob=0.15,
                mean=0.0,
                std=0.01,
            ),
            RandGaussianSmoothd(
                keys=["image"],
                sigma_x=(0.5, 1.0),
                sigma_y=(0.5, 1.0),
                sigma_z=(0.5, 1.0),
                prob=0.15,
            ),
            RandAdjustContrastd(
                keys=["image"],
                prob=0.15,
                gamma=(0.8, 1.2),
            ),
        ]
    
    # Final transforms
    final_transforms = [
        EnsureTyped(keys=["image", "label"]),
    ]
    
    # Combine all transforms
    all_transforms = base_transforms + augmentation_transforms + final_transforms
    
    return Compose(all_transforms)


def get_val_transforms(
    spatial_size: Tuple[int, int, int] = (128, 128, 128),
    pixdim: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    a_min: float = -175.0,
    a_max: float = 250.0,
    b_min: float = 0.0,
    b_max: float = 1.0,
    clip: bool = True,
) -> Compose:
    """
    Get validation transforms (no augmentation).
    
    Args:
        spatial_size: Target spatial size (D, H, W)
        pixdim: Target pixel spacing (D, H, W)
        a_min: Minimum value for intensity scaling
        a_max: Maximum value for intensity scaling
        b_min: Minimum value after scaling
        b_max: Maximum value after scaling
        clip: Whether to clip values outside [a_min, a_max]
        
    Returns:
        Composed validation transforms
    """
    
    transforms = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(
            keys=["image", "label"],
            pixdim=pixdim,
            mode=("bilinear", "nearest"),
        ),
        ScaleIntensityRanged(
            keys=["image"],
            a_min=a_min,
            a_max=a_max,
            b_min=b_min,
            b_max=b_max,
            clip=clip,
        ),
        CropForegroundd(keys=["image", "label"], source_key="image"),
        EnsureTyped(keys=["image", "label"]),
    ]
    
    return Compose(transforms)


def get_inference_transforms(
    pixdim: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    a_min: float = -175.0,
    a_max: float = 250.0,
    b_min: float = 0.0,
    b_max: float = 1.0,
    clip: bool = True,
) -> Compose:
    """
    Get inference transforms (no cropping or augmentation).
    
    Args:
        pixdim: Target pixel spacing (D, H, W)
        a_min: Minimum value for intensity scaling
        a_max: Maximum value for intensity scaling
        b_min: Minimum value after scaling
        b_max: Maximum value after scaling
        clip: Whether to clip values outside [a_min, a_max]
        
    Returns:
        Composed inference transforms
    """
    
    transforms = [
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(
            keys=["image"],
            pixdim=pixdim,
            mode="bilinear",
        ),
        ScaleIntensityRanged(
            keys=["image"],
            a_min=a_min,
            a_max=a_max,
            b_min=b_min,
            b_max=b_max,
            clip=clip,
        ),
        EnsureTyped(keys=["image"]),
    ]
    
    return Compose(transforms)


def get_post_transforms(
    num_classes: int = 4,
    threshold: float = 0.5,
) -> Compose:
    """
    Get post-processing transforms for predictions.
    
    Args:
        num_classes: Number of segmentation classes
        threshold: Threshold for binary classification
        
    Returns:
        Composed post-processing transforms
    """
    
    transforms = [
        EnsureTyped(keys="pred"),
        Activations(sigmoid=True),
        AsDiscrete(threshold=threshold),
    ]
    
    return Compose(transforms)


class TransformConfig:
    """Configuration class for transforms."""
    
    def __init__(
        self,
        spatial_size: Tuple[int, int, int] = (128, 128, 128),
        pixdim: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        a_min: float = -175.0,
        a_max: float = 250.0,
        b_min: float = 0.0,
        b_max: float = 1.0,
        clip: bool = True,
        num_samples: int = 4,
        pos_sample_rate: float = 0.5,
        enable_augmentation: bool = True,
    ):
        self.spatial_size = spatial_size
        self.pixdim = pixdim
        self.a_min = a_min
        self.a_max = a_max
        self.b_min = b_min
        self.b_max = b_max
        self.clip = clip
        self.num_samples = num_samples
        self.pos_sample_rate = pos_sample_rate
        self.enable_augmentation = enable_augmentation
    
    def get_train_transforms(self) -> Compose:
        """Get training transforms with current configuration."""
        return get_train_transforms(
            spatial_size=self.spatial_size,
            pixdim=self.pixdim,
            a_min=self.a_min,
            a_max=self.a_max,
            b_min=self.b_min,
            b_max=self.b_max,
            clip=self.clip,
            num_samples=self.num_samples,
            pos_sample_rate=self.pos_sample_rate,
            enable_augmentation=self.enable_augmentation,
        )
    
    def get_val_transforms(self) -> Compose:
        """Get validation transforms with current configuration."""
        return get_val_transforms(
            spatial_size=self.spatial_size,
            pixdim=self.pixdim,
            a_min=self.a_min,
            a_max=self.a_max,
            b_min=self.b_min,
            b_max=self.b_max,
            clip=self.clip,
        )
    
    def to_dict(self) -> Dict:
        """Convert configuration to dictionary."""
        return {
            'spatial_size': self.spatial_size,
            'pixdim': self.pixdim,
            'a_min': self.a_min,
            'a_max': self.a_max,
            'b_min': self.b_min,
            'b_max': self.b_max,
            'clip': self.clip,
            'num_samples': self.num_samples,
            'pos_sample_rate': self.pos_sample_rate,
            'enable_augmentation': self.enable_augmentation,
        }


if __name__ == "__main__":
    # Test transforms
    print("Testing transforms creation...")
    
    config = TransformConfig(
        spatial_size=(128, 128, 128),
        enable_augmentation=True,
    )
    
    train_transforms = config.get_train_transforms()
    val_transforms = config.get_val_transforms()
    
    print(f"Train transforms: {len(train_transforms.transforms)} steps")
    print(f"Validation transforms: {len(val_transforms.transforms)} steps")
    print("\nTransform configuration:")
    for key, value in config.to_dict().items():
        print(f"  {key}: {value}")
    
    print("\nTransforms created successfully!")
