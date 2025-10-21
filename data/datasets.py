"""
Dataset Loaders for Medical Image Segmentation
Supports DDTI, TN3K, and TG3K datasets
"""

import os
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2


class MedicalSegmentationDataset(Dataset):
    """
    Generic Medical Image Segmentation Dataset
    
    Supports datasets with following structure:
    dataset_root/
        images/
            img1.png
            img2.png
            ...
        masks/
            img1.png
            img2.png
            ...
    
    Args:
        image_dir (str): Directory containing images
        mask_dir (str): Directory containing masks
        transform (albumentations.Compose): Data augmentation pipeline
        img_size (tuple): Target image size (H, W)
    """
    def __init__(self, image_dir, mask_dir, transform=None, img_size=(256, 256)):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.img_size = img_size
        
        # Get list of image files
        self.image_files = sorted([f for f in os.listdir(image_dir) 
                                  if f.endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load image and mask
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)
        
        # Read image and mask
        image = np.array(Image.open(img_path).convert('RGB'))
        mask = np.array(Image.open(mask_path).convert('L'))
        
        # Normalize mask to 0 and 1
        mask = (mask > 127).astype(np.float32)
        
        # Apply transforms
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        return image, mask.unsqueeze(0)  # Add channel dimension to mask


class DDTIDataset(MedicalSegmentationDataset):
    """
    DDTI Dataset Loader
    Dental Dataset for Tooth Instance segmentation
    """
    def __init__(self, root_dir, split='train', img_size=(256, 256)):
        """
        Args:
            root_dir (str): Root directory of DDTI dataset
            split (str): 'train', 'val', or 'test'
            img_size (tuple): Target image size
        """
        image_dir = os.path.join(root_dir, split, 'images')
        mask_dir = os.path.join(root_dir, split, 'masks')
        
        transform = get_train_transforms(img_size) if split == 'train' else get_val_transforms(img_size)
        
        super().__init__(image_dir, mask_dir, transform, img_size)


class TN3KDataset(MedicalSegmentationDataset):
    """
    TN3K Dataset Loader
    Thyroid Nodule segmentation dataset (3000 images)
    """
    def __init__(self, root_dir, split='train', img_size=(256, 256)):
        """
        Args:
            root_dir (str): Root directory of TN3K dataset
            split (str): 'train', 'val', or 'test'
            img_size (tuple): Target image size
        """
        image_dir = os.path.join(root_dir, split, 'images')
        mask_dir = os.path.join(root_dir, split, 'masks')
        
        transform = get_train_transforms(img_size) if split == 'train' else get_val_transforms(img_size)
        
        super().__init__(image_dir, mask_dir, transform, img_size)


class TG3KDataset(MedicalSegmentationDataset):
    """
    TG3K Dataset Loader
    Thyroid Gland segmentation dataset (3000 images)
    """
    def __init__(self, root_dir, split='train', img_size=(256, 256)):
        """
        Args:
            root_dir (str): Root directory of TG3K dataset
            split (str): 'train', 'val', or 'test'
            img_size (tuple): Target image size
        """
        image_dir = os.path.join(root_dir, split, 'images')
        mask_dir = os.path.join(root_dir, split, 'masks')
        
        transform = get_train_transforms(img_size) if split == 'train' else get_val_transforms(img_size)
        
        super().__init__(image_dir, mask_dir, transform, img_size)


def get_train_transforms(img_size=(256, 256)):
    """
    Data augmentation pipeline for training
    
    Args:
        img_size (tuple): Target image size (H, W)
        
    Returns:
        albumentations.Compose: Augmentation pipeline
    """
    return A.Compose([
        A.Resize(height=img_size[0], width=img_size[1]),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.3),
        A.GridDistortion(p=0.3),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])


def get_val_transforms(img_size=(256, 256)):
    """
    Data augmentation pipeline for validation/testing
    
    Args:
        img_size (tuple): Target image size (H, W)
        
    Returns:
        albumentations.Compose: Augmentation pipeline
    """
    return A.Compose([
        A.Resize(height=img_size[0], width=img_size[1]),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])


def create_dataloader(dataset_name, root_dir, split='train', batch_size=8, 
                     num_workers=4, img_size=(256, 256), shuffle=True):
    """
    Create dataloader for specified dataset
    
    Args:
        dataset_name (str): 'DDTI', 'TN3K', or 'TG3K'
        root_dir (str): Root directory of dataset
        split (str): 'train', 'val', or 'test'
        batch_size (int): Batch size
        num_workers (int): Number of workers for data loading
        img_size (tuple): Target image size
        shuffle (bool): Whether to shuffle the data
        
    Returns:
        torch.utils.data.DataLoader: DataLoader instance
    """
    # Select dataset class
    dataset_classes = {
        'DDTI': DDTIDataset,
        'TN3K': TN3KDataset,
        'TG3K': TG3KDataset,
    }
    
    if dataset_name not in dataset_classes:
        raise ValueError(f"Unknown dataset: {dataset_name}. Choose from {list(dataset_classes.keys())}")
    
    # Create dataset
    dataset = dataset_classes[dataset_name](root_dir, split, img_size)
    
    # Create dataloader
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == 'train')
    )
    
    return dataloader


# Example usage
if __name__ == '__main__':
    # Example: Create DDTI dataloader
    train_loader = create_dataloader(
        dataset_name='DDTI',
        root_dir='./data/DDTI',
        split='train',
        batch_size=8,
        img_size=(256, 256)
    )
    
    print(f"Number of batches: {len(train_loader)}")
    
    # Test loading one batch
    for images, masks in train_loader:
        print(f"Image batch shape: {images.shape}")
        print(f"Mask batch shape: {masks.shape}")
        break
