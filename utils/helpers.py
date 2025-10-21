"""
Utility functions for visualization and general helpers
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2


def visualize_batch(images, masks, predictions, num_samples=4, save_path=None):
    """
    Visualize a batch of images, masks, and predictions
    
    Args:
        images (torch.Tensor): Input images [B, 3, H, W]
        masks (torch.Tensor): Ground truth masks [B, 1, H, W]
        predictions (torch.Tensor): Predicted masks [B, 1, H, W]
        num_samples (int): Number of samples to visualize
        save_path (str): Path to save the visualization
    """
    num_samples = min(num_samples, images.size(0))
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    # Denormalize images
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    
    for i in range(num_samples):
        # Denormalize image
        img = images[i].cpu() * std + mean
        img = torch.clamp(img, 0, 1)
        img = img.permute(1, 2, 0).numpy()
        
        # Get mask and prediction
        mask = masks[i, 0].cpu().numpy()
        pred = torch.sigmoid(predictions[i, 0]).cpu().numpy()
        pred_binary = (pred > 0.5).astype(np.float32)
        
        # Plot
        axes[i, 0].imshow(img)
        axes[i, 0].set_title('Input Image')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(mask, cmap='gray')
        axes[i, 1].set_title('Ground Truth')
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(pred_binary, cmap='gray')
        axes[i, 2].set_title('Prediction')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def create_overlay(image, mask, alpha=0.5, color=(0, 255, 0)):
    """
    Create an overlay of mask on image
    
    Args:
        image (np.ndarray): RGB image [H, W, 3]
        mask (np.ndarray): Binary mask [H, W]
        alpha (float): Transparency of overlay
        color (tuple): RGB color for mask
        
    Returns:
        np.ndarray: Overlayed image
    """
    overlay = image.copy()
    mask_bool = mask > 127
    
    # Apply color to mask regions
    for c in range(3):
        overlay[:, :, c] = np.where(
            mask_bool,
            overlay[:, :, c] * (1 - alpha) + color[c] * alpha,
            overlay[:, :, c]
        )
    
    return overlay.astype(np.uint8)


def save_checkpoint_summary(checkpoint_path, output_path='checkpoint_summary.txt'):
    """
    Save a summary of checkpoint information
    
    Args:
        checkpoint_path (str): Path to checkpoint file
        output_path (str): Path to save summary
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    with open(output_path, 'w') as f:
        f.write("="*50 + "\n")
        f.write("Checkpoint Summary\n")
        f.write("="*50 + "\n\n")
        
        f.write(f"Checkpoint Path: {checkpoint_path}\n\n")
        
        if 'epoch' in checkpoint:
            f.write(f"Epoch: {checkpoint['epoch']}\n\n")
        
        if 'metrics' in checkpoint:
            f.write("Metrics:\n")
            for key, value in checkpoint['metrics'].items():
                f.write(f"  {key}: {value:.4f}\n")
            f.write("\n")
        
        if 'config' in checkpoint:
            f.write("Configuration:\n")
            config = checkpoint['config']
            f.write(f"  Dataset: {config.data.dataset_name}\n")
            f.write(f"  Image Size: {config.data.img_size}\n")
            f.write(f"  Batch Size: {config.data.batch_size}\n")
            f.write(f"  Loss Function: {config.training.loss_function}\n")
            f.write(f"  Optimizer: {config.training.optimizer}\n")
            f.write(f"  Learning Rate: {config.training.learning_rate}\n")
        
        f.write("\n" + "="*50 + "\n")
    
    print(f"Checkpoint summary saved to: {output_path}")


def count_parameters(model):
    """
    Count the number of trainable parameters in a model
    
    Args:
        model (nn.Module): PyTorch model
        
    Returns:
        tuple: (total_params, trainable_params)
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return total_params, trainable_params


def print_model_summary(model):
    """
    Print a summary of the model architecture
    
    Args:
        model (nn.Module): PyTorch model
    """
    total_params, trainable_params = count_parameters(model)
    
    print("\n" + "="*50)
    print("Model Summary")
    print("="*50)
    print(f"Total Parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"Trainable Parameters: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
    print("="*50 + "\n")


def ensure_dir(directory):
    """
    Ensure directory exists, create if it doesn't
    
    Args:
        directory (str): Directory path
    """
    if not os.path.exists(directory):
        os.makedirs(directory)


def get_lr(optimizer):
    """
    Get current learning rate from optimizer
    
    Args:
        optimizer (torch.optim.Optimizer): PyTorch optimizer
        
    Returns:
        float: Current learning rate
    """
    for param_group in optimizer.param_groups:
        return param_group['lr']


class AverageMeter:
    """
    Computes and stores the average and current value
    """
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def format_time(seconds):
    """
    Format time in seconds to readable string
    
    Args:
        seconds (float): Time in seconds
        
    Returns:
        str: Formatted time string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"
