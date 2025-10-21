"""
Evaluation Metrics for Medical Image Segmentation
"""

import torch
import numpy as np
from sklearn.metrics import confusion_matrix


class SegmentationMetrics:
    """
    Calculate various segmentation metrics
    """
    def __init__(self, threshold=0.5):
        """
        Args:
            threshold (float): Threshold for binary predictions
        """
        self.threshold = threshold
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.tp = 0
        self.fp = 0
        self.tn = 0
        self.fn = 0
        self.dice_scores = []
        self.iou_scores = []
    
    def update(self, pred, target):
        """
        Update metrics with new batch
        
        Args:
            pred (torch.Tensor): Predictions [B, 1, H, W]
            target (torch.Tensor): Ground truth [B, 1, H, W]
        """
        # Convert to binary predictions
        pred = torch.sigmoid(pred)
        pred_binary = (pred > self.threshold).float()
        
        # Flatten tensors
        pred_flat = pred_binary.view(-1).cpu().numpy()
        target_flat = target.view(-1).cpu().numpy()
        
        # Update confusion matrix components
        self.tp += np.sum((pred_flat == 1) & (target_flat == 1))
        self.fp += np.sum((pred_flat == 1) & (target_flat == 0))
        self.tn += np.sum((pred_flat == 0) & (target_flat == 0))
        self.fn += np.sum((pred_flat == 0) & (target_flat == 1))
        
        # Calculate per-image metrics
        batch_size = pred.size(0)
        for i in range(batch_size):
            pred_i = pred_binary[i].view(-1)
            target_i = target[i].view(-1)
            
            # Dice score
            intersection = (pred_i * target_i).sum()
            dice = (2. * intersection) / (pred_i.sum() + target_i.sum() + 1e-8)
            self.dice_scores.append(dice.item())
            
            # IoU score
            union = pred_i.sum() + target_i.sum() - intersection
            iou = intersection / (union + 1e-8)
            self.iou_scores.append(iou.item())
    
    def get_metrics(self):
        """
        Calculate and return all metrics
        
        Returns:
            dict: Dictionary containing all metrics
        """
        # Pixel-wise metrics
        accuracy = (self.tp + self.tn) / (self.tp + self.fp + self.tn + self.fn + 1e-8)
        precision = self.tp / (self.tp + self.fp + 1e-8)
        recall = self.tp / (self.tp + self.fn + 1e-8)
        specificity = self.tn / (self.tn + self.fp + 1e-8)
        f1_score = 2 * precision * recall / (precision + recall + 1e-8)
        
        # Image-wise metrics
        mean_dice = np.mean(self.dice_scores) if self.dice_scores else 0.0
        mean_iou = np.mean(self.iou_scores) if self.iou_scores else 0.0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'specificity': specificity,
            'f1_score': f1_score,
            'dice': mean_dice,
            'iou': mean_iou,
        }
    
    def print_metrics(self):
        """Print all metrics in a formatted way"""
        metrics = self.get_metrics()
        print("\n" + "="*50)
        print("Segmentation Metrics")
        print("="*50)
        for key, value in metrics.items():
            print(f"{key.capitalize():15s}: {value:.4f}")
        print("="*50 + "\n")


def calculate_dice_coefficient(pred, target, smooth=1.0):
    """
    Calculate Dice coefficient
    
    Args:
        pred (torch.Tensor): Predictions [B, 1, H, W]
        target (torch.Tensor): Ground truth [B, 1, H, W]
        smooth (float): Smoothing factor
        
    Returns:
        float: Dice coefficient
    """
    pred = torch.sigmoid(pred)
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    
    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    
    return dice.item()


def calculate_iou(pred, target, smooth=1.0):
    """
    Calculate IoU (Intersection over Union)
    
    Args:
        pred (torch.Tensor): Predictions [B, 1, H, W]
        target (torch.Tensor): Ground truth [B, 1, H, W]
        smooth (float): Smoothing factor
        
    Returns:
        float: IoU score
    """
    pred = torch.sigmoid(pred)
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    iou = (intersection + smooth) / (union + smooth)
    
    return iou.item()


def calculate_sensitivity_specificity(pred, target, threshold=0.5):
    """
    Calculate sensitivity and specificity
    
    Args:
        pred (torch.Tensor): Predictions [B, 1, H, W]
        target (torch.Tensor): Ground truth [B, 1, H, W]
        threshold (float): Threshold for binary predictions
        
    Returns:
        tuple: (sensitivity, specificity)
    """
    pred = torch.sigmoid(pred)
    pred_binary = (pred > threshold).float()
    
    pred_flat = pred_binary.view(-1).cpu().numpy()
    target_flat = target.view(-1).cpu().numpy()
    
    tp = np.sum((pred_flat == 1) & (target_flat == 1))
    tn = np.sum((pred_flat == 0) & (target_flat == 0))
    fp = np.sum((pred_flat == 1) & (target_flat == 0))
    fn = np.sum((pred_flat == 0) & (target_flat == 1))
    
    sensitivity = tp / (tp + fn + 1e-8)
    specificity = tn / (tn + fp + 1e-8)
    
    return sensitivity, specificity
