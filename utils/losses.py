"""
Loss Functions for Medical Image Segmentation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation
    
    Args:
        smooth (float): Smoothing factor to avoid division by zero
    """
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        """
        Args:
            pred (torch.Tensor): Predictions [B, 1, H, W]
            target (torch.Tensor): Ground truth [B, 1, H, W]
            
        Returns:
            torch.Tensor: Dice loss value
        """
        pred = torch.sigmoid(pred)
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)
        
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        
        return 1 - dice


class IoULoss(nn.Module):
    """
    IoU (Intersection over Union) Loss
    
    Args:
        smooth (float): Smoothing factor to avoid division by zero
    """
    def __init__(self, smooth=1.0):
        super(IoULoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        """
        Args:
            pred (torch.Tensor): Predictions [B, 1, H, W]
            target (torch.Tensor): Ground truth [B, 1, H, W]
            
        Returns:
            torch.Tensor: IoU loss value
        """
        pred = torch.sigmoid(pred)
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)
        
        intersection = (pred * target).sum()
        union = pred.sum() + target.sum() - intersection
        iou = (intersection + self.smooth) / (union + self.smooth)
        
        return 1 - iou


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance
    
    Args:
        alpha (float): Weighting factor
        gamma (float): Focusing parameter
    """
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred, target):
        """
        Args:
            pred (torch.Tensor): Predictions [B, 1, H, W]
            target (torch.Tensor): Ground truth [B, 1, H, W]
            
        Returns:
            torch.Tensor: Focal loss value
        """
        bce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        
        return focal_loss.mean()


class CombinedLoss(nn.Module):
    """
    Combined Loss: BCE + Dice + IoU
    
    Args:
        bce_weight (float): Weight for BCE loss
        dice_weight (float): Weight for Dice loss
        iou_weight (float): Weight for IoU loss
    """
    def __init__(self, bce_weight=1.0, dice_weight=1.0, iou_weight=1.0):
        super(CombinedLoss, self).__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.iou_weight = iou_weight
        
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.iou = IoULoss()
    
    def forward(self, pred, target):
        """
        Args:
            pred (torch.Tensor): Predictions [B, 1, H, W]
            target (torch.Tensor): Ground truth [B, 1, H, W]
            
        Returns:
            torch.Tensor: Combined loss value
        """
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        iou_loss = self.iou(pred, target)
        
        total_loss = (self.bce_weight * bce_loss + 
                     self.dice_weight * dice_loss + 
                     self.iou_weight * iou_loss)
        
        return total_loss


class TverskyLoss(nn.Module):
    """
    Tversky Loss - Generalization of Dice loss
    
    Args:
        alpha (float): Weight for false positives
        beta (float): Weight for false negatives
        smooth (float): Smoothing factor
    """
    def __init__(self, alpha=0.5, beta=0.5, smooth=1.0):
        super(TverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
    
    def forward(self, pred, target):
        """
        Args:
            pred (torch.Tensor): Predictions [B, 1, H, W]
            target (torch.Tensor): Ground truth [B, 1, H, W]
            
        Returns:
            torch.Tensor: Tversky loss value
        """
        pred = torch.sigmoid(pred)
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)
        
        TP = (pred * target).sum()
        FP = ((1 - target) * pred).sum()
        FN = (target * (1 - pred)).sum()
        
        tversky_index = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        
        return 1 - tversky_index


def get_loss_function(loss_name='combined'):
    """
    Factory function to get loss function by name
    
    Args:
        loss_name (str): Name of loss function
        
    Returns:
        nn.Module: Loss function
    """
    loss_functions = {
        'bce': nn.BCEWithLogitsLoss(),
        'dice': DiceLoss(),
        'iou': IoULoss(),
        'focal': FocalLoss(),
        'combined': CombinedLoss(bce_weight=1.0, dice_weight=1.0, iou_weight=1.0),
        'tversky': TverskyLoss(),
    }
    
    if loss_name not in loss_functions:
        raise ValueError(f"Unknown loss function: {loss_name}. Choose from {list(loss_functions.keys())}")
    
    return loss_functions[loss_name]
