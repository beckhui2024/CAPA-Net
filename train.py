"""
Training Script for Medical Image Segmentation
"""

import os
import sys
import time
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import argparse

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import CAPA_Net
from data.datasets import create_dataloader
from utils.losses import get_loss_function
from utils.metrics import SegmentationMetrics, calculate_dice_coefficient
from config import get_config


class Trainer:
    """
    Trainer class for medical image segmentation
    """
    def __init__(self, config):
        """
        Initialize trainer
        
        Args:
            config (Config): Configuration object
        """
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
        
        # Set random seed for reproducibility
        self.set_seed(config.seed)
        
        # Create model
        self.model = CAPA_Net(
            layers=config.model.layers,
            num_classes=config.model.num_classes,
            planes=config.model.planes
        ).to(self.device)
        
        # Create data loaders
        self.train_loader = create_dataloader(
            dataset_name=config.data.dataset_name,
            root_dir=config.data.data_root,
            split='train',
            batch_size=config.data.batch_size,
            num_workers=config.data.num_workers,
            img_size=config.data.img_size,
            shuffle=True
        )
        
        self.val_loader = create_dataloader(
            dataset_name=config.data.dataset_name,
            root_dir=config.data.data_root,
            split='val',
            batch_size=config.data.batch_size,
            num_workers=config.data.num_workers,
            img_size=config.data.img_size,
            shuffle=False
        )
        
        # Loss function
        self.criterion = get_loss_function(config.training.loss_function).to(self.device)
        
        # Optimizer
        self.optimizer = self.get_optimizer()
        
        # Learning rate scheduler
        self.scheduler = self.get_scheduler()
        
        # Tensorboard writer
        self.writer = SummaryWriter(log_dir=config.training.log_dir)
        
        # Training state
        self.current_epoch = 0
        self.best_metric = 0.0
        self.patience_counter = 0
        
        print(f"Trainer initialized on device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()) / 1e6:.2f}M")
    
    def set_seed(self, seed):
        """Set random seed for reproducibility"""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    def get_optimizer(self):
        """Create optimizer"""
        cfg = self.config.training
        
        if cfg.optimizer == 'adam':
            return torch.optim.Adam(
                self.model.parameters(),
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay
            )
        elif cfg.optimizer == 'adamw':
            return torch.optim.AdamW(
                self.model.parameters(),
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay
            )
        elif cfg.optimizer == 'sgd':
            return torch.optim.SGD(
                self.model.parameters(),
                lr=cfg.learning_rate,
                momentum=cfg.momentum,
                weight_decay=cfg.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {cfg.optimizer}")
    
    def get_scheduler(self):
        """Create learning rate scheduler"""
        cfg = self.config.training
        
        if cfg.scheduler == 'cosine':
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=cfg.num_epochs
            )
        elif cfg.scheduler == 'step':
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=cfg.scheduler_step_size,
                gamma=cfg.scheduler_factor
            )
        elif cfg.scheduler == 'plateau':
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=cfg.scheduler_factor,
                patience=cfg.scheduler_patience,
                verbose=True
            )
        elif cfg.scheduler == 'none':
            return None
        else:
            raise ValueError(f"Unknown scheduler: {cfg.scheduler}")
    
    def train_epoch(self, epoch):
        """
        Train for one epoch
        
        Args:
            epoch (int): Current epoch number
            
        Returns:
            dict: Training metrics
        """
        self.model.train()
        metrics = SegmentationMetrics()
        
        total_loss = 0.0
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}/{self.config.training.num_epochs}')
        
        for batch_idx, (images, masks) in enumerate(pbar):
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            if self.config.training.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.grad_clip
                )
            
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            metrics.update(outputs, masks)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss / (batch_idx + 1):.4f}'
            })
            
            # Log to tensorboard
            if batch_idx % self.config.training.log_interval == 0:
                global_step = epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('Train/Loss', loss.item(), global_step)
        
        # Calculate epoch metrics
        avg_loss = total_loss / len(self.train_loader)
        epoch_metrics = metrics.get_metrics()
        epoch_metrics['loss'] = avg_loss
        
        # Log epoch metrics
        for key, value in epoch_metrics.items():
            self.writer.add_scalar(f'Train/{key}', value, epoch)
        
        return epoch_metrics
    
    def validate(self, epoch):
        """
        Validate the model
        
        Args:
            epoch (int): Current epoch number
            
        Returns:
            dict: Validation metrics
        """
        self.model.eval()
        metrics = SegmentationMetrics()
        
        total_loss = 0.0
        
        with torch.no_grad():
            for images, masks in tqdm(self.val_loader, desc='Validation'):
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                
                # Update metrics
                total_loss += loss.item()
                metrics.update(outputs, masks)
        
        # Calculate validation metrics
        avg_loss = total_loss / len(self.val_loader)
        val_metrics = metrics.get_metrics()
        val_metrics['loss'] = avg_loss
        
        # Log validation metrics
        for key, value in val_metrics.items():
            self.writer.add_scalar(f'Val/{key}', value, epoch)
        
        return val_metrics
    
    def save_checkpoint(self, epoch, metrics, is_best=False):
        """
        Save model checkpoint
        
        Args:
            epoch (int): Current epoch
            metrics (dict): Current metrics
            is_best (bool): Whether this is the best model so far
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config,
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Save last checkpoint
        last_path = os.path.join(self.config.training.save_dir, 'last_model.pth')
        torch.save(checkpoint, last_path)
        
        # Save best checkpoint
        if is_best:
            best_path = os.path.join(self.config.training.save_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"Best model saved with {self.config.training.monitor_metric}: {metrics[self.config.training.monitor_metric]:.4f}")
    
    def load_checkpoint(self, checkpoint_path):
        """
        Load model checkpoint
        
        Args:
            checkpoint_path (str): Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        print(f"Checkpoint loaded from epoch {self.current_epoch}")
    
    def train(self):
        """Main training loop"""
        print("\n" + "="*50)
        print("Starting Training")
        print("="*50)
        
        for epoch in range(self.current_epoch + 1, self.config.training.num_epochs + 1):
            start_time = time.time()
            
            # Train for one epoch
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate(epoch)
            
            # Update learning rate
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics[self.config.training.monitor_metric])
                else:
                    self.scheduler.step()
            
            # Print metrics
            epoch_time = time.time() - start_time
            print(f"\nEpoch {epoch}/{self.config.training.num_epochs} - Time: {epoch_time:.2f}s")
            print(f"Train Loss: {train_metrics['loss']:.4f} | Train Dice: {train_metrics['dice']:.4f}")
            print(f"Val Loss: {val_metrics['loss']:.4f} | Val Dice: {val_metrics['dice']:.4f}")
            
            # Check if best model
            current_metric = val_metrics[self.config.training.monitor_metric]
            is_best = current_metric > self.best_metric
            
            if is_best:
                self.best_metric = current_metric
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Save checkpoint
            if not self.config.training.save_best_only or is_best:
                self.save_checkpoint(epoch, val_metrics, is_best)
            
            # Early stopping
            if self.patience_counter >= self.config.training.early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                break
        
        print("\n" + "="*50)
        print("Training Completed")
        print(f"Best {self.config.training.monitor_metric}: {self.best_metric:.4f}")
        print("="*50)
        
        self.writer.close()


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Train segmentation model')
    parser.add_argument('--dataset', type=str, default='DDTI', 
                       choices=['DDTI', 'TN3K', 'TG3K'],
                       help='Dataset to use')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    # Get configuration
    config = get_config(args.dataset)
    config.training.num_epochs = args.epochs
    config.data.batch_size = args.batch_size
    config.training.learning_rate = args.lr
    
    # Create trainer
    trainer = Trainer(config)
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train()


if __name__ == '__main__':
    main()
