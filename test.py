"""
Testing Script for Medical Image Segmentation
"""

import os
import sys
import torch
import numpy as np
from tqdm import tqdm
import argparse
import cv2
from PIL import Image

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import CAPA_Net
from data.datasets import create_dataloader
from utils.metrics import SegmentationMetrics
from config import get_config


class Tester:
    """
    Tester class for medical image segmentation
    """
    def __init__(self, config):
        """
        Initialize tester
        
        Args:
            config (Config): Configuration object
        """
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
        
        # Create model
        self.model = CAPA_Net(
            layers=config.model.layers,
            num_classes=config.model.num_classes,
            planes=config.model.planes
        ).to(self.device)
        
        # Load checkpoint
        self.load_checkpoint(config.testing.checkpoint_path)
        
        # Create test data loader
        self.test_loader = create_dataloader(
            dataset_name=config.data.dataset_name,
            root_dir=config.data.data_root,
            split='test',
            batch_size=config.testing.batch_size,
            num_workers=config.data.num_workers,
            img_size=config.data.img_size,
            shuffle=False
        )
        
        # Create output directory
        if config.testing.save_predictions:
            os.makedirs(config.testing.prediction_dir, exist_ok=True)
        
        print(f"Tester initialized on device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()) / 1e6:.2f}M")
    
    def load_checkpoint(self, checkpoint_path):
        """
        Load model checkpoint
        
        Args:
            checkpoint_path (str): Path to checkpoint file
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Checkpoint loaded from: {checkpoint_path}")
        
        if 'metrics' in checkpoint:
            print(f"Checkpoint metrics: {checkpoint['metrics']}")
    
    def save_prediction(self, pred, mask, image, idx):
        """
        Save prediction visualization
        
        Args:
            pred (torch.Tensor): Prediction [1, H, W]
            mask (torch.Tensor): Ground truth [1, H, W]
            image (torch.Tensor): Original image [3, H, W]
            idx (int): Image index
        """
        # Convert to numpy arrays
        pred_np = (pred.cpu().numpy() * 255).astype(np.uint8)
        mask_np = (mask.cpu().numpy() * 255).astype(np.uint8)
        
        # Denormalize image
        mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
        image_np = image.cpu().numpy()
        image_np = (image_np * std + mean) * 255
        image_np = np.clip(image_np, 0, 255).astype(np.uint8)
        image_np = np.transpose(image_np, (1, 2, 0))
        
        # Create colored overlay
        overlay = image_np.copy()
        
        # Prediction in green
        pred_mask = pred_np[0] > 127
        overlay[pred_mask, 1] = np.minimum(overlay[pred_mask, 1] + 100, 255)
        
        # Ground truth in red (where different from prediction)
        gt_mask = mask_np[0] > 127
        diff_mask = np.logical_xor(pred_mask, gt_mask)
        overlay[diff_mask, 0] = np.minimum(overlay[diff_mask, 0] + 100, 255)
        
        # Stack all visualizations
        vis = np.concatenate([
            image_np,
            cv2.cvtColor(pred_np[0], cv2.COLOR_GRAY2RGB),
            cv2.cvtColor(mask_np[0], cv2.COLOR_GRAY2RGB),
            overlay
        ], axis=1)
        
        # Save
        output_path = os.path.join(self.config.testing.prediction_dir, f'result_{idx:04d}.png')
        cv2.imwrite(output_path, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    
    def test(self):
        """
        Test the model
        
        Returns:
            dict: Test metrics
        """
        self.model.eval()
        metrics = SegmentationMetrics()
        
        print("\n" + "="*50)
        print("Starting Testing")
        print("="*50)
        
        with torch.no_grad():
            for idx, (images, masks) in enumerate(tqdm(self.test_loader, desc='Testing')):
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                
                # Update metrics
                metrics.update(outputs, masks)
                
                # Save predictions
                if self.config.testing.save_predictions:
                    pred = torch.sigmoid(outputs) > 0.5
                    for i in range(images.size(0)):
                        self.save_prediction(
                            pred[i],
                            masks[i],
                            images[i],
                            idx * self.config.testing.batch_size + i
                        )
        
        # Get final metrics
        test_metrics = metrics.get_metrics()
        
        # Print results
        print("\n" + "="*50)
        print("Test Results")
        print("="*50)
        metrics.print_metrics()
        
        return test_metrics
    
    def test_single_image(self, image_path):
        """
        Test on a single image
        
        Args:
            image_path (str): Path to input image
            
        Returns:
            np.ndarray: Prediction mask
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image = image.resize(self.config.data.img_size)
        image_np = np.array(image) / 255.0
        
        # Normalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image_np = (image_np - mean) / std
        
        # Convert to tensor
        image_tensor = torch.from_numpy(image_np).float()
        image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)
        image_tensor = image_tensor.to(self.device)
        
        # Inference
        self.model.eval()
        with torch.no_grad():
            output = self.model(image_tensor)
            pred = torch.sigmoid(output) > 0.5
        
        # Convert to numpy
        pred_np = pred[0, 0].cpu().numpy().astype(np.uint8) * 255
        
        return pred_np


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Test segmentation model')
    parser.add_argument('--dataset', type=str, default='DDTI',
                       choices=['DDTI', 'TN3K', 'TG3K'],
                       help='Dataset to use')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--save_predictions', action='store_true',
                       help='Save prediction visualizations')
    parser.add_argument('--image', type=str, default=None,
                       help='Path to single image for testing')
    
    args = parser.parse_args()
    
    # Get configuration
    config = get_config(args.dataset)
    config.testing.checkpoint_path = args.checkpoint
    config.testing.save_predictions = args.save_predictions
    
    # Create tester
    tester = Tester(config)
    
    # Test on single image or full dataset
    if args.image:
        print(f"Testing on single image: {args.image}")
        pred = tester.test_single_image(args.image)
        
        # Save result
        output_path = os.path.join(config.testing.prediction_dir, 'single_prediction.png')
        cv2.imwrite(output_path, pred)
        print(f"Prediction saved to: {output_path}")
    else:
        # Test on full dataset
        test_metrics = tester.test()


if __name__ == '__main__':
    main()
