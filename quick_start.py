"""
Quick start script for model testing and demonstration
"""

import torch
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model import CAPA_Net
from utils import print_model_summary


def test_model_forward():
    """
    Test model forward pass with dummy input
    """
    print("\n" + "="*60)
    print("Testing Model Forward Pass")
    print("="*60)
    
    # Create model
    model = CAPA_Net(
        layers=[6, 6, 6, 6],
        num_classes=1,
        planes=64
    )
    
    # Print model summary
    print_model_summary(model)
    
    # Test with different input sizes
    test_sizes = [(256, 256), (512, 512), (384, 384)]
    
    model.eval()
    with torch.no_grad():
        for h, w in test_sizes:
            print(f"\nTesting with input size: {h}x{w}")
            dummy_input = torch.randn(1, 3, h, w)
            
            try:
                output = model(dummy_input)
                print(f"✓ Input shape:  {tuple(dummy_input.shape)}")
                print(f"✓ Output shape: {tuple(output.shape)}")
                assert output.shape[2:] == (h, w), "Output size mismatch!"
                print(f"✓ Test passed!")
            except Exception as e:
                print(f"✗ Test failed: {e}")
    
    print("\n" + "="*60)


def test_model_components():
    """
    Test individual model components
    """
    print("\n" + "="*60)
    print("Testing Model Components")
    print("="*60)
    
    from model.blocks import EfficientFusionBlock, Bottleneck, PRISM_Block
    from model.attention import CrossAttentionBlock
    from model.fusion import PagFM
    
    # Test EfficientFusionBlock
    print("\n1. Testing EfficientFusionBlock...")
    efb = EfficientFusionBlock(64, 64)
    x = torch.randn(2, 64, 32, 32)
    out = efb(x)
    print(f"   Input: {tuple(x.shape)} -> Output: {tuple(out.shape)}")
    assert out.shape == x.shape, "EfficientFusionBlock output shape mismatch!"
    print("   ✓ Passed")
    
    # Test Bottleneck
    print("\n2. Testing Bottleneck...")
    bottleneck = Bottleneck(64, 128)
    x = torch.randn(2, 64, 32, 32)
    out = bottleneck(x)
    print(f"   Input: {tuple(x.shape)} -> Output: {tuple(out.shape)}")
    print("   ✓ Passed")
    
    # Test PRISM_Block
    print("\n3. Testing PRISM_Block...")
    prism = PRISM_Block(128, 128)
    x = torch.randn(2, 128, 16, 16)
    out = prism(x)
    print(f"   Input: {tuple(x.shape)} -> Output: {tuple(out.shape)}")
    assert out.shape == x.shape, "PRISM_Block output shape mismatch!"
    print("   ✓ Passed")
    
    # Test CrossAttentionBlock
    print("\n4. Testing CrossAttentionBlock...")
    cross_attn = CrossAttentionBlock(
        fine_dim=96,
        coarse_dim=512,
        embed_dim=128,
        num_heads=4,
        fine_hw=(64, 64),
        coarse_hw=(8, 8)
    )
    x_fine = torch.randn(2, 96, 64, 64)
    x_coarse = torch.randn(2, 512, 8, 8)
    out = cross_attn(x_fine, x_coarse)
    print(f"   Fine input: {tuple(x_fine.shape)}, Coarse input: {tuple(x_coarse.shape)}")
    print(f"   Output: {tuple(out.shape)}")
    print("   ✓ Passed")
    
    # Test PagFM
    print("\n5. Testing PagFM...")
    pagfm = PagFM(x_in_channels=80, y_in_channels=32, mid_channels=64)
    x = torch.randn(2, 80, 64, 64)
    y = torch.randn(2, 32, 32, 32)
    out = pagfm(x, y)
    print(f"   X input: {tuple(x.shape)}, Y input: {tuple(y.shape)}")
    print(f"   Output: {tuple(out.shape)}")
    assert out.shape[1] == 128, "PagFM output channels should be 128!"
    print("   ✓ Passed")
    
    print("\n" + "="*60)
    print("All component tests passed!")
    print("="*60)


def test_loss_functions():
    """
    Test loss functions
    """
    print("\n" + "="*60)
    print("Testing Loss Functions")
    print("="*60)
    
    from utils.losses import get_loss_function
    
    # Create dummy predictions and targets
    pred = torch.randn(2, 1, 256, 256)
    target = torch.randint(0, 2, (2, 1, 256, 256)).float()
    
    loss_names = ['bce', 'dice', 'iou', 'focal', 'combined', 'tversky']
    
    for loss_name in loss_names:
        print(f"\nTesting {loss_name} loss...")
        criterion = get_loss_function(loss_name)
        loss = criterion(pred, target)
        print(f"   Loss value: {loss.item():.4f}")
        print("   ✓ Passed")
    
    print("\n" + "="*60)


def test_metrics():
    """
    Test evaluation metrics
    """
    print("\n" + "="*60)
    print("Testing Evaluation Metrics")
    print("="*60)
    
    from utils.metrics import SegmentationMetrics, calculate_dice_coefficient, calculate_iou
    
    # Create dummy predictions and targets
    pred = torch.randn(2, 1, 256, 256)
    target = torch.randint(0, 2, (2, 1, 256, 256)).float()
    
    print("\nTesting SegmentationMetrics...")
    metrics = SegmentationMetrics()
    metrics.update(pred, target)
    result = metrics.get_metrics()
    
    print("Metrics:")
    for key, value in result.items():
        print(f"   {key}: {value:.4f}")
    print("   ✓ Passed")
    
    print("\nTesting individual metric functions...")
    dice = calculate_dice_coefficient(pred, target)
    iou = calculate_iou(pred, target)
    print(f"   Dice: {dice:.4f}")
    print(f"   IoU: {iou:.4f}")
    print("   ✓ Passed")
    
    print("\n" + "="*60)


def main():
    """
    Main function to run all tests
    """
    print("\n" + "="*60)
    print("Medical Image Segmentation - Quick Start")
    print("="*60)
    
    # Check PyTorch and CUDA
    print(f"\nPyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Run tests
    try:
        test_model_forward()
        test_model_components()
        test_loss_functions()
        test_metrics()
        
        print("\n" + "="*60)
        print("✓ All tests passed successfully!")
        print("="*60)
        print("\nYou can now:")
        print("1. Prepare your dataset in the required format")
        print("2. Run training: python train.py --dataset DDTI")
        print("3. Run testing: python test.py --dataset DDTI --checkpoint ./checkpoints/best_model.pth")
        print("\nFor more information, see README.md")
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
