"""
Configuration file for training and testing
"""

import os
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class ModelConfig:
    """Model architecture configuration"""
    layers: List[int] = field(default_factory=lambda: [6, 6, 6, 6])
    num_classes: int = 1
    planes: int = 64


@dataclass
class DataConfig:
    """Dataset configuration"""
    dataset_name: str = 'DDTI'  # 'DDTI', 'TN3K', or 'TG3K'
    data_root: str = './data/DDTI'
    img_size: Tuple[int, int] = (256, 256)
    batch_size: int = 8
    num_workers: int = 4
    train_val_split: float = 0.8


@dataclass
class TrainingConfig:
    """Training configuration"""
    # Optimizer settings
    optimizer: str = 'adamw'  # 'adam', 'adamw', or 'sgd'
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    momentum: float = 0.9  # for SGD
    
    # Learning rate scheduler
    scheduler: str = 'cosine'  # 'cosine', 'step', 'plateau', or 'none'
    scheduler_patience: int = 10  # for ReduceLROnPlateau
    scheduler_factor: float = 0.5  # for ReduceLROnPlateau
    scheduler_step_size: int = 30  # for StepLR
    
    # Loss function
    loss_function: str = 'combined'  # 'bce', 'dice', 'iou', 'focal', 'combined', 'tversky'
    
    # Training parameters
    num_epochs: int = 100
    early_stopping_patience: int = 20
    grad_clip: float = 1.0
    
    # Checkpointing
    save_dir: str = './checkpoints'
    save_best_only: bool = True
    monitor_metric: str = 'dice'  # Metric to monitor for best model
    
    # Logging
    log_dir: str = './logs'
    log_interval: int = 10  # Log every N batches
    save_predictions: bool = True
    prediction_dir: str = './predictions'


@dataclass
class TestingConfig:
    """Testing configuration"""
    checkpoint_path: str = './checkpoints/best_model.pth'
    batch_size: int = 1
    save_predictions: bool = True
    prediction_dir: str = './test_predictions'
    visualization: bool = True


@dataclass
class Config:
    """Complete configuration"""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    testing: TestingConfig = field(default_factory=TestingConfig)
    
    # Device settings
    device: str = 'cuda'  # 'cuda' or 'cpu'
    seed: int = 42
    
    def __post_init__(self):
        """Create necessary directories"""
        os.makedirs(self.training.save_dir, exist_ok=True)
        os.makedirs(self.training.log_dir, exist_ok=True)
        os.makedirs(self.training.prediction_dir, exist_ok=True)
        os.makedirs(self.testing.prediction_dir, exist_ok=True)


# Dataset-specific configurations
DATASET_CONFIGS = {
    'DDTI': {
        'data_root': './data/DDTI',
        'num_classes': 1,
        'img_size': (256, 256),
    },
    'TN3K': {
        'data_root': './data/TN3K',
        'num_classes': 1,
        'img_size': (256, 256),
    },
    'TG3K': {
        'data_root': './data/TG3K',
        'num_classes': 1,
        'img_size': (256, 256),
    },
}


def get_config(dataset_name='DDTI'):
    """
    Get configuration for specific dataset
    
    Args:
        dataset_name (str): Name of dataset ('DDTI', 'TN3K', or 'TG3K')
        
    Returns:
        Config: Configuration object
    """
    config = Config()
    
    # Update with dataset-specific settings
    if dataset_name in DATASET_CONFIGS:
        dataset_config = DATASET_CONFIGS[dataset_name]
        config.data.dataset_name = dataset_name
        config.data.data_root = dataset_config['data_root']
        config.data.img_size = dataset_config['img_size']
        config.model.num_classes = dataset_config['num_classes']
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Choose from {list(DATASET_CONFIGS.keys())}")
    
    return config


# Example usage
if __name__ == '__main__':
    # Get default config
    config = get_config('DDTI')
    
    print("Model Config:")
    print(f"  Layers: {config.model.layers}")
    print(f"  Num Classes: {config.model.num_classes}")
    print(f"  Planes: {config.model.planes}")
    
    print("\nData Config:")
    print(f"  Dataset: {config.data.dataset_name}")
    print(f"  Data Root: {config.data.data_root}")
    print(f"  Image Size: {config.data.img_size}")
    print(f"  Batch Size: {config.data.batch_size}")
    
    print("\nTraining Config:")
    print(f"  Optimizer: {config.training.optimizer}")
    print(f"  Learning Rate: {config.training.learning_rate}")
    print(f"  Loss Function: {config.training.loss_function}")
    print(f"  Num Epochs: {config.training.num_epochs}")
