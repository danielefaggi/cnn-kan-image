"""
Quantization for KAN-based Person Detection Model.
This module convert model to a quantized version to optimize performance

Author: Daniele Faggi
Date: October 2025
"""
import os
from xml.parsers.expat import model
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import time
import argparse
import json
import sys

# Add the parent directory to Python's path to find the config module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

# Quantization imports
import torch.quantization as tq

# Import project modules
from models.kan_model import KANImageClassifier

# Import configuration from parent directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_experiment_paths, get_experiment_name, DATASET_CONFIG, KAN_CONFIG, PREPROCESSOR_CONFIG

def load_model_and_config(model_path):
    """Load trained model and its configuration from checkpoint"""
    checkpoint = torch.load(model_path)
    
    # Extract model configuration from checkpoint
    model_info = checkpoint.get('model_info', {})
    config = model_info.get('config', {})
    
    # Default architecture from current config if not specified in checkpoint
    img_size = config.get('img_size', DATASET_CONFIG['img_size'])
    preprocessor_config = config.get('preprocessor', {})
    kan_config = config.get('kan', {})
    
    # Extract parameters with defaults from current config
    feature_dim = kan_config.get('feature_dim', KAN_CONFIG['feature_dim'])
    hidden_dims = kan_config.get('hidden_dims', KAN_CONFIG['hidden_dims'])
    grid = kan_config.get('grid', KAN_CONFIG['grid'])
    degree = kan_config.get('degree', KAN_CONFIG['degree'])
    conv_channels = preprocessor_config.get('conv_channels', PREPROCESSOR_CONFIG['conv_channels'])
    use_batch_norm = preprocessor_config.get('use_batch_norm', PREPROCESSOR_CONFIG['use_batch_norm'])
    
    # Create model with the same architecture
    model = KANImageClassifier(
        input_channels=3,
        img_size=img_size,
        num_classes=2,
        feature_dim=feature_dim,
        kan_hidden_dims=hidden_dims,
        kan_grid=grid,
        kan_degree=degree,
        conv_channels=conv_channels,
        use_batch_norm=use_batch_norm
    )
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Extract additional info
    try:
        best_epoch = checkpoint.get('epoch', 0)
        best_accuracy = checkpoint.get('val_acc', checkpoint.get('accuracy', 0))
        history = checkpoint.get('history', {})
    except:
        best_epoch = 0
        best_accuracy = 0
        history = {}
    
    return model, {
        'best_epoch': best_epoch,
        'best_accuracy': best_accuracy,
        'history': history,
        'img_size': img_size,
        'feature_dim': feature_dim,
        'hidden_dims': hidden_dims,
        'grid': grid,
        'degree': degree
    }

def main():
    parser = argparse.ArgumentParser(description='Quantize KAN Person Detection Model')
    parser.add_argument('--model_path', type=str, 
                        default=None,
                        help='Path to trained model')
    parser.add_argument('--data_dir', type=str, 
                        default=None,
                        help='Path to validation data')
    parser.add_argument('--test_dir', type=str, 
                        default=None,
                        help='Path to test data (if different from validation)')
    parser.add_argument('--experiment_name', type=str, 
                        default=None,
                        help='Experiment name (if not using current config)')
    parser.add_argument('--batch_size', type=int, default=32, 
                        help='Batch size for evaluation')
    # Add GPU-specific arguments
    parser.add_argument('--device', type=str, choices=['cuda', 'cpu', 'auto'],
                        default='auto', help='Device to use for evaluation')
    parser.add_argument('--gpu_index', type=int, default=0,
                        help='GPU index to use if multiple GPUs available')
    args = parser.parse_args()
    
    # Set device with enhanced detection for Colab
    if args.device == 'auto':
        device_name = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device_name = args.device
    
    # For multi-GPU setups, allow selecting a specific GPU
    if device_name == 'cuda' and torch.cuda.device_count() > 1:
        gpu_idx = args.gpu_index if args.gpu_index < torch.cuda.device_count() else 0
        device = torch.device(f'cuda:{gpu_idx}')
        print(f'Multiple GPUs detected. Using GPU {gpu_idx}: {torch.cuda.get_device_name(gpu_idx)}')
    else:
        device = torch.device(device_name)
    
    print(f"Using device: {device}")
    
    # Show GPU info if using CUDA
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(device)}')
        print(f'CUDA Version: {torch.version.cuda}')
        print(f'GPU Memory: {torch.cuda.get_device_properties(device).total_memory / 1e9:.2f} GB')
        
        # Set optimal CUDA performance settings for inference
        torch.backends.cudnn.benchmark = True
   
    # Get experiment paths
    if args.experiment_name:
        # Use provided experiment name
        exp_name = args.experiment_name
        paths = {
            'experiment_dir': Path('experiment_data') / exp_name,
            'model_dir': Path('experiment_data') / exp_name / 'models',
            'figure_dir': Path('experiment_data') / exp_name / 'figures',
            'analysis_dir': Path('experiment_data') / exp_name / 'analysis',
        }
    else:
        # Use current configuration
        paths = get_experiment_paths()
    
    # Create directories if they don't exist
    for dir_path in paths.values():
        os.makedirs(dir_path, exist_ok=True)
    
    # Determine model path
    if args.model_path:
        model_path = args.model_path
    else:
        # Try to find the best model in the experiment directory
        best_model_path = paths['model_dir'] / 'kan_person_detector_best.pt'
        final_model_path = paths['model_dir'] / 'kan_person_detector_final.pt'
        
        if best_model_path.exists():
            model_path = best_model_path
        elif final_model_path.exists():
            model_path = final_model_path
        else:
            print(f"No model found in {paths['model_dir']}")
            print("Please specify --model_path or train a model first")
            return
    
    # Load model and configuration
    model, model_config = load_model_and_config(model_path)
    model = model.to(device)
    model.eval()
    
    # Print model info
    print("\nModel Information:")
    print(f"Model path: {model_path}")
    print(f"Best epoch: {model_config['best_epoch']}")
    print(f"Best validation accuracy: {model_config['best_accuracy']:.2f}%")
    print(f"Image size: {model_config['img_size']}x{model_config['img_size']}")
    print(f"Feature dimension: {model_config['feature_dim']}")
    print(f"KAN hidden dimensions: {model_config['hidden_dims']}")
    print(f"KAN grid: {model_config['grid']}, degree: {model_config['degree']}")

    test_dir = args.test_dir if args.test_dir else (Path(DATASET_CONFIG['subset_dir']) / 'test')
    
    # Check if test dir exists, otherwise use val dir
    if not test_dir.exists():
        print("Missing calibration data directory")
        return
    
    val_transform = transforms.Compose([
        transforms.Resize((model_config['img_size'], model_config['img_size'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_dataset = datasets.ImageFolder(test_dir, transform=val_transform)
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size, 
        shuffle=False,
        num_workers=min(os.cpu_count(), 4)
    )

    model.preprocessor.quantize_mobilenet(test_loader)

    # Salva il modello quantizzato
    quantized_model_path = paths['model_dir'] / 'kan_person_detector_quantized.pt'
    torch.save(model.state_dict(), quantized_model_path)
    print(f"Quantized model saved to: {quantized_model_path}")

if __name__ == "__main__":
    main()

