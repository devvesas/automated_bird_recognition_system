"""
Script to count the number of parameters in a PyTorch model checkpoint (.pth file).
"""

import torch
import argparse
from pathlib import Path


def count_parameters(checkpoint_path: str) -> dict:
    """
    Load a PyTorch checkpoint and count the number of parameters.
    
    Args:
        checkpoint_path: Path to the .pth file
        
    Returns:
        Dictionary with parameter count information
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        # Check common keys for state_dict
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            # Assume the dict itself is the state_dict
            state_dict = checkpoint
    else:
        # Might be a raw state_dict or model
        state_dict = checkpoint
    
    total_params = 0
    trainable_params = 0
    layer_params = {}
    
    for name, param in state_dict.items():
        if isinstance(param, torch.Tensor):
            num_params = param.numel()
            total_params += num_params
            layer_params[name] = num_params
    
    return {
        'total_params': total_params,
        'total_params_millions': total_params / 1e6,
        'num_layers': len(layer_params),
        'layer_params': layer_params,
        'checkpoint_keys': list(checkpoint.keys()) if isinstance(checkpoint, dict) else None
    }


def format_number(n: int) -> str:
    """Format number with thousand separators."""
    return f"{n:,}"


def main():
    parser = argparse.ArgumentParser(description='Count parameters in a PyTorch model checkpoint')
    parser.add_argument('model_path', type=str, help='Path to the .pth file')
    parser.add_argument('--detailed', '-d', action='store_true', help='Show detailed layer-by-layer breakdown')
    parser.add_argument('--top', '-t', type=int, default=10, help='Show top N layers by parameter count (with --detailed)')
    
    args = parser.parse_args()
    
    if not Path(args.model_path).exists():
        print(f"Error: File not found: {args.model_path}")
        return
    
    print(f"\nAnalyzing: {args.model_path}")
    print("-" * 60)
    
    try:
        result = count_parameters(args.model_path)
        
        print(f"Total Parameters: {format_number(result['total_params'])}")
        print(f"Total Parameters: {result['total_params_millions']:.2f} M (millions)")
        print(f"Number of Layers/Tensors: {result['num_layers']}")
        
        if result['checkpoint_keys']:
            print(f"\nCheckpoint contains keys: {result['checkpoint_keys']}")
        
        if args.detailed:
            print(f"\nTop {args.top} layers by parameter count:")
            print("-" * 60)
            sorted_layers = sorted(result['layer_params'].items(), key=lambda x: x[1], reverse=True)
            for name, count in sorted_layers[:args.top]:
                print(f"  {name}: {format_number(count)}")
                
    except Exception as e:
        print(f"Error loading checkpoint: {e}")


if __name__ == '__main__':
    main()
