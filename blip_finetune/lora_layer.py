"""
LoRA (Low-Rank Adaptation) Layer Implementation for BLIP Model Fine-tuning

This module implements LoRA layers for parameter-efficient fine-tuning of
transformer models, specifically designed for the BLIP model in fashion retrieval.

LoRA reduces the number of trainable parameters by injecting low-rank matrices
into existing linear layers, enabling efficient adaptation with minimal memory overhead.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Dict, Any, Optional, Union


class LoRALayer(nn.Module):
    """
    LoRA (Low-Rank Adaptation) layer for parameter-efficient fine-tuning.
    
    Implements the LoRA technique by adding low-rank matrices to existing
    linear layers, allowing efficient adaptation with minimal parameters.
    """
    
    def __init__(self, in_features: int, out_features: int, rank: int = 4, alpha: float = 32.0):
        """
        Initialize LoRA layer.
        
        Args:
            in_features (int): Input dimension size
            out_features (int): Output dimension size  
            rank (int, optional): Rank of the low-rank matrices. Defaults to 4
            alpha (float, optional): Scaling factor for LoRA adaptation. Defaults to 32.0
        """
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank  # LoRA scaling factor
        
        # LoRA matrices: A (in_features × rank) and B (rank × out_features)
        self.lora_A = nn.Parameter(torch.zeros(in_features, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))
        
        # Initialize weights using Kaiming uniform initialization
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        
        # Register buffers to track device placement
        self.register_buffer('device_tracker', torch.tensor(0))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through LoRA layer.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features)
        
        Returns:
            torch.Tensor: LoRA adaptation output of shape (batch_size, out_features)
        """
        # Ensure LoRA parameters are on the same device as input
        device = x.device
        self.lora_A = self.lora_A.to(device)
        self.lora_B = self.lora_B.to(device)
        
        # LoRA computation: x × A × B × scaling
        lora_output = (x @ self.lora_A @ self.lora_B) * self.scaling
        return lora_output


class LinearWithLoRA(nn.Module):
    """
    Wrapper class that combines a linear layer with LoRA adaptation.
    
    This class maintains the original linear layer while adding LoRA adaptation
    for parameter-efficient fine-tuning.
    """
    
    def __init__(self, linear_layer: nn.Linear, rank: int = 4, alpha: float = 32.0):
        """
        Initialize LinearWithLoRA wrapper.
        
        Args:
            linear_layer (nn.Linear): Original linear layer to be adapted
            rank (int, optional): Rank for LoRA adaptation. Defaults to 4
            alpha (float, optional): Scaling factor for LoRA. Defaults to 32.0
        """
        super().__init__()
        self.linear = linear_layer
        self.lora = LoRALayer(
            in_features=linear_layer.in_features,
            out_features=linear_layer.out_features,
            rank=rank,
            alpha=alpha
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass combining original linear layer and LoRA adaptation.
        
        Args:
            x (torch.Tensor): Input tensor
        
        Returns:
            torch.Tensor: Output = Linear(x) + LoRA(x)
        """
        # Original linear transformation + LoRA adaptation
        return self.linear(x) + self.lora(x)


def add_lora_to_linear_layer(model: nn.Module, 
                           target_module_names: List[str], 
                           rank: int = 4, 
                           alpha: float = 32.0) -> nn.Module:
    """
    Replace specified linear layers in a model with LoRA-adapted versions.
    
    This function modifies the model in-place by replacing target linear layers
    with LinearWithLoRA wrappers that maintain original functionality while
    adding LoRA adaptation capabilities.
    
    Args:
        model (nn.Module): PyTorch model to be adapted
        target_module_names (List[str]): List of module name patterns to target
        rank (int, optional): LoRA rank. Defaults to 4
        alpha (float, optional): LoRA scaling factor. Defaults to 32.0
    
    Returns:
        nn.Module: Model with LoRA layers added (modified in-place)
    
    Example:
        >>> model = MyTransformerModel()
        >>> model = add_lora_to_linear_layer(model, ['query', 'value'], rank=8)
    """
    for name, module in model.named_modules():
        # Check if current module matches any target pattern
        if any(target_name in name for target_name in target_module_names):
            if isinstance(module, nn.Linear):
                # Store original weights and bias
                original_weights = module.weight.data.clone()
                original_bias = module.bias.data.clone() if module.bias is not None else None
                
                # Create new LinearWithLoRA layer with same configuration
                new_layer = LinearWithLoRA(
                    linear_layer=nn.Linear(
                        in_features=module.in_features,
                        out_features=module.out_features,
                        bias=module.bias is not None
                    ),
                    rank=rank,
                    alpha=alpha
                )
                
                # Restore original weights to maintain initial behavior
                new_layer.linear.weight.data = original_weights
                if original_bias is not None:
                    new_layer.linear.bias.data = original_bias
                
                # Replace the original layer in the model hierarchy
                parent_name = '.'.join(name.split('.')[:-1])
                child_name = name.split('.')[-1]
                parent_module = model
                
                # Navigate to parent module
                for part in parent_name.split('.'):
                    if part:
                        parent_module = getattr(parent_module, part)
                
                # Replace the child module with LoRA version
                setattr(parent_module, child_name, new_layer)
                
                print(f"Added LoRA to layer: {name}")
    
    return model


def get_lora_params(model: nn.Module) -> List[nn.Parameter]:
    """
    Extract all LoRA parameters from a model for optimizer configuration.
    
    Args:
        model (nn.Module): Model containing LoRA layers
    
    Returns:
        List[nn.Parameter]: List of all LoRA parameters (A and B matrices)
    
    Example:
        >>> lora_params = get_lora_params(model)
        >>> optimizer = AdamW(lora_params, lr=1e-3)
    """
    lora_params = []
    for module in model.modules():
        if isinstance(module, LoRALayer):
            lora_params.extend([module.lora_A, module.lora_B])
    return lora_params


def save_lora_weights(model: nn.Module, path: str) -> None:
    """
    Save only LoRA weights to a file for efficient storage.
    
    Args:
        model (nn.Module): Model containing LoRA layers
        path (str): File path to save LoRA weights
    
    Example:
        >>> save_lora_weights(model, 'lora_weights.pth')
    """
    lora_state_dict = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALayer):
            lora_state_dict[f"{name}.lora_A"] = module.lora_A.data
            lora_state_dict[f"{name}.lora_B"] = module.lora_B.data
    
    torch.save(lora_state_dict, path)
    print(f"LoRA weights saved to: {path}")


def load_lora_weights(model: nn.Module, path: str) -> nn.Module:
    """
    Load LoRA weights from a file into a model.
    
    Args:
        model (nn.Module): Model to load LoRA weights into
        path (str): File path containing saved LoRA weights
    
    Returns:
        nn.Module: Model with loaded LoRA weights
    
    Example:
        >>> model = load_lora_weights(model, 'lora_weights.pth')
    """
    try:
        lora_state_dict = torch.load(path, map_location='cpu')
        
        for name, module in model.named_modules():
            if isinstance(module, LoRALayer):
                a_key = f"{name}.lora_A"
                b_key = f"{name}.lora_B"
                
                if a_key in lora_state_dict:
                    module.lora_A.data = lora_state_dict[a_key]
                if b_key in lora_state_dict:
                    module.lora_B.data = lora_state_dict[b_key]
        
        print(f"LoRA weights loaded from: {path}")
        return model
        
    except FileNotFoundError:
        print(f"Warning: LoRA weights file not found at {path}")
        return model
    except Exception as e:
        print(f"Error loading LoRA weights: {str(e)}")
        return model


# Maintain backward compatibility
__all__ = [
    'LoRALayer',
    'LinearWithLoRA', 
    'add_lora_to_linear_layer',
    'get_lora_params', 
    'save_lora_weights', 
    'load_lora_weights'
]