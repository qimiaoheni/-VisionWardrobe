"""
LoRA Fine-tuning Script for BLIP Model on Fashion Dataset

This script implements Low-Rank Adaptation (LoRA) for fine-tuning the BLIP model
on fashion image-text retrieval tasks. It supports training with contrastive learning
and comprehensive evaluation metrics.
"""

import os
import json
import random
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any

import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from PIL import Image
from tqdm import tqdm
from transformers import BlipForImageTextRetrieval, AutoProcessor

from lora_layer import (
    add_lora_to_linear_layer, 
    get_lora_params, 
    save_lora_weights, 
    load_lora_weights
)


class FashionDataset(Dataset):
    """
    Custom dataset for fashion image-text retrieval tasks.
    
    This dataset handles loading of fashion images and their corresponding text captions,
    and processes them using the BLIP processor for model input.
    
    Args:
        df (pd.DataFrame): DataFrame containing image paths and captions
        processor: BLIP processor for image and text preprocessing
    
    Attributes:
        df (pd.DataFrame): Dataset dataframe
        processor: BLIP processor instance
    """
    
    def __init__(self, df: pd.DataFrame, processor: Any):
        """
        Initialize the fashion dataset.
        
        Args:
            df (pd.DataFrame): DataFrame with 'path' and 'caption' columns
            processor: BLIP processor for preprocessing
        """
        self.df = df
        self.processor = processor
    
    def __len__(self) -> int:
        """Return the total number of samples in the dataset."""
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample from the dataset.
        
        Args:
            idx (int): Index of the sample to retrieve
            
        Returns:
            Dict[str, torch.Tensor]: Processed image and text tensors
        """
        row = self.df.iloc[idx]
        
        try:
            # Load and convert image
            image = Image.open(row['path']).convert('RGB')
            text = row['caption']
            
            # Process image and text using BLIP processor
            inputs = self.processor(
                images=image,
                text=text,
                return_tensors="pt",
                padding=True,
                truncation=True
            )
            
            # Remove batch dimension for individual samples
            for key, value in inputs.items():
                inputs[key] = value.squeeze(0)
                
            return inputs
            
        except Exception as e:
            print(f"Error loading sample {idx}: {e}")
            # Return a dummy sample in case of error
            return self._create_dummy_sample()
    
    def _create_dummy_sample(self) -> Dict[str, torch.Tensor]:
        """Create a dummy sample for error handling."""
        return {
            'input_ids': torch.zeros(1, dtype=torch.long),
            'attention_mask': torch.ones(1, dtype=torch.long),
            'pixel_values': torch.zeros(3, 224, 224)
        }


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Collate function for DataLoader to handle variable-length sequences.
    
    This function pads input sequences to the maximum length in the batch
    and stacks them into batch tensors.
    
    Args:
        batch (List[Dict]): List of individual samples from the dataset
        
    Returns:
        Dict[str, torch.Tensor]: Batched and padded tensors
    """
    # Find maximum sequence length in the batch
    max_length = max([sample['input_ids'].size(0) for sample in batch])
    
    processed_batch = {
        'input_ids': [],
        'attention_mask': [],
        'pixel_values': []
    }
    
    for sample in batch:
        # Pad input_ids to max length
        seq_length = sample['input_ids'].size(0)
        padding_length = max_length - seq_length
        
        padded_input_ids = F.pad(
            sample['input_ids'], 
            (0, padding_length), 
            value=0  # Using 0 as pad token ID
        )
        processed_batch['input_ids'].append(padded_input_ids)
        
        # Pad attention_mask
        padded_attention_mask = F.pad(
            sample['attention_mask'], 
            (0, padding_length), 
            value=0  # Padding positions get 0 attention
        )
        processed_batch['attention_mask'].append(padded_attention_mask)
        
        # Pixel values don't need padding
        processed_batch['pixel_values'].append(sample['pixel_values'])
    
    # Stack all tensors to create batch
    return {
        'input_ids': torch.stack(processed_batch['input_ids']),
        'attention_mask': torch.stack(processed_batch['attention_mask']),
        'pixel_values': torch.stack(processed_batch['pixel_values'])
    }


def compute_loss(vision_embeds: torch.Tensor, 
                text_embeds: torch.Tensor, 
                temperature: float = 0.07) -> torch.Tensor:
    """
    Compute contrastive loss for image-text retrieval.
    
    This function calculates the symmetric contrastive loss used in CLIP-style models,
    which encourages positive image-text pairs to have high similarity while
    discouraging negative pairs.
    
    Args:
        vision_embeds (torch.Tensor): Vision embeddings from the model
        text_embeds (torch.Tensor): Text embeddings from the model
        temperature (float): Temperature parameter for scaling logits
        
    Returns:
        torch.Tensor: Computed contrastive loss value
    """
    # Normalize embeddings to unit length
    vision_embeds = F.normalize(vision_embeds, dim=-1)
    text_embeds = F.normalize(text_embeds, dim=-1)
    
    # Compute similarity matrix
    logits = torch.matmul(vision_embeds, text_embeds.transpose(0, 1)) / temperature
    
    # Create labels (diagonal elements are positive pairs)
    batch_size = len(logits)
    labels = torch.arange(batch_size, device=logits.device)
    
    # Compute bidirectional contrastive loss
    loss_image_to_text = F.cross_entropy(logits, labels)
    loss_text_to_image = F.cross_entropy(logits.transpose(0, 1), labels)
    
    # Total loss is average of both directions
    total_loss = (loss_image_to_text + loss_text_to_image) / 2
    return total_loss


def train_one_epoch(model: torch.nn.Module, 
                   train_loader: DataLoader, 
                   optimizer: torch.optim.Optimizer, 
                   epoch: int) -> Tuple[float, List[Dict[str, float]]]:
    """
    Train the model for one epoch.
    
    Args:
        model: BLIP model with LoRA adaptations
        train_loader: DataLoader for training data
        optimizer: Optimizer for training
        epoch (int): Current epoch number
        
    Returns:
        Tuple[float, List[Dict]]: Average loss and batch metrics
    """
    model.train()
    total_loss = 0.0
    progress_bar = tqdm(train_loader, desc=f'Training Epoch {epoch + 1}')
    
    batch_metrics = []
    
    for batch_idx, batch in enumerate(progress_bar):
        # Move batch to GPU
        batch = {key: value.cuda() for key, value in batch.items()}
        
        # Forward pass through vision model
        vision_outputs = model.vision_model(batch["pixel_values"])
        vision_embeds = vision_outputs.last_hidden_state[:, 0, :]  # Use [CLS] token
        
        # Forward pass through text encoder
        text_outputs = model.text_encoder(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"]
        )
        text_embeds = text_outputs.last_hidden_state[:, 0, :]  # Use [CLS] token
        
        # Project embeddings to common space
        vision_embeds = model.vision_proj(vision_embeds)
        text_embeds = model.text_proj(text_embeds)
        
        # Compute cosine similarity for monitoring
        cosine_similarity = F.cosine_similarity(vision_embeds, text_embeds, dim=1)
        avg_cosine_similarity = cosine_similarity.mean().item()
        
        # Compute contrastive loss
        loss = compute_loss(vision_embeds, text_embeds)
        
        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Accumulate metrics
        batch_loss = loss.item()
        total_loss += batch_loss
        
        batch_metrics.append({
            'epoch': epoch + 1,
            'batch': batch_idx + 1,
            'loss': batch_loss,
            'cosine_similarity': avg_cosine_similarity
        })
        
        # Update progress bar
        progress_bar.set_postfix({
            'loss': f'{batch_loss:.4f}',
            'cosine_sim': f'{avg_cosine_similarity:.4f}'
        })
    
    average_loss = total_loss / len(train_loader)
    return average_loss, batch_metrics


@torch.no_grad()
def evaluate(model: torch.nn.Module, 
            val_loader: DataLoader) -> Tuple[float, float, List[Dict[str, float]]]:
    """
    Evaluate the model on the validation set.
    
    Args:
        model: Trained BLIP model
        val_loader: DataLoader for validation data
        
    Returns:
        Tuple[float, float, List[Dict]]: Average loss, cosine similarity, and batch metrics
    """
    model.eval()
    total_loss = 0.0
    total_cosine_sim = 0.0
    
    val_metrics = []
    
    for batch_idx, batch in enumerate(tqdm(val_loader, desc='Validation')):
        batch = {key: value.cuda() for key, value in batch.items()}
        
        # Forward pass
        vision_outputs = model.vision_model(batch["pixel_values"])
        vision_embeds = vision_outputs.last_hidden_state[:, 0, :]
        
        text_outputs = model.text_encoder(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"]
        )
        text_embeds = text_outputs.last_hidden_state[:, 0, :]
        
        # Project embeddings
        vision_embeds = model.vision_proj(vision_embeds)
        text_embeds = model.text_proj(text_embeds)
        
        # Compute metrics
        cosine_similarity = F.cosine_similarity(vision_embeds, text_embeds, dim=1)
        avg_cosine_similarity = cosine_similarity.mean().item()
        
        loss = compute_loss(vision_embeds, text_embeds)
        batch_loss = loss.item()
        
        # Accumulate metrics
        total_loss += batch_loss
        total_cosine_sim += avg_cosine_similarity
        
        val_metrics.append({
            'batch': batch_idx + 1,
            'loss': batch_loss,
            'cosine_similarity': avg_cosine_similarity
        })
    
    avg_loss = total_loss / len(val_loader)
    avg_cosine_sim = total_cosine_sim / len(val_loader)
    
    return avg_loss, avg_cosine_sim, val_metrics


def setup_training_environment(seed: int = 42) -> None:
    """
    Set up the training environment for reproducibility.
    
    Args:
        seed (int): Random seed for reproducibility
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_results_directory() -> str:
    """
    Create a unique directory for saving training results.
    
    Returns:
        str: Path to the created results directory
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = f'training_results_{timestamp}'
    os.makedirs(results_dir, exist_ok=True)
    return results_dir


def save_training_config(config: Dict[str, Any], config_path: str) -> None:
    """
    Save training configuration to JSON file.
    
    Args:
        config (Dict): Training configuration dictionary
        config_path (str): Path where to save the config
    """
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)


def initialize_model_and_processor(model_path: str) -> Tuple[Any, Any]:
    """
    Initialize BLIP model and processor.
    
    Args:
        model_path (str): Path to pre-trained BLIP model
        
    Returns:
        Tuple: Model and processor instances
    """
    print("Loading BLIP model and processor...")
    model = BlipForImageTextRetrieval.from_pretrained(model_path)
    processor = AutoProcessor.from_pretrained(model_path, use_fast=True)
    return model, processor


def setup_lora_training(model: torch.nn.Module, 
                      target_modules: List[str],
                      rank: int = 16,
                      alpha: int = 32) -> List[torch.Tensor]:
    """
    Set up LoRA adaptation for the model.
    
    Args:
        model: BLIP model to adapt
        target_modules (List[str]): List of module names to apply LoRA to
        rank (int): LoRA rank
        alpha (int): LoRA alpha parameter
        
    Returns:
        List[torch.Tensor]: List of LoRA parameters for optimization
    """
    # Add LoRA layers to specified modules
    model = add_lora_to_linear_layer(model, target_modules, rank, alpha)
    
    # Move model to GPU
    model = model.cuda()
    
    # Freeze original parameters
    for param in model.parameters():
        param.requires_grad = False
    
    # Unfreeze LoRA parameters
    lora_params = get_lora_params(model)
    for param in lora_params:
        param.requires_grad = True
    
    return lora_params


def main():
    """Main training pipeline for LoRA fine-tuning of BLIP model."""
    # Set up reproducible training environment
    setup_training_environment(seed=42)
    
    # Create results directory
    results_dir = create_results_directory()
    print(f"Results will be saved to: {results_dir}")
    
    # Load and prepare dataset
    df = pd.read_csv('../dataset/DeepFashion-MultiModal/labels_front.csv')
    df["path"] = df["path"].apply(
        lambda x: "../dataset/DeepFashion-MultiModal/selected_images/" + x
    )
    
    # Split dataset into training and validation
    train_df = df.sample(frac=0.8, random_state=42)
    val_df = df.drop(train_df.index)
    
    # Training configuration
    training_config = {
        'num_epochs': 30,
        'learning_rate': 5e-4,
        'batch_size': 8,
        'lora_rank': 16,
        'lora_alpha': 32,
        'train_size': len(train_df),
        'val_size': len(val_df),
        'seed': 42,
        'model_path': "/root/autodl-fs/blip-image-captioning-base/"
    }
    
    # Save training configuration
    config_path = os.path.join(results_dir, 'training_config.json')
    save_training_config(training_config, config_path)
    
    # Initialize model and processor
    model, processor = initialize_model_and_processor(training_config['model_path'])
    
    # Set up LoRA training
    target_modules = ["query", "value", "vision_proj", "text_proj"]
    lora_params = setup_lora_training(
        model, 
        target_modules, 
        rank=training_config['lora_rank'], 
        alpha=training_config['lora_alpha']
    )
    
    # Create datasets and data loaders
    train_dataset = FashionDataset(train_df, processor)
    val_dataset = FashionDataset(val_df, processor)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=training_config['batch_size'], 
        shuffle=True, 
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=training_config['batch_size'], 
        shuffle=False, 
        collate_fn=collate_fn
    )
    
    # Set up optimizer (only optimize LoRA parameters)
    optimizer = AdamW(lora_params, lr=training_config['learning_rate'])
    
    # Training state tracking
    best_val_loss = float('inf')
    best_model_path = os.path.join(results_dir, 'best_model_lora.pth')
    
    training_history = {
        'epoch': [],
        'train_loss': [],
        'val_loss': [],
        'val_cosine_sim': [],
        'batch_metrics': [],
        'val_metrics': []
    }
    
    # Training loop
    print("Starting LoRA fine-tuning...")
    for epoch in range(training_config['num_epochs']):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{training_config['num_epochs']}")
        print(f"{'='*60}")
        
        # Training phase
        train_loss, batch_metrics = train_one_epoch(model, train_loader, optimizer, epoch)
        
        # Validation phase
        val_loss, val_cosine_sim, val_metrics = evaluate(model, val_loader)
        
        # Update training history
        training_history['epoch'].append(epoch + 1)
        training_history['train_loss'].append(train_loss)
        training_history['val_loss'].append(val_loss)
        training_history['val_cosine_sim'].append(val_cosine_sim)
        training_history['batch_metrics'].extend(batch_metrics)
        training_history['val_metrics'].extend(val_metrics)
        
        # Print epoch summary
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Cosine Similarity: {val_cosine_sim:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_lora_weights(model, best_model_path)
            print(f"✅ New best model saved with validation loss: {val_loss:.4f}")
        
        # Save epoch metrics
        epoch_metrics = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_cosine_sim': val_cosine_sim,
            'is_best_model': val_loss == best_val_loss
        }
        
        epoch_metrics_path = os.path.join(results_dir, f'epoch_{epoch+1}_metrics.json')
        with open(epoch_metrics_path, 'w') as f:
            json.dump(epoch_metrics, f, indent=4)
    
    # Save comprehensive training results
    print("\nSaving training results...")
    
    # Save batch metrics
    batch_df = pd.DataFrame(training_history['batch_metrics'])
    batch_df.to_csv(os.path.join(results_dir, 'batch_metrics.csv'), index=False)
    
    # Save epoch metrics
    epoch_df = pd.DataFrame({
        'epoch': training_history['epoch'],
        'train_loss': training_history['train_loss'],
        'val_loss': training_history['val_loss'],
        'val_cosine_sim': training_history['val_cosine_sim']
    })
    epoch_df.to_csv(os.path.join(results_dir, 'epoch_metrics.csv'), index=False)
    
    # Save validation metrics
    val_df = pd.DataFrame(training_history['val_metrics'])
    val_df.to_csv(os.path.join(results_dir, 'validation_metrics.csv'), index=False)
    
    # Load best model for final use
    model = load_lora_weights(model, best_model_path)
    
    print(f"\n🎉 Training completed successfully!")
    print(f"📁 All results saved to: {results_dir}/")
    print(f"🏆 Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()