"""
LoRA Fine-tuning Script for Multimodal Fashion Retrieval System

This script implements Low-Rank Adaptation (LoRA) fine-tuning for the BLIP model
on fashion image-text retrieval tasks. It supports full dataset training with
comprehensive logging and model checkpointing.
"""

import pandas as pd
import numpy as np
import torch
import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

from tqdm import tqdm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import BlipForImageTextRetrieval, AutoProcessor
from torch.optim import AdamW
import torch.nn.functional as F

from lora_layer import add_lora_to_linear_layer, get_lora_params, save_lora_weights, load_lora_weights


class FashionDataset(Dataset):
    """
    Custom dataset for fashion image-text retrieval tasks.
    
    This dataset handles loading and preprocessing of fashion images and their
    corresponding text descriptions for multimodal model training.
    
    Args:
        df (pd.DataFrame): DataFrame containing image paths and captions
        processor (AutoProcessor): BLIP processor for multimodal preprocessing
    """
    
    def __init__(self, df: pd.DataFrame, processor: AutoProcessor):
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
            Dict[str, torch.Tensor]: Processed sample containing image and text tensors
        """
        row = self.df.iloc[idx]
        
        # Load and preprocess image
        image = Image.open(row['path']).convert('RGB')
        text = row['caption']
        
        # Process both image and text using the multimodal processor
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


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Collate function for DataLoader to handle variable-length sequences.
    
    This function pads input sequences to the maximum length in the batch
    and stacks them into batched tensors.
    
    Args:
        batch (List[Dict]): List of individual samples from the dataset
        
    Returns:
        Dict[str, torch.Tensor]: Batched tensors ready for model input
    """
    # Find maximum sequence length in the current batch
    max_length = max([sample['input_ids'].size(0) for sample in batch])
    
    processed_batch = {
        'input_ids': [],
        'attention_mask': [],
        'pixel_values': []
    }
    
    for item in batch:
        # Pad input_ids to max length
        padding_length = max_length - item['input_ids'].size(0)
        padded_input_ids = F.pad(
            item['input_ids'], 
            (0, padding_length), 
            value=processor.tokenizer.pad_token_id
        )
        processed_batch['input_ids'].append(padded_input_ids)
        
        # Pad attention_mask to max length
        padded_attention_mask = F.pad(
            item['attention_mask'], 
            (0, padding_length), 
            value=0
        )
        processed_batch['attention_mask'].append(padded_attention_mask)
        
        # Pixel values don't need padding
        processed_batch['pixel_values'].append(item['pixel_values'])
    
    # Stack individual tensors into batch tensors
    processed_batch['input_ids'] = torch.stack(processed_batch['input_ids'])
    processed_batch['attention_mask'] = torch.stack(processed_batch['attention_mask'])
    processed_batch['pixel_values'] = torch.stack(processed_batch['pixel_values'])
    
    return processed_batch


def compute_loss(vision_embeds: torch.Tensor, 
                text_embeds: torch.Tensor, 
                temperature: float = 0.07) -> torch.Tensor:
    """
    Compute contrastive loss for image-text retrieval.
    
    This function calculates the symmetric contrastive loss that encourages
    matching image-text pairs to have higher similarity scores than non-matching pairs.
    
    Args:
        vision_embeds (torch.Tensor): Image embeddings of shape (batch_size, embed_dim)
        text_embeds (torch.Tensor): Text embeddings of shape (batch_size, embed_dim)
        temperature (float): Temperature parameter for softmax scaling
        
    Returns:
        torch.Tensor: Combined contrastive loss value
    """
    # Normalize embeddings to unit length
    vision_embeds = F.normalize(vision_embeds, dim=-1)
    text_embeds = F.normalize(text_embeds, dim=-1)
    
    # Compute similarity matrix between all image-text pairs
    logits = torch.matmul(vision_embeds, text_embeds.transpose(0, 1)) / temperature
    
    # Create labels (diagonal elements are positive pairs)
    batch_size = len(logits)
    labels = torch.arange(batch_size, device=logits.device)
    
    # Calculate image-to-text and text-to-image losses
    loss_image_to_text = F.cross_entropy(logits, labels)
    loss_text_to_image = F.cross_entropy(logits.transpose(0, 1), labels)
    
    # Return average of both directional losses
    return (loss_image_to_text + loss_text_to_image) / 2


def train_one_epoch(model: torch.nn.Module, 
                   train_loader: DataLoader, 
                   optimizer: torch.optim.Optimizer, 
                   epoch: int) -> Tuple[float, List[Dict[str, Any]]]:
    """
    Train the model for one complete epoch.
    
    Args:
        model (torch.nn.Module): The BLIP model with LoRA adaptations
        train_loader (DataLoader): DataLoader for training data
        optimizer (torch.optim.Optimizer): Optimizer for parameter updates
        epoch (int): Current epoch number (for logging)
        
    Returns:
        Tuple[float, List[Dict]]: Average loss and batch-level metrics for the epoch
    """
    model.train()
    total_loss = 0.0
    progress_bar = tqdm(train_loader, desc=f'Epoch {epoch}')
    
    batch_metrics = []
    
    for batch_idx, batch in enumerate(progress_bar):
        # Move batch to GPU
        batch = {key: value.cuda() for key, value in batch.items()}
        
        # Extract visual features from image
        vision_outputs = model.vision_model(batch["pixel_values"])
        vision_embeds = vision_outputs.last_hidden_state[:, 0, :]  # Use [CLS] token
        
        # Extract text features from caption
        text_outputs = model.text_encoder(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"]
        )
        text_embeds = text_outputs.last_hidden_state[:, 0, :]  # Use [CLS] token
        
        # Project to shared embedding space (256 dimensions)
        vision_embeds = model.vision_proj(vision_embeds)
        text_embeds = model.text_proj(text_embeds)
        
        # Calculate cosine similarity for monitoring
        cosine_similarity = F.cosine_similarity(vision_embeds, text_embeds, dim=1)
        avg_cosine_similarity = cosine_similarity.mean().item()
        
        # Compute contrastive loss
        loss = compute_loss(vision_embeds, text_embeds)
        
        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Accumulate statistics
        batch_loss = loss.item()
        total_loss += batch_loss
        
        # Record batch metrics
        batch_metrics.append({
            'epoch': epoch + 1,
            'batch': batch_idx + 1,
            'loss': batch_loss,
            'cosine_similarity': avg_cosine_similarity
        })
        
        # Update progress bar
        progress_bar.set_postfix({
            'loss': batch_loss,
            'cosine_sim': f'{avg_cosine_similarity:.4f}'
        })
    
    average_loss = total_loss / len(train_loader)
    return average_loss, batch_metrics


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed (int): Random seed value
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_training_directories() -> Tuple[str, str, str]:
    """
    Create directory structure for saving training results.
    
    Returns:
        Tuple[str, str, str]: Paths to results, model weights, and LoRA weights directories
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = f'training_results_{timestamp}'
    model_weights_dir = os.path.join(results_dir, "model_weights")
    lora_weights_dir = os.path.join(results_dir, "lora_weights")
    
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(model_weights_dir, exist_ok=True)
    os.makedirs(lora_weights_dir, exist_ok=True)
    
    return results_dir, model_weights_dir, lora_weights_dir


def save_training_config(config: Dict[str, Any], config_path: str) -> None:
    """
    Save training configuration to JSON file.
    
    Args:
        config (Dict): Training configuration parameters
        config_path (str): Path to save the configuration file
    """
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)


def main():
    """Main training execution function."""
    # Set random seed for reproducibility
    set_seed(42)
    
    # Setup directories for saving results
    results_dir, model_weights_dir, lora_weights_dir = setup_training_directories()
    
    # Training configuration
    training_config = {
        'num_epochs': 50,
        'learning_rate': 5e-4,
        'batch_size': 8,
        'lora_rank': 16,
        'lora_alpha': 32,
        'seed': 42,
        'model_path': "/root/autodl-fs/blip-image-captioning-base/",
        'dataset_path': '../../dataset/DeepFashion-MultiModal/'
    }
    
    # Save configuration
    save_training_config(training_config, f'{results_dir}/training_config.json')
    
    # Load dataset
    df = pd.read_csv('../../dataset/DeepFashion-MultiModal/labels_front.csv')
    df["path"] = df["path"].apply(
        lambda x: "../../dataset/DeepFashion-MultiModal/selected_images/" + x
    )
    
    # Use all data for training
    train_df = df
    training_config['train_size'] = len(train_df)
    
    # Initialize model and processor
    model = BlipForImageTextRetrieval.from_pretrained(training_config['model_path'])
    processor = AutoProcessor.from_pretrained(training_config['model_path'], use_fast=True)
    
    # Add LoRA adaptations to specific model components
    target_modules = ["query", "value", "vision_proj", "text_proj"]
    model = add_lora_to_linear_layer(
        model,
        target_modules,
        rank=training_config['lora_rank'],
        alpha=training_config['lora_alpha']
    )
    
    # Move model to GPU
    model = model.cuda()
    
    # Freeze original parameters, only train LoRA parameters
    for param in model.parameters():
        param.requires_grad = False
    
    lora_parameters = get_lora_params(model)
    for param in lora_parameters:
        param.requires_grad = True
    
    # Create data loader
    train_dataset = FashionDataset(train_df, processor)
    train_loader = DataLoader(
        train_dataset, 
        batch_size=training_config['batch_size'], 
        shuffle=True, 
        collate_fn=collate_fn
    )
    
    # Initialize optimizer (only for LoRA parameters)
    optimizer = AdamW(lora_parameters, lr=training_config['learning_rate'])
    
    # Training history tracking
    training_history = {
        'epoch': [],
        'train_loss': [],
        'batch_metrics': [],
    }
    
    # Best model tracking
    best_loss = float('inf')
    best_model_path = os.path.join(model_weights_dir, "best_model.pth")
    best_lora_path = os.path.join(lora_weights_dir, "best_lora.pth")
    
    print(f"Starting training with {len(train_df)} samples for {training_config['num_epochs']} epochs")
    print("=" * 60)
    
    for epoch in range(training_config['num_epochs']):
        # Train for one epoch
        epoch_loss, batch_metrics = train_one_epoch(model, train_loader, optimizer, epoch)
        
        # Update training history
        training_history['epoch'].append(epoch + 1)
        training_history['train_loss'].append(epoch_loss)
        training_history['batch_metrics'].extend(batch_metrics)
        
        # Save batch-level metrics
        batch_df = pd.DataFrame(batch_metrics)
        batch_df.to_csv(f'{results_dir}/batch_metrics_epoch_{epoch+1}.csv', index=False)
        
        # Save best model
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), best_model_path)
            save_lora_weights(model, best_lora_path)
            print(f"🎯 New best model saved at epoch {epoch+1} with loss {epoch_loss:.4f}")
        
        # Print epoch statistics
        print(f'Epoch {epoch+1}/{training_config["num_epochs"]}:')
        print(f'Training Loss: {epoch_loss:.4f}')
        print('-' * 50)
    
    # Save epoch-level summary
    epoch_df = pd.DataFrame({
        'epoch': training_history['epoch'],
        'train_loss': training_history['train_loss'],
    })
    epoch_df.to_csv(f'{results_dir}/epoch_metrics.csv', index=False)
    
    print("✅ Training completed successfully!")
    print(f"📁 All results saved to: {results_dir}/")
    print(f"🏆 Best model loss: {best_loss:.4f}")


if __name__ == "__main__":
    main()