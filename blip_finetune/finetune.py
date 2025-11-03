#!/usr/bin/env python3
"""
BLIP Model Fine-tuning Script for Multimodal Fashion Retrieval

This script implements fine-tuning of the BLIP model for fashion image-text retrieval
using contrastive learning. It supports training, validation, and model saving.
"""

import os
import sys
import logging
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from PIL import Image
from tqdm import tqdm
from transformers import BlipForImageTextRetrieval, AutoProcessor

# Add project root to system path
PROJECT_ROOT = '/root/autodl-tmp/multimodel_fasion_retrieval'
sys.path.append(PROJECT_ROOT)


class FashionDataset(Dataset):
    """
    Dataset class for fashion image-text pairs.
    
    This class handles loading of fashion images and their corresponding text captions,
    and processes them using the BLIP processor for model input.
    
    Args:
        df (pd.DataFrame): DataFrame containing image paths and captions
        processor: BLIP processor for image and text preprocessing
        image_base_path (str): Base path for image files
    """
    
    def __init__(self, df: pd.DataFrame, processor, image_base_path: str = ""):
        self.df = df
        self.processor = processor
        self.image_base_path = image_base_path
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample from the dataset.
        
        Args:
            idx (int): Index of the sample to retrieve
            
        Returns:
            Dict[str, torch.Tensor]: Processed image and text inputs
        """
        row = self.df.iloc[idx]
        
        # Construct full image path
        image_path = os.path.join(self.image_base_path, row['path'])
        
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            text = row['caption']
            
            # Process image and text
            inputs = self.processor(
                images=image,
                text=text,
                return_tensors="pt",
                padding=True,
                truncation=True
            )
            
            # Remove batch dimension
            for key, value in inputs.items():
                inputs[key] = value.squeeze(0)
                
            return inputs
            
        except Exception as e:
            logging.error(f"Error loading sample {idx} from {image_path}: {e}")
            # Return a random sample if current one fails
            return self.__getitem__(random.randint(0, len(self.df) - 1))


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Collate function for padding variable-length sequences in a batch.
    
    Args:
        batch (List[Dict]): List of samples from the dataset
        
    Returns:
        Dict[str, torch.Tensor]: Batched and padded inputs
    """
    # Get the maximum sequence length in the batch
    max_length = max(sample['input_ids'].size(0) for sample in batch)
    
    processed_batch = {
        'input_ids': [],
        'attention_mask': [],
        'pixel_values': []
    }
    
    for sample in batch:
        # Pad input_ids
        seq_length = sample['input_ids'].size(0)
        padding_length = max_length - seq_length
        
        padded_input_ids = F.pad(
            sample['input_ids'], 
            (0, padding_length), 
            value=processor.tokenizer.pad_token_id
        )
        processed_batch['input_ids'].append(padded_input_ids)
        
        # Pad attention_mask
        padded_attention_mask = F.pad(
            sample['attention_mask'], 
            (0, padding_length), 
            value=0
        )
        processed_batch['attention_mask'].append(padded_attention_mask)
        
        # Pixel values don't need padding
        processed_batch['pixel_values'].append(sample['pixel_values'])
    
    # Stack tensors to create batch
    processed_batch['input_ids'] = torch.stack(processed_batch['input_ids'])
    processed_batch['attention_mask'] = torch.stack(processed_batch['attention_mask'])
    processed_batch['pixel_values'] = torch.stack(processed_batch['pixel_values'])
    
    return processed_batch


def compute_contrastive_loss(vision_embeds: torch.Tensor, 
                           text_embeds: torch.Tensor, 
                           temperature: float = 0.07) -> torch.Tensor:
    """
    Compute contrastive loss for image-text matching.
    
    Args:
        vision_embeds (torch.Tensor): Image embeddings [batch_size, embed_dim]
        text_embeds (torch.Tensor): Text embeddings [batch_size, embed_dim]
        temperature (float): Temperature parameter for softmax
        
    Returns:
        torch.Tensor: Contrastive loss value
    """
    # Normalize embeddings
    vision_embeds = F.normalize(vision_embeds, dim=-1)
    text_embeds = F.normalize(text_embeds, dim=-1)
    
    # Compute similarity matrix
    logits = torch.matmul(vision_embeds, text_embeds.transpose(0, 1)) / temperature
    
    # Create labels (diagonal pairs are positive)
    batch_size = len(logits)
    labels = torch.arange(batch_size, device=logits.device)
    
    # Compute image-to-text and text-to-image losses
    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.transpose(0, 1), labels)
    
    # Total loss is average of both directions
    total_loss = (loss_i2t + loss_t2i) / 2
    return total_loss


def extract_model_features(model, processor, image_path: str, text: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Extract image and text features from the model for analysis.
    
    Args:
        model: BLIP model instance
        processor: BLIP processor
        image_path (str): Path to input image
        text (str): Input text caption
        
    Returns:
        Tuple: Original embeddings, projected embeddings, and cosine similarity
    """
    model.eval()
    
    try:
        # Load and process image
        image = Image.open(image_path).convert('RGB')
        inputs = processor(
            images=image,
            text=text,
            return_tensors="pt"
        ).to("cuda")
        
        with torch.no_grad():
            # Extract vision features
            vision_outputs = model.vision_model(inputs.pixel_values)
            vision_embeds = vision_outputs.last_hidden_state[:, 0, :]  # [batch_size, 768]
            
            # Extract text features
            text_outputs = model.text_encoder(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask
            )
            text_embeds = text_outputs.last_hidden_state[:, 0, :]  # [batch_size, 768]
            
            # Project to 256-dimensional space
            vision_projected = model.vision_proj(vision_embeds)  # [batch_size, 256]
            text_projected = model.text_proj(text_embeds)        # [batch_size, 256]
            
            # Compute cosine similarity
            cosine_sim = F.cosine_similarity(vision_projected, text_projected, dim=1)
            
            return (vision_embeds, text_embeds), (vision_projected, text_projected), cosine_sim
            
    except Exception as e:
        logging.error(f"Error extracting features: {e}")
        return None, None, None


def train_epoch(model: torch.nn.Module, 
               train_loader: DataLoader, 
               optimizer: torch.optim.Optimizer, 
               epoch: int, 
               device: torch.device) -> Tuple[float, float]:
    """
    Train the model for one epoch.
    
    Args:
        model: BLIP model to train
        train_loader: DataLoader for training data
        optimizer: Optimizer for model parameters
        epoch (int): Current epoch number
        device: Training device (cuda/cpu)
        
    Returns:
        Tuple: Average loss and cosine similarity for the epoch
    """
    model.train()
    total_loss = 0.0
    total_cosine_sim = 0.0
    
    progress_bar = tqdm(train_loader, desc=f'Epoch {epoch:02d} Training')
    
    for batch_idx, batch in enumerate(progress_bar):
        # Move batch to device
        batch = {k: v.to(device) for k, v in batch.items()}
        
        # Extract vision features
        vision_outputs = model.vision_model(batch["pixel_values"])
        vision_embeds = vision_outputs.last_hidden_state[:, 0, :]
        
        # Extract text features
        text_outputs = model.text_encoder(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"]
        )
        text_embeds = text_outputs.last_hidden_state[:, 0, :]
        
        # Project to joint embedding space
        vision_projected = model.vision_proj(vision_embeds)
        text_projected = model.text_proj(text_embeds)
        
        # Compute metrics
        cosine_sim = F.cosine_similarity(vision_projected, text_projected, dim=1)
        avg_cosine_sim = cosine_sim.mean().item()
        
        # Compute contrastive loss
        loss = compute_contrastive_loss(vision_projected, text_projected)
        
        # Optimization step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update metrics
        total_loss += loss.item()
        total_cosine_sim += avg_cosine_sim
        
        # Update progress bar
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'cosine_sim': f'{avg_cosine_sim:.4f}',
            'avg_loss': f'{total_loss / (batch_idx + 1):.4f}'
        })
    
    avg_loss = total_loss / len(train_loader)
    avg_cosine_sim = total_cosine_sim / len(train_loader)
    
    return avg_loss, avg_cosine_sim


def validate_epoch(model: torch.nn.Module, 
                  val_loader: DataLoader, 
                  device: torch.device) -> Tuple[float, float]:
    """
    Validate the model on the validation set.
    
    Args:
        model: BLIP model to validate
        val_loader: DataLoader for validation data
        device: Validation device
        
    Returns:
        Tuple: Average loss and cosine similarity for validation
    """
    model.eval()
    total_loss = 0.0
    total_cosine_sim = 0.0
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validation'):
            # Move batch to device
            batch = {k: v.to(device) for k, v in batch.items()}
            
            # Extract features
            vision_outputs = model.vision_model(batch["pixel_values"])
            vision_embeds = vision_outputs.last_hidden_state[:, 0, :]
            
            text_outputs = model.text_encoder(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"]
            )
            text_embeds = text_outputs.last_hidden_state[:, 0, :]
            
            # Project embeddings
            vision_projected = model.vision_proj(vision_embeds)
            text_projected = model.text_proj(text_embeds)
            
            # Compute metrics
            cosine_sim = F.cosine_similarity(vision_projected, text_projected, dim=1)
            loss = compute_contrastive_loss(vision_projected, text_projected)
            
            total_loss += loss.item()
            total_cosine_sim += cosine_sim.mean().item()
    
    avg_loss = total_loss / len(val_loader)
    avg_cosine_sim = total_cosine_sim / len(val_loader)
    
    return avg_loss, avg_cosine_sim


def setup_experiment() -> Dict[str, Any]:
    """Setup experiment configuration and logging."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('finetune.log')
        ]
    )
    
    # Configuration
    config = {
        'blip_path': "/root/autodl-fs/blip-image-captioning-base/",
        'csv_path': '../../dataset/DeepFashion-MultiModal/labels_front.csv',
        'image_base_path': '../../dataset/DeepFashion-MultiModal/selected_images/',
        'train_frac': 0.8,
        'random_seed': 42,
        'batch_size': 8,
        'num_epochs': 10,
        'learning_rate': 5e-5,
        'temperature': 0.07,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    logging.info("Experiment Configuration:")
    for key, value in config.items():
        logging.info(f"  {key}: {value}")
    
    return config


def main():
    """Main training function."""
    # Setup experiment
    config = setup_experiment()
    
    # Set random seeds for reproducibility
    torch.manual_seed(config['random_seed'])
    torch.cuda.manual_seed_all(config['random_seed'])
    random.seed(config['random_seed'])
    np.random.seed(config['random_seed'])
    torch.backends.cudnn.deterministic = True
    
    # Load and prepare data
    logging.info("Loading dataset...")
    try:
        df = pd.read_csv(config['csv_path'])
        df["path"] = config['image_base_path'] + df["path"]
        logging.info(f"Dataset loaded: {len(df)} samples")
    except Exception as e:
        logging.error(f"Failed to load dataset: {e}")
        return
    
    # Split data
    train_df = df.sample(frac=config['train_frac'], random_state=config['random_seed'])
    val_df = df.drop(train_df.index)
    logging.info(f"Train samples: {len(train_df)}, Val samples: {len(val_df)}")
    
    # Initialize model and processor
    logging.info("Initializing model and processor...")
    try:
        model = BlipForImageTextRetrieval.from_pretrained(config['blip_path'])
        processor = AutoProcessor.from_pretrained(config['blip_path'], use_fast=True)
        model = model.to(config['device'])
        logging.info("Model and processor initialized successfully")
    except Exception as e:
        logging.error(f"Failed to initialize model: {e}")
        return
    
    # Create datasets and data loaders
    train_dataset = FashionDataset(train_df, processor, config['image_base_path'])
    val_dataset = FashionDataset(val_df, processor, config['image_base_path'])
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['batch_size'], 
        shuffle=True, 
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config['batch_size'], 
        shuffle=False, 
        collate_fn=collate_fn
    )
    
    # Test feature extraction
    logging.info("Testing feature extraction...")
    if len(df) > 0:
        test_image = df.iloc[0]['path']
        test_text = df.iloc[0]['caption']
        _, _, cosine_sim = extract_model_features(model, processor, test_image, test_text)
        if cosine_sim is not None:
            logging.info(f"Initial cosine similarity: {cosine_sim.item():.4f}")
    
    # Setup optimizer
    optimizer = AdamW(model.parameters(), lr=config['learning_rate'])
    
    # Training loop
    best_val_loss = float('inf')
    training_history = []
    
    logging.info("Starting training...")
    for epoch in range(config['num_epochs']):
        # Train
        train_loss, train_cosine_sim = train_epoch(
            model, train_loader, optimizer, epoch + 1, config['device']
        )
        
        # Validate
        val_loss, val_cosine_sim = validate_epoch(model, val_loader, config['device'])
        
        # Log results
        epoch_stats = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_cosine_sim': train_cosine_sim,
            'val_loss': val_loss,
            'val_cosine_sim': val_cosine_sim
        }
        training_history.append(epoch_stats)
        
        logging.info(f"Epoch {epoch + 1:02d}/{config['num_epochs']}:")
        logging.info(f"  Train Loss: {train_loss:.4f}, Cosine Sim: {train_cosine_sim:.4f}")
        logging.info(f"  Val Loss: {val_loss:.4f}, Cosine Sim: {val_cosine_sim:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_model.pth')
            logging.info(f"  🎯 New best model saved with val_loss: {val_loss:.4f}")
        
        logging.info('-' * 60)
    
    # Load best model for final use
    model.load_state_dict(torch.load('best_model.pth'))
    logging.info("Training completed successfully!")
    
    # Save training history
    history_df = pd.DataFrame(training_history)
    history_df.to_csv('training_history.csv', index=False)
    logging.info("Training history saved to training_history.csv")


if __name__ == "__main__":
    main()