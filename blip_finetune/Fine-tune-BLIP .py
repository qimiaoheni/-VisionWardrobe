#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
BLIP Model Fine-tuning Script for Fashion Retrieval System

This script fine-tunes the BLIP (Bootstrapping Language-Image Pre-training) model
for fashion image-text retrieval tasks. It processes the DeepFashion-MultiModal dataset,
creates a custom dataset class, and trains the model to improve fashion item retrieval accuracy.
"""

import os
import sys
import logging
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image
import torch
from torch.utils.data import Dataset
from torch.optim import AdamW
from transformers import BlipForImageTextRetrieval, AutoProcessor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def load_and_preprocess_data(csv_path: str, image_base_path: str) -> pd.DataFrame:
    """
    Load and preprocess the fashion dataset from CSV file.
    
    Args:
        csv_path (str): Path to the CSV file containing image labels and captions
        image_base_path (str): Base path for the image files
    
    Returns:
        pd.DataFrame: Preprocessed DataFrame with full image paths
    
    Raises:
        FileNotFoundError: If the CSV file or image directory doesn't exist
    """
    logger.info(f"Loading dataset from: {csv_path}")
    
    # Validate file paths
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    if not os.path.exists(image_base_path):
        raise FileNotFoundError(f"Image base path not found: {image_base_path}")
    
    # Read CSV file
    df = pd.read_csv(csv_path)
    
    # Construct full image paths
    df["path"] = df["path"].apply(lambda x: os.path.join(image_base_path, x))
    
    # Validate that images exist
    valid_images = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Validating images"):
        if os.path.exists(row['path']):
            valid_images.append(True)
        else:
            logger.warning(f"Image not found: {row['path']}")
            valid_images.append(False)
    
    df = df[valid_images].reset_index(drop=True)
    
    logger.info(f"Dataset loaded successfully. Total samples: {len(df)}")
    return df


def analyze_dataset(df: pd.DataFrame) -> None:
    """
    Perform basic analysis and display information about the dataset.
    
    Args:
        df (pd.DataFrame): The dataset DataFrame to analyze
    """
    logger.info("=== Dataset Analysis ===")
    
    # Basic information
    logger.info(f"Data shape: {df.shape}")
    logger.info(f"Columns: {list(df.columns)}")
    
    # Data types and missing values
    logger.info("\nData types and missing values:")
    for col in df.columns:
        null_count = df[col].isnull().sum()
        dtype = df[col].dtype
        logger.info(f"  {col}: {dtype} ({null_count} null values)")
    
    # Sample captions
    logger.info("\nSample captions:")
    for i, caption in enumerate(df['caption'].head(3)):
        logger.info(f"  {i+1}. {caption}")
    
    # Class distribution (if applicable)
    if 'gender' in df.columns:
        logger.info("\nGender distribution:")
        gender_counts = df['gender'].value_counts()
        for gender, count in gender_counts.items():
            logger.info(f"  {gender}: {count} ({count/len(df)*100:.1f}%)")
    
    if 'product_type' in df.columns:
        logger.info("\nProduct type distribution (top 10):")
        product_counts = df['product_type'].value_counts().head(10)
        for product, count in product_counts.items():
            logger.info(f"  {product}: {count} ({count/len(df)*100:.1f}%)")


class FashionDataset(Dataset):
    """
    Custom PyTorch Dataset for fashion image-text pairs.
    
    This dataset loads fashion images and their corresponding text captions,
    and processes them using the BLIP processor for model training.
    
    Attributes:
        df (pd.DataFrame): DataFrame containing image paths and captions
        processor: BLIP processor for image and text preprocessing
    """
    
    def __init__(self, df: pd.DataFrame, processor):
        """
        Initialize the FashionDataset.
        
        Args:
            df (pd.DataFrame): DataFrame with 'path' and 'caption' columns
            processor: BLIP processor for preprocessing images and text
        """
        self.df = df
        self.processor = processor
        
        # Validate DataFrame structure
        if 'path' not in df.columns or 'caption' not in df.columns:
            raise ValueError("DataFrame must contain 'path' and 'caption' columns")
    
    def __len__(self) -> int:
        """
        Return the number of samples in the dataset.
        
        Returns:
            int: Number of samples
        """
        return len(self.df)
    
    def __getitem__(self, idx: int) -> dict:
        """
        Get a single sample from the dataset.
        
        Args:
            idx (int): Index of the sample to retrieve
        
        Returns:
            dict: Processed image and text data with attention masks
        """
        row = self.df.iloc[idx]
        image_path = row['path']
        text = row['caption']
        
        # Read and convert image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            logger.error(f"Failed to load image {image_path}: {e}")
            # Return a placeholder or raise an exception
            raise
        
        # Process image and text using BLIP processor
        encoding = self.processor(
            images=image,
            text=text,
            padding='max_length',
            truncation=True,
            max_length=64,  # Adjust based on your text length
            return_tensors='pt'
        )
        
        # Remove batch dimension (added by processor)
        encoding = {k: v.squeeze(0) for k, v in encoding.items()}
        
        return encoding


def visualize_sample(df: pd.DataFrame, index: int = 0) -> None:
    """
    Visualize a sample image and its caption from the dataset.
    
    Args:
        df (pd.DataFrame): Dataset DataFrame
        index (int): Index of the sample to visualize
    """
    if index >= len(df):
        logger.warning(f"Index {index} out of range. Using first sample.")
        index = 0
    
    row = df.iloc[index]
    path = row['path']
    caption = row['caption']
    
    logger.info(f"Sample {index}:")
    logger.info(f"  Path: {path}")
    logger.info(f"  Caption: {caption}")
    
    # Check if image exists
    if not os.path.exists(path):
        logger.error(f"Image not found: {path}")
        return
    
    # Display image
    try:
        img = plt.imread(path)
        plt.figure(figsize=(8, 6))
        plt.imshow(img)
        plt.axis('off')
        plt.title(f'Caption: {caption}', fontsize=10)
        plt.tight_layout()
        plt.show()
    except Exception as e:
        logger.error(f"Failed to display image: {e}")


def load_blip_model(model_path: str, device: str = None) -> BlipForImageTextRetrieval:
    """
    Load the BLIP model for image-text retrieval.
    
    Args:
        model_path (str): Path to the pre-trained BLIP model
        device (str, optional): Device to load the model on ('cuda' or 'cpu')
    
    Returns:
        BlipForImageTextRetrieval: Loaded BLIP model
    
    Raises:
        ValueError: If model_path doesn't exist
    """
    if not os.path.exists(model_path):
        raise ValueError(f"Model path not found: {model_path}")
    
    # Determine device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    logger.info(f"Loading BLIP model from: {model_path}")
    logger.info(f"Using device: {device}")
    
    model = BlipForImageTextRetrieval.from_pretrained(model_path).to(device)
    
    logger.info("BLIP model loaded successfully")
    return model


def load_blip_processor(model_path: str) -> AutoProcessor:
    """
    Load the BLIP processor for image and text preprocessing.
    
    Args:
        model_path (str): Path to the pre-trained BLIP model
    
    Returns:
        AutoProcessor: BLIP processor for preprocessing
    """
    logger.info(f"Loading BLIP processor from: {model_path}")
    
    processor = AutoProcessor.from_pretrained(model_path, use_fast=True)
    
    logger.info("BLIP processor loaded successfully")
    return processor


def extract_features(model, processor, image_path: str, text: str, device: str = 'cuda') -> dict:
    """
    Extract visual and textual features from an image-text pair using BLIP.
    
    Args:
        model: BLIP model for feature extraction
        processor: BLIP processor for preprocessing
        image_path (str): Path to the image file
        text (str): Text caption
        device (str): Device to run computation on
    
    Returns:
        dict: Dictionary containing extracted features and similarity score
    """
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    
    # Process inputs
    inputs = processor(
        images=image,
        text=text,
        return_tensors="pt"
    ).to(device)
    
    # Extract features
    with torch.no_grad():
        # Get visual features (768-dim)
        vision_outputs = model.vision_model(inputs.pixel_values)
        vision_embeds = vision_outputs.last_hidden_state[:, 0, :]  # [batch_size, 768]
        
        # Get textual features (768-dim)
        text_outputs = model.text_encoder(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask
        )
        text_embeds = text_outputs.last_hidden_state[:, 0, :]  # [batch_size, 768]
        
        # Project features from 768-dim to 256-dim
        vision_projected = model.vision_proj(vision_embeds)  # [batch_size, 256]
        text_projected = model.text_proj(text_embeds)       # [batch_size, 256]
        
        # Calculate cosine similarity
        cosine_similarity = torch.nn.functional.cosine_similarity(
            vision_projected, text_projected, dim=1
        )
    
    return {
        'vision_embeds': vision_embeds,
        'text_embeds': text_embeds,
        'vision_projected': vision_projected,
        'text_projected': text_projected,
        'cosine_similarity': cosine_similarity
    }


def main():
    """
    Main execution function for BLIP model fine-tuning preparation.
    """
    try:
        # Configuration
        CSV_PATH = '../dataset/DeepFashion-MultiModal/labels_front.csv'
        IMAGE_BASE_PATH = '../dataset/DeepFashion-MultiModal/selected_images/'
        BLIP_MODEL_PATH = "/root/autodl-fs/blip-image-captioning-base/"
        
        logger.info("Starting BLIP model fine-tuning preparation")
        
        # 1. Load and preprocess data
        df = load_and_preprocess_data(CSV_PATH, IMAGE_BASE_PATH)
        
        # 2. Analyze dataset
        analyze_dataset(df)
        
        # 3. Load BLIP model and processor
        model = load_blip_model(BLIP_MODEL_PATH)
        processor = load_blip_processor(BLIP_MODEL_PATH)
        
        # 4. Visualize a sample
        visualize_sample(df, index=0)
        
        # 5. Test feature extraction
        sample_image_path = df["path"][0]
        sample_text = df["caption"][0]
        
        features = extract_features(model, processor, sample_image_path, sample_text)
        logger.info(f"Cosine similarity: {features['cosine_similarity'].item():.4f}")
        
        logger.info("BLIP model preparation completed successfully")
        
        return model, processor, df
        
    except Exception as e:
        logger.error(f"Error in BLIP model preparation: {e}")
        raise


if __name__ == "__main__":
    main()