#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Data Insertion Script for Multimodal Fashion Retrieval System

This script handles the insertion of fashion item data into the Milvus vector database.
It processes images and text descriptions to generate embeddings and stores them
along with metadata for efficient multimodal retrieval.
"""

import numpy as np
import pandas as pd
from PIL import Image
import os
import sys
from typing import Dict, Any, Optional
import logging
from pathlib import Path

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_embedding.model_vectorization import FashionEmbeddingModel


def setup_logging() -> logging.Logger:
    """Setup logging configuration for the data insertion process."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('data_insertion.log')
        ]
    )
    return logging.getLogger(__name__)


def validate_paths(csv_path: str, image_base_path: str) -> bool:
    """
    Validate that required paths and files exist.
    
    Args:
        csv_path (str): Path to the CSV file containing labels
        image_base_path (str): Base path for image files
    
    Returns:
        bool: True if all paths are valid, False otherwise
    """
    if not os.path.exists(csv_path):
        logging.error(f"CSV file not found: {csv_path}")
        return False
    
    if not os.path.exists(image_base_path):
        logging.error(f"Image base path not found: {image_base_path}")
        return False
    
    return True


def initialize_milvus_client(uri: str, token: str) -> Optional[Any]:
    """
    Initialize and return Milvus client connection.
    
    Args:
        uri (str): Milvus cloud URI
        token (str): Authentication token
    
    Returns:
        Optional[Any]: MilvusClient instance or None if connection fails
    """
    try:
        from pymilvus import MilvusClient
        
        client = MilvusClient(uri=uri, token=token)
        logging.info("Successfully connected to Milvus database")
        return client
    except ImportError:
        logging.error("pymilvus package not installed")
        return None
    except Exception as e:
        logging.error(f"Failed to connect to Milvus: {str(e)}")
        return None


def process_single_record(client: Any, model: FashionEmbeddingModel, 
                         row: pd.Series, image_base_path: str) -> bool:
    """
    Process a single fashion item record and insert it into the database.
    
    Args:
        client: MilvusClient instance
        model: FashionEmbeddingModel instance for encoding
        row (pd.Series): Single row from the DataFrame
        image_base_path (str): Base path for image files
    
    Returns:
        bool: True if insertion was successful, False otherwise
    """
    try:
        # Construct full image path
        image_path = os.path.join(image_base_path, row['path'])
        
        # Validate image exists
        if not os.path.exists(image_path):
            logging.warning(f"Image not found: {image_path}")
            return False
        
        # Load and process image
        image = Image.open(image_path)
        image_embedding = model.encode_image(image)
        
        # Generate text embedding
        caption = row['caption']
        text_embedding = model.encode_text(caption)
        
        # Prepare data for insertion
        insertion_data = {
            'pk': row['image_id'],
            'image_embedding': image_embedding,
            'text_embedding': text_embedding,
            'gender': row['gender'],
            'product_type': row['product_type'],
            'caption': caption
        }
        
        # Insert into Milvus collection
        client.insert(
            collection_name="fasion_multimodel_embedding",
            data=insertion_data
        )
        
        logging.info(f"Successfully inserted: {row['image_id']}")
        return True
        
    except Exception as e:
        logging.error(f"Error processing record {row.get('image_id', 'unknown')}: {str(e)}")
        return False


def main():
    """Main execution function for data insertion pipeline."""
    logger = setup_logging()
    
    # Configuration parameters
    MILVUS_URI = "https://in03-338d6950a393b2c.serverless.gcp-us-west1.cloud.zilliz.com"
    MILVUS_TOKEN = "xxxxxxxx"  # Should be moved to environment variables in production
    
    MODEL_PATH = "../../training_results_20250705_165112/model_weights/best_model.pth"
    PROCESSOR_PATH = "/root/autodl-fs/blip-image-captioning-base/"
    CSV_PATH = '../../dataset/DeepFashion-MultiModal/labels_front.csv'
    IMAGE_BASE_PATH = '../../dataset/DeepFashion-MultiModal/selected_images/'
    
    # Validate configuration
    if not validate_paths(CSV_PATH, IMAGE_BASE_PATH):
        sys.exit(1)
    
    # Initialize Milvus client
    client = initialize_milvus_client(MILVUS_URI, MILVUS_TOKEN)
    if not client:
        sys.exit(1)
    
    # Initialize embedding model
    try:
        logging.info("Loading FashionEmbeddingModel...")
        model = FashionEmbeddingModel(MODEL_PATH, PROCESSOR_PATH)
        logging.info("Model loaded successfully!")
    except Exception as e:
        logging.error(f"Failed to load model: {str(e)}")
        sys.exit(1)
    
    # Load and prepare dataset
    try:
        df = pd.read_csv(CSV_PATH)
        # Construct full image paths
        df["path"] = IMAGE_BASE_PATH + df["path"]
        logging.info(f"Loaded dataset with {len(df)} records")
    except Exception as e:
        logging.error(f"Failed to load CSV file: {str(e)}")
        sys.exit(1)
    
    # Process records
    successful_insertions = 0
    total_records = len(df)
    
    for index, row in df.iterrows():
        if process_single_record(client, model, row, IMAGE_BASE_PATH):
            successful_insertions += 1
        
        # Progress reporting
        if (index + 1) % 100 == 0:
            progress = (index + 1) / total_records * 100
            logging.info(f"Progress: {index + 1}/{total_records} ({progress:.1f}%)")
    
    # Final report
    logging.info(f"Data insertion completed. Success: {successful_insertions}/{total_records} "
                f"({successful_insertions/total_records*100:.1f}%)")


if __name__ == "__main__":
    main()