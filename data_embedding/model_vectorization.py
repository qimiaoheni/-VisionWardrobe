"""
Fashion Embedding Model for Multimodal Retrieval System

This module provides the FashionEmbeddingModel class for generating vector embeddings
from fashion images and text descriptions using a fine-tuned BLIP model with LoRA.

"""

import os
import sys
import pickle
from typing import List, Union, Tuple, Optional, Dict, Any
from pathlib import Path

import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import BlipForImageTextRetrieval, AutoProcessor
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add project root to path for module imports
PROJECT_ROOT = '/root/autodl-tmp/multimodel_fasion_retrieval'
sys.path.append(PROJECT_ROOT)

try:
    from blip_finetune.lora_layer import add_lora_to_linear_layer, load_lora_weights
except ImportError as e:
    print(f"Warning: Could not import LoRA modules: {e}")


class FashionEmbeddingModel:
    """
    A multimodal embedding model for fashion image and text retrieval.
    
    This class uses a fine-tuned BLIP model with LoRA adapters to generate
    normalized 256-dimensional embeddings for both images and text descriptions.
    
    Attributes:
        device (torch.device): Computation device (CPU/GPU)
        processor (AutoProcessor): BLIP image/text processor
        model (BlipForImageTextRetrieval): Fine-tuned BLIP model with LoRA
    """
    
    def __init__(self, model_path: str, processor_path: str, device: str = 'cuda'):
        """
        Initialize the fashion embedding model.
        
        Args:
            model_path (str): Path to the trained model weights
            processor_path (str): Path to BLIP processor configuration
            device (str): Computation device ('cuda' or 'cpu')
            
        Raises:
            FileNotFoundError: If model or processor paths are invalid
            RuntimeError: If model loading fails
        """
        self.device = torch.device(device if torch.cuda.is_available() and device == 'cuda' else 'cpu')
        
        # Validate paths
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model path not found: {model_path}")
        if not os.path.exists(processor_path):
            raise FileNotFoundError(f"Processor path not found: {processor_path}")
        
        try:
            # Initialize processor
            self.processor = AutoProcessor.from_pretrained(processor_path, use_fast=True)
            
            # Load base model
            self.model = BlipForImageTextRetrieval.from_pretrained(processor_path)
            
            # Add LoRA layers (must match training configuration)
            target_modules = ["query", "value", "vision_proj", "text_proj"]
            self.model = add_lora_to_linear_layer(
                self.model,
                target_modules,
                rank=16,
                alpha=32
            )
            
            # Load fine-tuned weights
            checkpoint = torch.load(model_path, map_location=self.device)
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            
            # Move model to appropriate device
            self.model.to(self.device)
            self.model.eval()  # Set to evaluation mode
            
            # Print model information
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            
            print(f"✅ Model loaded successfully on {self.device}")
            print(f"📊 Model parameters: {total_params:,} total, {trainable_params:,} trainable")
            
        except Exception as e:
            raise RuntimeError(f"Failed to initialize model: {e}") from e
    
    def encode_image(self, image: Union[str, Image.Image, torch.Tensor]) -> np.ndarray:
        """
        Generate embedding vector for a single image.
        
        Args:
            image (Union[str, Image.Image, torch.Tensor]): 
                Image path, PIL Image object, or preprocessed tensor
                
        Returns:
            np.ndarray: Normalized 256-dimensional embedding vector
            
        Raises:
            ValueError: If image cannot be loaded or processed
            RuntimeError: If encoding fails
        """
        try:
            # Load image if path is provided
            if isinstance(image, str):
                if not os.path.exists(image):
                    raise ValueError(f"Image file not found: {image}")
                image = Image.open(image).convert('RGB')
            
            # Preprocess image
            inputs = self.processor(
                images=image,
                return_tensors="pt",
                padding=True,
                truncation=True
            )
            
            # Move to device
            pixel_values = inputs['pixel_values'].to(self.device)
            
            with torch.no_grad():
                # Extract visual features
                vision_outputs = self.model.vision_model(pixel_values)
                vision_embeds = vision_outputs.last_hidden_state[:, 0, :]  # CLS token
                
                # Project to 256 dimensions
                vision_embeds = self.model.vision_proj(vision_embeds)
                
                # Normalize embeddings
                vision_embeds = F.normalize(vision_embeds, dim=-1)
            
            return vision_embeds.cpu().numpy().squeeze()
            
        except Exception as e:
            raise RuntimeError(f"Image encoding failed: {e}") from e
    
    def encode_text(self, text: str) -> np.ndarray:
        """
        Generate embedding vector for a text description.
        
        Args:
            text (str): Input text description
            
        Returns:
            np.ndarray: Normalized 256-dimensional embedding vector
            
        Raises:
            ValueError: If text is empty or invalid
            RuntimeError: If encoding fails
        """
        if not text or not isinstance(text, str):
            raise ValueError("Text must be a non-empty string")
        
        try:
            # Preprocess text
            inputs = self.processor(
                text=text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512  # Limit text length
            )
            
            # Move to device
            input_ids = inputs['input_ids'].to(self.device)
            attention_mask = inputs['attention_mask'].to(self.device)
            
            with torch.no_grad():
                # Extract text features
                text_outputs = self.model.text_encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                text_embeds = text_outputs.last_hidden_state[:, 0, :]  # CLS token
                
                # Project to 256 dimensions
                text_embeds = self.model.text_proj(text_embeds)
                
                # Normalize embeddings
                text_embeds = F.normalize(text_embeds, dim=-1)
            
            return text_embeds.cpu().numpy().squeeze()
            
        except Exception as e:
            raise RuntimeError(f"Text encoding failed: {e}") from e
    
    def encode_batch_images(self, image_paths: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Generate embeddings for a batch of images.
        
        Args:
            image_paths (List[str]): List of image file paths
            batch_size (int): Number of images to process simultaneously
            
        Returns:
            np.ndarray: Matrix of embeddings with shape (n_images, 256)
            
        Raises:
            ValueError: If image paths list is empty
        """
        if not image_paths:
            raise ValueError("Image paths list cannot be empty")
        
        all_embeddings = []
        valid_paths = []
        
        # Filter valid image paths
        for path in image_paths:
            if os.path.exists(path):
                valid_paths.append(path)
            else:
                print(f"⚠️  Image not found: {path}")
        
        if not valid_paths:
            raise ValueError("No valid image paths found")
        
        # Process images in batches
        for i in tqdm(range(0, len(valid_paths), batch_size), 
                     desc="📷 Encoding images", unit="batch"):
            batch_paths = valid_paths[i:i + batch_size]
            batch_images = []
            
            # Load batch images
            for path in batch_paths:
                try:
                    image = Image.open(path).convert('RGB')
                    batch_images.append(image)
                except Exception as e:
                    print(f"⚠️  Failed to load image {path}: {e}")
                    # Create placeholder black image
                    batch_images.append(Image.new('RGB', (224, 224), color='black'))
            
            try:
                # Preprocess batch
                inputs = self.processor(
                    images=batch_images,
                    return_tensors="pt",
                    padding=True,
                    truncation=True
                )
                
                pixel_values = inputs['pixel_values'].to(self.device)
                
                with torch.no_grad():
                    # Extract visual features
                    vision_outputs = self.model.vision_model(pixel_values)
                    vision_embeds = vision_outputs.last_hidden_state[:, 0, :]
                    
                    # Project and normalize
                    vision_embeds = self.model.vision_proj(vision_embeds)
                    vision_embeds = F.normalize(vision_embeds, dim=-1)
                    
                    all_embeddings.append(vision_embeds.cpu().numpy())
                    
            except Exception as e:
                print(f"⚠️  Batch processing failed: {e}")
                continue
        
        if not all_embeddings:
            raise RuntimeError("No embeddings were successfully generated")
        
        return np.vstack(all_embeddings)
    
    def encode_batch_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Generate embeddings for a batch of text descriptions.
        
        Args:
            texts (List[str]): List of text descriptions
            batch_size (int): Number of texts to process simultaneously
            
        Returns:
            np.ndarray: Matrix of embeddings with shape (n_texts, 256)
            
        Raises:
            ValueError: If texts list is empty
        """
        if not texts:
            raise ValueError("Texts list cannot be empty")
        
        all_embeddings = []
        valid_texts = [text for text in texts if text and isinstance(text, str)]
        
        if not valid_texts:
            raise ValueError("No valid texts found")
        
        # Process texts in batches
        for i in tqdm(range(0, len(valid_texts), batch_size),
                     desc="📝 Encoding texts", unit="batch"):
            batch_texts = valid_texts[i:i + batch_size]
            
            try:
                # Preprocess batch
                inputs = self.processor(
                    text=batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512
                )
                
                input_ids = inputs['input_ids'].to(self.device)
                attention_mask = inputs['attention_mask'].to(self.device)
                
                with torch.no_grad():
                    # Extract text features
                    text_outputs = self.model.text_encoder(
                        input_ids=input_ids,
                        attention_mask=attention_mask
                    )
                    text_embeds = text_outputs.last_hidden_state[:, 0, :]
                    
                    # Project and normalize
                    text_embeds = self.model.text_proj(text_embeds)
                    text_embeds = F.normalize(text_embeds, dim=-1)
                    
                    all_embeddings.append(text_embeds.cpu().numpy())
                    
            except Exception as e:
                print(f"⚠️  Batch text processing failed: {e}")
                continue
        
        if not all_embeddings:
            raise RuntimeError("No text embeddings were successfully generated")
        
        return np.vstack(all_embeddings)
    
    def compute_similarity(self, image_embedding: np.ndarray, 
                          text_embedding: np.ndarray) -> float:
        """
        Compute cosine similarity between image and text embeddings.
        
        Args:
            image_embedding (np.ndarray): Image embedding vector
            text_embedding (np.ndarray): Text embedding vector
            
        Returns:
            float: Cosine similarity score between 0 and 1
            
        Raises:
            ValueError: If embeddings have different dimensions
        """
        if image_embedding.shape != text_embedding.shape:
            raise ValueError("Embeddings must have the same dimensions")
        
        # Ensure embeddings are normalized
        image_norm = image_embedding / np.linalg.norm(image_embedding)
        text_norm = text_embedding / np.linalg.norm(text_embedding)
        
        # Compute cosine similarity
        similarity = np.dot(image_norm, text_norm)
        return float(np.clip(similarity, 0.0, 1.0))
    
    def find_similar_images(self, query_text: str, image_embeddings: np.ndarray,
                           image_paths: List[str], top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Find most similar images to a text query.
        
        Args:
            query_text (str): Text description to search for
            image_embeddings (np.ndarray): Matrix of image embeddings
            image_paths (List[str]): Corresponding image file paths
            top_k (int): Number of top results to return
            
        Returns:
            List[Tuple[str, float]]: List of (image_path, similarity_score) tuples
            
        Raises:
            ValueError: If dimensions don't match
        """
        if len(image_embeddings) != len(image_paths):
            raise ValueError("Number of embeddings must match number of image paths")
        
        # Encode query text
        query_embedding = self.encode_text(query_text)
        
        # Compute similarities
        similarities = np.dot(image_embeddings, query_embedding)
        
        # Get top-k results
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            if idx < len(image_paths):
                results.append((image_paths[idx], float(similarities[idx])))
        
        return results
    
    def find_similar_texts(self, query_image: Union[str, Image.Image],
                          text_embeddings: np.ndarray, texts: List[str],
                          top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Find most similar text descriptions to an image query.
        
        Args:
            query_image (Union[str, Image.Image]): Query image
            text_embeddings (np.ndarray): Matrix of text embeddings
            texts (List[str]): Corresponding text descriptions
            top_k (int): Number of top results to return
            
        Returns:
            List[Tuple[str, float]]: List of (text, similarity_score) tuples
            
        Raises:
            ValueError: If dimensions don't match
        """
        if len(text_embeddings) != len(texts):
            raise ValueError("Number of embeddings must match number of texts")
        
        # Encode query image
        query_embedding = self.encode_image(query_image)
        
        # Compute similarities
        similarities = np.dot(text_embeddings, query_embedding)
        
        # Get top-k results
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            if idx < len(texts):
                results.append((texts[idx], float(similarities[idx])))
        
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.
        
        Returns:
            Dict[str, Any]: Model metadata including parameters and device info
        """
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        return {
            "device": str(self.device),
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "embedding_dimension": 256,
            "model_type": "BLIP with LoRA"
        }


def create_dataset_embeddings(csv_path: str, model_path: str, processor_path: str,
                            output_dir: str = "embeddings_output") -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Create embeddings for an entire fashion dataset.
    
    Args:
        csv_path (str): Path to dataset CSV file
        model_path (str): Path to trained model weights
        processor_path (str): Path to BLIP processor
        output_dir (str): Directory to save embeddings
        
    Returns:
        Tuple containing:
            - image_embeddings (np.ndarray): Image embeddings matrix
            - text_embeddings (np.ndarray): Text embeddings matrix  
            - metadata (Dict): Dataset metadata
        
    Raises:
        FileNotFoundError: If CSV file doesn't exist
        ValueError: If CSV format is invalid
    """
    # Validate input file
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # Load dataset
        df = pd.read_csv(csv_path)
        print(f"📁 Dataset loaded: {len(df)} items")
        
        # Validate required columns
        required_columns = ['path', 'caption', 'image_id']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Initialize model
        model = FashionEmbeddingModel(model_path, processor_path)
        
        # Generate image embeddings
        print("🖼️  Generating image embeddings...")
        image_paths = df['path'].tolist()
        image_embeddings = model.encode_batch_images(image_paths, batch_size=16)
        
        # Generate text embeddings
        print("📝 Generating text embeddings...")
        texts = df['caption'].tolist()
        text_embeddings = model.encode_batch_texts(texts, batch_size=32)
        
        # Prepare metadata
        metadata = {
            'image_paths': image_paths,
            'texts': texts,
            'image_ids': df['image_id'].tolist(),
            'product_ids': df.get('product_id', df['image_id']).tolist(),
            'genders': df.get('gender', [''] * len(df)).tolist(),
            'product_types': df.get('product_type', [''] * len(df)).tolist(),
            'image_types': df.get('image_type', [''] * len(df)).tolist(),
            'dataset_size': len(df),
            'embedding_dim': 256,
            'creation_date': pd.Timestamp.now().isoformat()
        }
        
        # Save embeddings and metadata
        print("💾 Saving embeddings...")
        np.save(os.path.join(output_dir, 'image_embeddings.npy'), image_embeddings)
        np.save(os.path.join(output_dir, 'text_embeddings.npy'), text_embeddings)
        
        with open(os.path.join(output_dir, 'metadata.pkl'), 'wb') as f:
            pickle.dump(metadata, f)
        
        # Save CSV with embeddings for reference
        df.to_csv(os.path.join(output_dir, 'dataset_with_embeddings.csv'), index=False)
        
        print(f"✅ Embeddings saved to: {output_dir}")
        print(f"📊 Image embeddings shape: {image_embeddings.shape}")
        print(f"📊 Text embeddings shape: {text_embeddings.shape}")
        
        return image_embeddings, text_embeddings, metadata
        
    except Exception as e:
        raise RuntimeError(f"Dataset embedding creation failed: {e}") from e


def main():
    """Main function for testing the embedding model."""
    # Configuration
    MODEL_PATH = "../../training_results_20250705_165112/model_weights/best_model.pth"
    PROCESSOR_PATH = "/root/autodl-fs/blip-image-captioning-base/"
    CSV_PATH = "../../dataset/DeepFashion-MultiModal/labels_front.csv"
    
    try:
        # Test dataset embedding creation
        print("🚀 Starting dataset embedding creation...")
        image_embeds, text_embeds, metadata = create_dataset_embeddings(
            CSV_PATH, MODEL_PATH, PROCESSOR_PATH
        )
        
        # Test individual model functionality
        print("\n🔍 Testing model functionality...")
        model = FashionEmbeddingModel(MODEL_PATH, PROCESSOR_PATH)
        
        # Text-to-image retrieval example
        print("\n📝→🖼️  Text-to-Image Retrieval Example")
        query_text = "red dress with floral pattern"
        similar_images = model.find_similar_images(
            query_text, image_embeds, metadata['image_paths'], top_k=3
        )
        
        print(f"Query: '{query_text}'")
        for i, (img_path, score) in enumerate(similar_images):
            print(f"  {i+1}. {Path(img_path).name} (score: {score:.4f})")
        
        # Image-to-text retrieval example  
        print("\n🖼️→📝 Image-to-Text Retrieval Example")
        if metadata['image_paths']:
            query_image = metadata['image_paths'][0]
            similar_texts = model.find_similar_texts(
                query_image, text_embeds, metadata['texts'], top_k=3
            )
            
            print(f"Query image: {Path(query_image).name}")
            for i, (text, score) in enumerate(similar_texts):
                preview = text[:80] + "..." if len(text) > 80 else text
                print(f"  {i+1}. {preview} (score: {score:.4f})")
        
        print("\n✅ All tests completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during execution: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())