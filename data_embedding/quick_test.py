#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Quick Test Script for Fashion Embedding Model

This script provides comprehensive testing of the FashionEmbeddingModel class,
including model loading, text/image encoding, similarity computation, batch processing,
and search functionality. It serves as a validation tool for the multimodal fashion
retrieval system's core components.
"""

import sys
import os
import logging
import numpy as np
from PIL import Image
import torch
from typing import List, Tuple, Optional, Any, Union

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Add project paths for module imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'finetune'))


def validate_file_paths(model_path: str, processor_path: str) -> bool:
    """
    Validate that required model and processor files exist.
    
    Args:
        model_path (str): Path to the model weights file
        processor_path (str): Path to the model processor directory
    
    Returns:
        bool: True if all paths are valid, False otherwise
    """
    if not os.path.exists(model_path):
        logger.error(f"Model file not found: {model_path}")
        return False
    
    if not os.path.exists(processor_path):
        logger.error(f"Processor path not found: {processor_path}")
        return False
    
    return True


def test_model_loading() -> Optional[Any]:
    """
    Test the loading and initialization of the FashionEmbeddingModel.
    
    Returns:
        Optional[Any]: Loaded model instance if successful, None otherwise
    
    Raises:
        ImportError: If required modules cannot be imported
        RuntimeError: If model loading fails
    """
    logger.info("=== Testing Model Loading ===")
    
    try:
        from model_vectorization import FashionEmbeddingModel
        
        # Configuration - should be moved to config file in production
        MODEL_CONFIG = {
            'model_path': "../../training_results_20250705_165112/model_weights/best_model.pth",
            'processor_path': "/root/autodl-fs/blip-image-captioning-base/"
        }
        
        # Validate file paths
        if not validate_file_paths(MODEL_CONFIG['model_path'], MODEL_CONFIG['processor_path']):
            return None
        
        # Determine available device
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Using device: {device}")
        
        # Load the model
        logger.info("Loading FashionEmbeddingModel...")
        model = FashionEmbeddingModel(
            model_path=MODEL_CONFIG['model_path'],
            processor_path=MODEL_CONFIG['processor_path'],
            device=device
        )
        
        logger.info("Model loaded successfully")
        return model
        
    except ImportError as e:
        logger.error(f"Failed to import required modules: {e}")
        return None
    except Exception as e:
        logger.error(f"Model loading failed: {e}")
        return None


def test_text_encoding(model: Any) -> bool:
    """
    Test text encoding functionality of the model.
    
    Args:
        model: Loaded FashionEmbeddingModel instance
    
    Returns:
        bool: True if text encoding tests pass, False otherwise
    """
    logger.info("=== Testing Text Encoding ===")
    
    try:
        # Test cases with different text inputs
        test_cases = [
            "red dress for women",
            "blue jeans for men", 
            "black leather jacket",
            "white cotton t-shirt"
        ]
        
        all_passed = True
        
        for i, test_text in enumerate(test_cases, 1):
            logger.info(f"Test {i}: '{test_text}'")
            
            # Encode text
            text_embedding = model.encode_text(test_text)
            
            # Validate embedding properties
            if text_embedding is None:
                logger.error(f"Text encoding returned None for: '{test_text}'")
                all_passed = False
                continue
            
            embedding_norm = np.linalg.norm(text_embedding)
            
            # Check embedding characteristics
            if embedding_norm < 0.1 or embedding_norm > 10.0:
                logger.warning(f"Unusual embedding norm: {embedding_norm:.4f}")
            
            logger.info(f"Encoding successful - "
                       f"Shape: {text_embedding.shape}, Norm: {embedding_norm:.4f}")
        
        return all_passed
        
    except Exception as e:
        logger.error(f"Text encoding test failed: {e}")
        return False


def test_image_encoding(model: Any) -> Tuple[bool, Optional[np.ndarray]]:
    """
    Test image encoding functionality of the model.
    
    Args:
        model: Loaded FashionEmbeddingModel instance
    
    Returns:
        Tuple[bool, Optional[np.ndarray]]: (Success status, sample embedding)
    """
    logger.info("=== Testing Image Encoding ===")
    
    try:
        # Create test images with different characteristics
        test_images = [
            ('red_square', Image.new('RGB', (224, 224), color='red')),
            ('blue_square', Image.new('RGB', (224, 224), color='blue')),
            ('gradient', create_gradient_image()),
        ]
        
        all_passed = True
        sample_embedding = None
        
        for image_name, test_image in test_images:
            logger.info(f"Test image: {image_name}")
            
            # Encode image
            image_embedding = model.encode_image(test_image)
            
            # Validate embedding properties
            if image_embedding is None:
                logger.error(f"Image encoding returned None for: {image_name}")
                all_passed = False
                continue
            
            embedding_norm = np.linalg.norm(image_embedding)
            
            # Store first embedding as sample
            if sample_embedding is None:
                sample_embedding = image_embedding
            
            # Check embedding characteristics
            if embedding_norm < 0.1 or embedding_norm > 10.0:
                logger.warning(f"Unusual embedding norm: {embedding_norm:.4f}")
            
            logger.info(f"Encoding successful - "
                       f"Shape: {image_embedding.shape}, Norm: {embedding_norm:.4f}")
        
        return all_passed, sample_embedding
        
    except Exception as e:
        logger.error(f"Image encoding test failed: {e}")
        return False, None


def create_gradient_image() -> Image.Image:
    """
    Create a gradient test image for encoding tests.
    
    Returns:
        Image.Image: Generated gradient image
    """
    img = Image.new('RGB', (224, 224))
    pixels = img.load()
    
    for i in range(img.size[0]):
        for j in range(img.size[1]):
            # Create a simple gradient
            r = int(255 * i / img.size[0])
            g = int(255 * j / img.size[1])
            b = int(255 * (i + j) / (img.size[0] + img.size[1]))
            pixels[i, j] = (r, g, b)
    
    return img


def test_similarity_computation(model: Any) -> bool:
    """
    Test similarity computation between text and image embeddings.
    
    Args:
        model: Loaded FashionEmbeddingModel instance
    
    Returns:
        bool: True if similarity tests pass, False otherwise
    """
    logger.info("=== Testing Similarity Computation ===")
    
    try:
        # Create test cases: (image_description, matching_text, non_matching_text)
        test_cases = [
            ("red square", "red color image", "blue ocean waves"),
            ("gradient image", "colorful gradient pattern", "solid black background")
        ]
        
        all_passed = True
        
        for i, (img_desc, matching_text, non_matching_text) in enumerate(test_cases, 1):
            logger.info(f"Test case {i}: {img_desc}")
            
            # Create test image
            if img_desc == "red square":
                test_image = Image.new('RGB', (224, 224), color='red')
            else:
                test_image = create_gradient_image()
            
            # Encode image and texts
            image_embedding = model.encode_image(test_image)
            matching_embedding = model.encode_text(matching_text)
            non_matching_embedding = model.encode_text(non_matching_text)
            
            # Compute similarities
            matching_similarity = model.compute_similarity(image_embedding, matching_embedding)
            non_matching_similarity = model.compute_similarity(image_embedding, non_matching_embedding)
            
            logger.info(f"  Matching similarity: {matching_similarity:.4f}")
            logger.info(f"  Non-matching similarity: {non_matching_similarity:.4f}")
            
            # Validate that matching similarity is higher
            if matching_similarity <= non_matching_similarity:
                logger.warning(f"Matching similarity not higher than non-matching")
                all_passed = False
            else:
                logger.info("Similarity ranking correct")
        
        return all_passed
        
    except Exception as e:
        logger.error(f"Similarity computation test failed: {e}")
        return False


def test_batch_processing(model: Any) -> bool:
    """
    Test batch processing capabilities of the model.
    
    Args:
        model: Loaded FashionEmbeddingModel instance
    
    Returns:
        bool: True if batch processing tests pass, False otherwise
    """
    logger.info("=== Testing Batch Processing ===")
    
    try:
        # Test batch text encoding
        test_texts = [
            "red dress for women",
            "blue jeans for men",
            "black leather jacket",
            "white cotton t-shirt",
            "green summer dress"
        ]
        
        logger.info("Testing batch text encoding...")
        text_embeddings = model.encode_batch_texts(test_texts, batch_size=2)
        
        if text_embeddings is None or len(text_embeddings) != len(test_texts):
            logger.error("Batch text encoding returned incorrect number of embeddings")
            return False
        
        logger.info(f"Batch text encoding successful - "
                   f"Input: {len(test_texts)} texts, Output shape: {text_embeddings.shape}")
        
        # Test batch image encoding
        test_images = []
        temp_files = []
        
        try:
            # Create and save test images
            colors = ['red', 'blue', 'green', 'yellow', 'purple']
            for i, color in enumerate(colors):
                img = Image.new('RGB', (224, 224), color=color)
                path = f"batch_test_{i}.jpg"
                img.save(path)
                test_images.append(path)
                temp_files.append(path)
            
            logger.info("Testing batch image encoding...")
            image_embeddings = model.encode_batch_images(test_images, batch_size=2)
            
            if image_embeddings is None or len(image_embeddings) != len(test_images):
                logger.error("Batch image encoding returned incorrect number of embeddings")
                return False
            
            logger.info(f"Batch image encoding successful - "
                       f"Input: {len(test_images)} images, Output shape: {image_embeddings.shape}")
            
            return True
            
        finally:
            # Cleanup temporary files
            for temp_file in temp_files:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
        
    except Exception as e:
        logger.error(f"Batch processing test failed: {e}")
        return False


def test_search_functionality(model: Any) -> bool:
    """
    Test search functionality including text-to-image and image-to-text search.
    
    Args:
        model: Loaded FashionEmbeddingModel instance
    
    Returns:
        bool: True if search functionality tests pass, False otherwise
    """
    logger.info("=== Testing Search Functionality ===")
    
    try:
        # Create test dataset
        test_data = create_test_dataset()
        if not test_data:
            logger.error("Failed to create test dataset")
            return False
        
        image_paths, image_embeddings, texts, text_embeddings = test_data
        
        # Test text-to-image search
        logger.info("Testing text-to-image search...")
        query_text = "red clothing item"
        similar_images = model.find_similar_images(
            query_text, image_embeddings, image_paths, top_k=2
        )
        
        if not similar_images or len(similar_images) == 0:
            logger.error("Text-to-image search returned no results")
            return False
        
        logger.info(f"Text-to-image search successful")
        for i, (path, score) in enumerate(similar_images):
            logger.info(f"  {i+1}. {os.path.basename(path)}: {score:.4f}")
        
        # Test image-to-text search
        logger.info("Testing image-to-text search...")
        query_image_path = image_paths[0]  # Use first image as query
        similar_texts = model.find_similar_texts(
            query_image_path, text_embeddings, texts, top_k=2
        )
        
        if not similar_texts or len(similar_texts) == 0:
            logger.error("Image-to-text search returned no results")
            return False
        
        logger.info(f"Image-to-text search successful")
        for i, (text, score) in enumerate(similar_texts):
            logger.info(f"  {i+1}. '{text}': {score:.4f}")
        
        return True
        
    except Exception as e:
        logger.error(f"Search functionality test failed: {e}")
        return False


def create_test_dataset() -> Optional[Tuple[List[str], np.ndarray, List[str], np.ndarray]]:
    """
    Create a small test dataset for search functionality testing.
    
    Returns:
        Optional[Tuple]: (image_paths, image_embeddings, texts, text_embeddings)
    """
    try:
        # Create test images
        colors = ['red', 'blue', 'green']
        image_paths = []
        temp_files = []
        
        for i, color in enumerate(colors):
            img = Image.new('RGB', (224, 224), color=color)
            path = f"search_test_{i}.jpg"
            img.save(path)
            image_paths.append(path)
            temp_files.append(path)
        
        # Corresponding text descriptions
        texts = [
            f"{color} color fashion item" for color in colors
        ]
        
        # Note: In a real test, we would encode these with the model
        # For this example, we'll create dummy embeddings
        embedding_dim = 256  # Typical embedding dimension
        image_embeddings = np.random.randn(len(image_paths), embedding_dim).astype(np.float32)
        text_embeddings = np.random.randn(len(texts), embedding_dim).astype(np.float32)
        
        # Normalize embeddings to unit length
        image_embeddings = image_embeddings / np.linalg.norm(image_embeddings, axis=1, keepdims=True)
        text_embeddings = text_embeddings / np.linalg.norm(text_embeddings, axis=1, keepdims=True)
        
        # Store cleanup information
        import atexit
        atexit.register(cleanup_temp_files, temp_files)
        
        return image_paths, image_embeddings, texts, text_embeddings
        
    except Exception as e:
        logger.error(f"Failed to create test dataset: {e}")
        return None


def cleanup_temp_files(file_paths: List[str]) -> None:
    """Clean up temporary test files."""
    for file_path in file_paths:
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except Exception as e:
            logger.warning(f"Failed to cleanup temp file {file_path}: {e}")


def run_comprehensive_test_suite() -> bool:
    """
    Execute the complete test suite for the FashionEmbeddingModel.
    
    Returns:
        bool: True if all tests pass, False otherwise
    """
    logger.info("Starting Comprehensive Fashion Embedding Model Test Suite")
    
    # Test model loading
    model = test_model_loading()
    if not model:
        logger.error("Model loading failed - cannot proceed with other tests")
        return False
    
    # Define test cases
    test_cases = [
        ("Text Encoding", lambda: test_text_encoding(model)),
        ("Image Encoding", lambda: test_image_encoding(model)[0]),
        ("Similarity Computation", lambda: test_similarity_computation(model)),
        ("Batch Processing", lambda: test_batch_processing(model)),
        ("Search Functionality", lambda: test_search_functionality(model))
    ]
    
    # Execute tests
    results = {}
    for test_name, test_function in test_cases:
        try:
            results[test_name] = test_function()
        except Exception as e:
            logger.error(f"{test_name} test raised exception: {e}")
            results[test_name] = False
    
    # Generate test report
    logger.info("\n" + "="*60)
    logger.info("TEST SUITE SUMMARY REPORT")
    logger.info("="*60)
    
    passed_count = sum(1 for result in results.values() if result)
    total_count = len(results)
    
    for test_name, passed in results.items():
        status = "PASSED" if passed else "FAILED"
        logger.info(f"{test_name:<25} {status}")
    
    logger.info("-" * 60)
    logger.info(f"Overall Result: {passed_count}/{total_count} tests passed")
    
    if passed_count == total_count:
        logger.info("ALL TESTS PASSED! Model is functioning correctly.")
        return True
    else:
        logger.warning("Some tests failed. Please review the logs for details.")
        return False


def main():
    """Main execution function."""
    try:
        success = run_comprehensive_test_suite()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        logger.info("Test interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error during testing: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()