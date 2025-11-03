#!/usr/bin/env python3
"""
Quick Test Script for Multimodal Fashion Retrieval System

This script provides comprehensive testing of the vector retrieval functionality
including text search, image search, and hybrid search capabilities.
"""

import sys
import os
import logging
from typing import Dict, Any, List, Optional
from pathlib import Path

import numpy as np
from pymilvus import MilvusClient

# Add project root to Python path for module imports
PROJECT_ROOT = '/root/autodl-tmp/multimodel_fasion_retrieval'
sys.path.append(PROJECT_ROOT)

try:
    from data_embedding.model_vectorization import FashionEmbeddingModel
    from vector_db.retrieval_util import (
        search_text_embedding, 
        search_image_embedding, 
        hybrid_search_weighted
    )
except ImportError as e:
    print(f"❌ Failed to import required modules: {e}")
    sys.exit(1)


def setup_test_logging() -> logging.Logger:
    """
    Setup logging configuration for the test script.
    
    Returns:
        logging.Logger: Configured logger instance
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler()]
    )
    return logging.getLogger(__name__)


def initialize_milvus_connection(uri: str, token: str) -> Optional[MilvusClient]:
    """
    Initialize and test connection to Milvus vector database.
    
    Args:
        uri (str): Milvus cloud instance URI
        token (str): Authentication token
    
    Returns:
        Optional[MilvusClient]: Connected Milvus client instance or None if failed
    """
    try:
        client = MilvusClient(uri=uri, token=token)
        
        # Test connection by listing collections
        collections = client.list_collections()
        logging.info(f"✅ Milvus connection successful. Available collections: {collections}")
        return client
        
    except Exception as e:
        logging.error(f"❌ Milvus connection failed: {e}")
        return None


def load_embedding_model(model_path: str, processor_path: str) -> Optional[FashionEmbeddingModel]:
    """
    Initialize the fashion embedding model for feature extraction.
    
    Args:
        model_path (str): Path to the trained model weights
        processor_path (str): Path to the model processor/config
    
    Returns:
        Optional[FashionEmbeddingModel]: Initialized model instance or None if failed
    """
    try:
        if not os.path.exists(model_path):
            logging.error(f"❌ Model path not found: {model_path}")
            return None
        if not os.path.exists(processor_path):
            logging.error(f"❌ Processor path not found: {processor_path}")
            return None
            
        model = FashionEmbeddingModel(model_path, processor_path)
        logging.info("✅ Fashion embedding model loaded successfully")
        return model
        
    except Exception as e:
        logging.error(f"❌ Model loading failed: {e}")
        return None


def test_text_retrieval(client: MilvusClient, model: FashionEmbeddingModel, 
                       test_queries: List[str]) -> bool:
    """
    Test text-based retrieval functionality.
    
    Args:
        client (MilvusClient): Milvus client instance
        model (FashionEmbeddingModel): Embedding model for text encoding
        test_queries (List[str]): List of text queries to test
    
    Returns:
        bool: True if all text retrieval tests passed
    """
    logging.info("\n" + "="*50)
    logging.info("📝 TESTING TEXT RETRIEVAL")
    logging.info("="*50)
    
    all_passed = True
    
    for i, query_text in enumerate(test_queries, 1):
        try:
            logging.info(f"Test {i}: '{query_text}'")
            
            # Encode query text
            query_embedding = model.encode_text(query_text)
            logging.debug(f"Query embedding shape: {query_embedding.shape}")
            
            # Perform text search
            results = search_text_embedding(
                client=client,
                query_text_emb=query_embedding,
                top_k=3,
                gender=None,
                product_type=None
            )
            
            # Validate results
            if not results:
                logging.warning(f"  ⚠️  No results found for query: '{query_text}'")
                all_passed = False
                continue
                
            logging.info(f"  ✅ Found {len(results)} results")
            
            # Display first result details
            if results:
                first_result = results[0]
                logging.info(f"  Top result - ID: {first_result.get('id', 'N/A')}, "
                           f"Score: {first_result.get('score', 0):.4f}")
                
        except Exception as e:
            logging.error(f"  ❌ Text retrieval test failed: {e}")
            all_passed = False
    
    return all_passed


def test_image_retrieval(client: MilvusClient, model: FashionEmbeddingModel, 
                        test_image_paths: List[str]) -> bool:
    """
    Test image-based retrieval functionality.
    
    Args:
        client (MilvusClient): Milvus client instance
        model (FashionEmbeddingModel): Embedding model for image encoding
        test_image_paths (List[str]): List of image file paths to test
    
    Returns:
        bool: True if all image retrieval tests passed
    """
    logging.info("\n" + "="*50)
    logging.info("🖼️  TESTING IMAGE RETRIEVAL")
    logging.info("="*50)
    
    all_passed = True
    
    for i, image_path in enumerate(test_image_paths, 1):
        try:
            logging.info(f"Test {i}: {os.path.basename(image_path)}")
            
            # Validate image file exists
            if not os.path.exists(image_path):
                logging.warning(f"  ⚠️  Image file not found: {image_path}")
                all_passed = False
                continue
            
            # Encode query image
            query_embedding = model.encode_image(image_path)
            logging.debug(f"Image embedding shape: {query_embedding.shape}")
            
            # Perform image search
            results = search_image_embedding(
                client=client,
                query_img_emb=query_embedding,
                top_k=3,
                gender=None,
                product_type=None
            )
            
            # Validate results
            if not results:
                logging.warning(f"  ⚠️  No results found for image: {image_path}")
                all_passed = False
                continue
                
            logging.info(f"  ✅ Found {len(results)} results")
            
            # Display first result details
            if results:
                first_result = results[0]
                logging.info(f"  Top result - ID: {first_result.get('id', 'N/A')}, "
                           f"Score: {first_result.get('score', 0):.4f}")
                
        except Exception as e:
            logging.error(f"  ❌ Image retrieval test failed: {e}")
            all_passed = False
    
    return all_passed


def test_hybrid_retrieval(client: MilvusClient, model: FashionEmbeddingModel, 
                         test_cases: List[Dict[str, Any]]) -> bool:
    """
    Test hybrid (text + image) retrieval functionality.
    
    Args:
        client (MilvusClient): Milvus client instance
        model (FashionEmbeddingModel): Embedding model for feature encoding
        test_cases (List[Dict]): List of test cases with image paths and text queries
    
    Returns:
        bool: True if all hybrid retrieval tests passed
    """
    logging.info("\n" + "="*50)
    logging.info("🔄 TESTING HYBRID RETRIEVAL")
    logging.info("="*50)
    
    all_passed = True
    
    for i, test_case in enumerate(test_cases, 1):
        try:
            image_path = test_case.get('image_path')
            query_text = test_case.get('text_query')
            alpha = test_case.get('alpha', 0.5)
            
            logging.info(f"Test {i}: Image={os.path.basename(image_path)}, "
                       f"Text='{query_text}', Alpha={alpha}")
            
            # Encode both modalities
            img_embedding = None
            if image_path and os.path.exists(image_path):
                img_embedding = model.encode_image(image_path)
            
            text_embedding = model.encode_text(query_text) if query_text else None
            
            # Perform hybrid search
            results = hybrid_search_weighted(
                client=client,
                query_img_emb=img_embedding,
                query_text_emb=text_embedding,
                alpha=alpha,
                top_k=3
            )
            
            # Validate results
            if not results:
                logging.warning("  ⚠️  No results found for hybrid query")
                all_passed = False
                continue
                
            logging.info(f"  ✅ Found {len(results)} results")
            
            # Display first result details
            if results:
                first_result = results[0]
                logging.info(f"  Top result - ID: {first_result.get('id', 'N/A')}, "
                           f"Score: {first_result.get('score', 0):.4f}")
                
        except Exception as e:
            logging.error(f"  ❌ Hybrid retrieval test failed: {e}")
            all_passed = False
    
    return all_passed


def run_comprehensive_test_suite() -> bool:
    """
    Execute comprehensive test suite for the multimodal retrieval system.
    
    Returns:
        bool: True if all tests passed successfully
    """
    logger = setup_test_logging()
    logger.info("🔍 Starting Comprehensive Multimodal Retrieval Test Suite")
    
    # Configuration - In production, these should be in a config file or environment variables
    CONFIG = {
        'milvus_uri': "https://in03-338d6950a393b2c.serverless.gcp-us-west1.cloud.zilliz.com",
        'milvus_token': "xxxxxxx",
        'model_path': "../../../training_results_20250705_165112/model_weights/best_model.pth",
        'processor_path': "/root/autodl-fs/blip-image-captioning-base/",
        'test_image_base': "../../../dataset/DeepFashion-MultiModal/selected_images/"
    }
    
    # Test data
    TEXT_QUERIES = [
        "red dress",
        "blue jeans", 
        "white shirt",
        "black jacket"
    ]
    
    # Dynamically find test images or use fallback
    test_images_dir = CONFIG['test_image_base']
    TEST_IMAGE_PATHS = []
    
    if os.path.exists(test_images_dir):
        # Get first few image files from the directory
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_files = [f for f in os.listdir(test_images_dir) 
                      if os.path.splitext(f)[1].lower() in image_extensions]
        
        for img_file in image_files[:4]:  # Use first 4 images for testing
            TEST_IMAGE_PATHS.append(os.path.join(test_images_dir, img_file))
    else:
        # Fallback to specific test image
        fallback_image = "../../../dataset/DeepFashion-MultiModal/selected_images/MEN-Denim-id_00000089-28_1_front.jpg"
        TEST_IMAGE_PATHS = [fallback_image] if os.path.exists(fallback_image) else []
    
    HYBRID_TEST_CASES = [
        {
            'image_path': TEST_IMAGE_PATHS[0] if TEST_IMAGE_PATHS else None,
            'text_query': "blue jeans",
            'alpha': 0.5
        },
        {
            'image_path': TEST_IMAGE_PATHS[0] if TEST_IMAGE_PATHS else None,
            'text_query': "casual wear", 
            'alpha': 0.7
        }
    ]
    
    # Initialize components
    client = initialize_milvus_connection(CONFIG['milvus_uri'], CONFIG['milvus_token'])
    if not client:
        return False
    
    model = load_embedding_model(CONFIG['model_path'], CONFIG['processor_path'])
    if not model:
        return False
    
    # Run test suites
    test_results = {}
    
    test_results['text_retrieval'] = test_text_retrieval(client, model, TEXT_QUERIES)
    test_results['image_retrieval'] = test_image_retrieval(client, model, TEST_IMAGE_PATHS)
    test_results['hybrid_retrieval'] = test_hybrid_retrieval(client, model, HYBRID_TEST_CASES)
    
    # Generate test report
    logging.info("\n" + "="*50)
    logging.info("📊 TEST SUMMARY REPORT")
    logging.info("="*50)
    
    all_passed = True
    for test_name, passed in test_results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        logging.info(f"{test_name.upper():<20} {status}")
        if not passed:
            all_passed = False
    
    if all_passed:
        logging.info("🎉 ALL TESTS PASSED! System is functioning correctly.")
    else:
        logging.warning("⚠️  Some tests failed. Please check the logs above.")
    
    return all_passed


def quick_test():
    """
    Legacy quick test function maintained for backward compatibility.
    Runs the comprehensive test suite with simplified output.
    """
    print("🔍 Quick Test Vector Retrieval Function")
    
    try:
        success = run_comprehensive_test_suite()
        if success:
            print("\n✅ All tests completed successfully!")
        else:
            print("\n❌ Some tests failed. Check logs for details.")
            
    except Exception as e:
        print(f"❌ Test execution failed: {e}")
        return False
    
    return True


if __name__ == "__main__":
    # Run the comprehensive test suite
    quick_test()