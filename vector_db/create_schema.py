#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Database Schema Creation Script for Multimodal Fashion Retrieval System

This script creates the necessary collection schema in Milvus vector database
for storing fashion item embeddings and metadata.
"""

import os
import logging
from typing import Dict, Any, Optional
from pymilvus import MilvusClient, DataType


def setup_logging() -> logging.Logger:
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler()]
    )
    return logging.getLogger(__name__)


def initialize_milvus_client(uri: str, token: str) -> Optional[MilvusClient]:
    """
    Initialize and return Milvus client connection.
    
    Args:
        uri (str): Milvus cloud URI
        token (str): Authentication token
    
    Returns:
        Optional[MilvusClient]: Initialized client instance or None if failed
    """
    try:
        client = MilvusClient(uri=uri, token=token)
        logging.info("Successfully connected to Milvus database")
        return client
    except Exception as e:
        logging.error(f"Failed to connect to Milvus: {str(e)}")
        return None


def create_collection_schema() -> Any:
    """
    Create and configure the collection schema for fashion multimodal data.
    
    Returns:
        The created schema object
    """
    # Create base schema with auto_id disabled (we'll use custom primary keys)
    schema = MilvusClient.create_schema(auto_id=False)
    
    # Add primary key field (image ID)
    schema.add_field(
        field_name="pk",
        datatype=DataType.VARCHAR,
        is_primary=True,
        max_length=100,
        description="Primary key - image identifier"
    )
    
    # Add image embedding vector field
    schema.add_field(
        field_name="image_embedding",
        datatype=DataType.FLOAT_VECTOR,
        dim=256,
        description="Image feature embedding vector"
    )
    
    # Add text embedding vector field
    schema.add_field(
        field_name="text_embedding",
        datatype=DataType.FLOAT_VECTOR,
        dim=256,
        description="Text feature embedding vector"
    )
    
    # Add gender metadata field
    schema.add_field(
        field_name="gender",
        datatype=DataType.VARCHAR,
        max_length=200,
        description="Gender category (Men/Women/Unisex)"
    )
    
    # Add product type metadata field
    schema.add_field(
        field_name="product_type",
        datatype=DataType.VARCHAR,
        max_length=200,
        description="Product type category"
    )
    
    # Add caption field with text analysis capabilities
    analyzer_params = {"type": "english"}
    schema.add_field(
        field_name="caption",
        datatype=DataType.VARCHAR,
        max_length=2000,
        enable_analyzer=True,
        analyzer_params=analyzer_params,
        enable_match=True,
        description="Fashion item description text"
    )
    
    logging.info("Collection schema created successfully")
    return schema


def create_index_parameters(client: MilvusClient) -> Any:
    """
    Create index parameters for optimal search performance.
    
    Args:
        client (MilvusClient): Initialized Milvus client
    
    Returns:
        Configured index parameters
    """
    index_params = client.prepare_index_params()
    
    # Index for primary key (required)
    index_params.add_index(field_name="pk")
    
    # Index for image embeddings with Inner Product similarity
    index_params.add_index(
        field_name="image_embedding", 
        index_type="AUTOINDEX",
        metric_type="IP"  # Inner Product for cosine similarity
    )
    
    # Index for text embeddings with Inner Product similarity
    index_params.add_index(
        field_name="text_embedding", 
        index_type="AUTOINDEX",
        metric_type="IP"  # Inner Product for cosine similarity
    )
    
    logging.info("Index parameters configured successfully")
    return index_params


def create_collection(client: MilvusClient, collection_name: str = "fasion_multimodel_embedding") -> bool:
    """
    Create the complete collection with schema and indexes.
    
    Args:
        client (MilvusClient): Initialized Milvus client
        collection_name (str): Name for the new collection
    
    Returns:
        bool: True if creation was successful, False otherwise
    """
    try:
        # Check if collection already exists
        if client.has_collection(collection_name):
            logging.warning(f"Collection '{collection_name}' already exists")
            response = input("Do you want to delete and recreate it? (y/n): ")
            if response.lower() == 'y':
                client.drop_collection(collection_name)
                logging.info(f"Dropped existing collection: {collection_name}")
            else:
                logging.info("Keeping existing collection")
                return True
        
        # Create schema
        schema = create_collection_schema()
        
        # Create index parameters
        index_params = create_index_parameters(client)
        
        # Create the collection
        client.create_collection(
            collection_name=collection_name,
            schema=schema,
            index_params=index_params
        )
        
        logging.info(f"Successfully created collection: {collection_name}")
        
        # Display collection information
        collection_info = client.describe_collection(collection_name)
        logging.info(f"Collection schema: {collection_info.schema}")
        
        return True
        
    except Exception as e:
        logging.error(f"Failed to create collection: {str(e)}")
        return False


def main():
    """Main execution function."""
    logger = setup_logging()
    
    # Configuration - in production, these should be environment variables
    MILVUS_URI = "https://in03-338d6950a393b2c.serverless.gcp-uswest1.cloud.zilliz.com"
    MILVUS_TOKEN = "xxxxx"  # Replace with actual token or use environment variable
    COLLECTION_NAME = "fasion_multimodel_embedding"
    
    logging.info("Starting database schema creation...")
    
    # Initialize Milvus client
    client = initialize_milvus_client(MILVUS_URI, MILVUS_TOKEN)
    if not client:
        logging.error("Failed to initialize Milvus client. Exiting.")
        return
    
    # Create the collection
    success = create_collection(client, COLLECTION_NAME)
    
    if success:
        logging.info("Database schema creation completed successfully!")
    else:
        logging.error("Database schema creation failed!")
    
    # Close connection
    try:
        client.close()
        logging.info("Database connection closed")
    except:
        pass


if __name__ == "__main__":
    main()