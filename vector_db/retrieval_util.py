"""
Vector Retrieval Utilities for Multimodal Fashion Search System

This module provides utility functions for vector-based retrieval operations
in the multimodal fashion search system, supporting text, image, and hybrid searches
using Milvus vector database.
"""

from pymilvus import MilvusClient, AnnSearchRequest, WeightedRanker
from typing import List, Dict, Any, Optional, Union
import numpy as np


def _build_filter_expression(gender: Optional[str] = None, 
                           product_type: Optional[str] = None) -> Optional[str]:
    """
    Build filter expression for Milvus queries based on gender and product type.
    
    Args:
        gender (Optional[str]): Gender filter condition (e.g., "Men", "Women")
        product_type (Optional[str]): Product type filter condition (e.g., "Denim", "Shorts")
    
    Returns:
        Optional[str]: Combined filter expression string, or None if no filters
    """
    filter_conditions = []
    
    if gender:
        filter_conditions.append(f'gender == "{gender}"')
    if product_type:
        filter_conditions.append(f'product_type == "{product_type}"')
    
    return " and ".join(filter_conditions) if filter_conditions else None


def search_text_embedding(client: MilvusClient, 
                         query_text_emb: np.ndarray, 
                         top_k: int = 5, 
                         collection_name: str = "fasion_multimodel_embedding",
                         gender: Optional[str] = None, 
                         product_type: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Search for similar fashion items using text embeddings in Milvus vector database.
    
    This function performs approximate nearest neighbor search on text embeddings
    to find fashion items that match the query text description.
    
    Args:
        client (MilvusClient): Initialized Milvus client instance
        query_text_emb (np.ndarray): Query text embedding vector of shape (256,)
        top_k (int, optional): Number of top results to return. Defaults to 5
        collection_name (str, optional): Name of the Milvus collection. Defaults to "fasion_multimodel_embedding"
        gender (Optional[str], optional): Filter by gender ("Men", "Women", etc.). Defaults to None
        product_type (Optional[str], optional): Filter by product type. Defaults to None
    
    Returns:
        List[Dict[str, Any]]: List of search results, each containing item metadata and similarity score
    
    Example:
        >>> results = search_text_embedding(client, text_embedding, top_k=10, gender="Women")
        >>> for result in results:
        ...     print(f"ID: {result['id']}, Score: {result['score']}")
    """
    # Build filter expression
    filter_expr = _build_filter_expression(gender, product_type)
    
    # Configure search parameters
    search_params = {
        "collection_name": collection_name,
        "data": [query_text_emb.tolist()],
        "anns_field": "text_embedding",
        "search_params": {"metric_type": "IP"},  # Inner Product similarity
        "limit": top_k,
        "output_fields": ["pk", "caption", "product_type", "gender"]
    }
    
    # Add filter if conditions specified
    if filter_expr:
        search_params["filter"] = filter_expr
    
    # Execute search and return results
    results = client.search(**search_params)
    return results[0]  # Return results for the first query


def search_image_embedding(client: MilvusClient, 
                          query_img_emb: np.ndarray, 
                          top_k: int = 5, 
                          collection_name: str = "fasion_multimodel_embedding",
                          gender: Optional[str] = None, 
                          product_type: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Search for similar fashion items using image embeddings in Milvus vector database.
    
    This function performs visual similarity search on image embeddings
    to find fashion items that visually match the query image.
    
    Args:
        client (MilvusClient): Initialized Milvus client instance
        query_img_emb (np.ndarray): Query image embedding vector of shape (256,)
        top_k (int, optional): Number of top results to return. Defaults to 5
        collection_name (str, optional): Name of the Milvus collection. Defaults to "fasion_multimodel_embedding"
        gender (Optional[str], optional): Filter by gender. Defaults to None
        product_type (Optional[str], optional): Filter by product type. Defaults to None
    
    Returns:
        List[Dict[str, Any]]: List of search results with metadata and similarity scores
    
    Example:
        >>> results = search_image_embedding(client, img_embedding, top_k=5, product_type="Shirts")
        >>> for result in results:
        ...     print(f"Product: {result['entity']['caption']}")
    """
    # Build filter expression
    filter_expr = _build_filter_expression(gender, product_type)
    
    # Configure search parameters
    search_params = {
        "collection_name": collection_name,
        "data": [query_img_emb.tolist()],
        "anns_field": "image_embedding",
        "search_params": {"metric_type": "IP"},  # Inner Product similarity
        "limit": top_k,
        "output_fields": ["pk", "caption", "product_type", "gender"]
    }
    
    # Add filter if conditions specified
    if filter_expr:
        search_params["filter"] = filter_expr
    
    # Execute search and return results
    results = client.search(**search_params)
    return results[0]  # Return results for the first query


def hybrid_search_weighted(client: MilvusClient,
                          query_img_emb: Optional[np.ndarray],
                          query_text_emb: np.ndarray,
                          alpha: float = 0.5,
                          top_k: int = 5,
                          collection_name: str = "fasion_multimodel_embedding",
                          gender: Optional[str] = None,
                          product_type: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Perform hybrid multimodal search using weighted combination of text and image embeddings.
    
    This function implements official Milvus WeightedRanker for combining text and image
    similarity scores using weighted fusion strategy.
    
    Args:
        client (MilvusClient): Initialized Milvus client instance
        query_img_emb (Optional[np.ndarray]): Query image embedding vector, or None for text-only
        query_text_emb (np.ndarray): Query text embedding vector
        alpha (float, optional): Weight for text embedding (0.0-1.0). Image weight = 1-alpha. Defaults to 0.5
        top_k (int, optional): Number of top results to return. Defaults to 5
        collection_name (str, optional): Name of the Milvus collection. Defaults to "fasion_multimodel_embedding"
        gender (Optional[str], optional): Filter by gender. Defaults to None
        product_type (Optional[str], optional): Filter by product type. Defaults to None
    
    Returns:
        List[Dict[str, Any]]: List of hybrid search results with metadata and combined scores
    
    Raises:
        ValueError: If both query_img_emb and query_text_emb are None
    
    Example:
        >>> results = hybrid_search_weighted(client, img_emb, text_emb, alpha=0.7, top_k=10)
        >>> print(f"Found {len(results)} hybrid search results")
    
    Note:
        Uses Milvus official WeightedRanker for score fusion: final_score = alpha*text_score + (1-alpha)*image_score
    """
    if query_text_emb is None and query_img_emb is None:
        raise ValueError("At least one of query_img_emb or query_text_emb must be provided")
    
    # Build filter expression
    filter_expr = _build_filter_expression(gender, product_type)
    
    # Text dense vector search request
    dense_param = {
        "data": [query_text_emb.tolist()],
        "anns_field": "text_embedding",
        "param": {"nprobe": 10},  # Search parameter for IVF indexes
        "limit": top_k * 2,  # Get more candidates for re-ranking
        "expr": filter_expr
    }
    request_dense = AnnSearchRequest(**dense_param)
    
    # Prepare search requests list
    search_requests = [request_dense]
    
    # Add image search request if image embedding provided
    if query_img_emb is not None:
        image_param = {
            "data": [query_img_emb.tolist()],
            "anns_field": "image_embedding",
            "param": {"nprobe": 10},
            "limit": top_k * 2,
            "expr": filter_expr
        }
        request_image = AnnSearchRequest(**image_param)
        search_requests.append(request_image)
    
    # Configure weighted ranker for score fusion
    # alpha: text weight, 1-alpha: image weight
    reranker = WeightedRanker(alpha, 1 - alpha)
    
    # Execute hybrid search with weighted ranking
    results = client.hybrid_search(
        collection_name=collection_name,
        reqs=search_requests,
        ranker=reranker,
        limit=top_k,
        output_fields=["pk", "caption", "product_type", "gender"]
    )
    
    return results[0]  # Return fused results for the first query


# Maintain backward compatibility with existing imports
__all__ = [
    'search_text_embedding',
    'search_image_embedding', 
    'hybrid_search_weighted'
]