#!/usr/bin/env python3
"""
Multimodal Fashion Retrieval API

A FastAPI-based RESTful service providing text, image, and hybrid search capabilities
for fashion items using multimodal embeddings and vector similarity search.
"""

import os
import sys
import uuid
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Form, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.openapi.docs import get_swagger_ui_html
from pymilvus import MilvusClient
import uvicorn

# Add project root to Python path
sys.path.append('/root/autodl-tmp/multimodel_fasion_retrieval')

from data_embedding.model_vectorization import FashionEmbeddingModel
from vector_db.retrieval_util import (
    search_text_embedding, 
    search_image_embedding, 
    hybrid_search_weighted
)


# Configuration Constants
class Config:
    """Application configuration settings."""
    
    # Milvus Vector Database Configuration
    MILVUS_URI = "https://in03-338d6950a393b2c.serverless.gcp-us-west1.cloud.zilliz.com"
    MILVUS_TOKEN = "xxxx"
    COLLECTION_NAME = "fasion_multimodel_embedding"
    
    # Model Paths
    MODEL_PATH = "/root/autodl-fs/training_results_20250705_165112/model_weights/best_model.pth"
    PROCESSOR_PATH = "/root/autodl-fs/blip-image-captioning-base/"
    
    # File System Paths
    UPLOAD_DIR = "uploads"
    IMAGES_DIR = "../../dataset/DeepFashion-MultiModal/selected_images"
    
    # API Settings
    HOST = "0.0.0.0"
    PORT = 8000
    RELOAD = True
    LOG_LEVEL = "info"
    
    # CORS Settings
    ALLOWED_ORIGINS = ["*"]
    ALLOWED_METHODS = ["*"]
    ALLOWED_HEADERS = ["*"]


# Initialize FastAPI application
app = FastAPI(
    title="Multimodal Fashion Retrieval API",
    description="RESTful service for text, image, and hybrid search of fashion items using multimodal embeddings",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc"
)

# Configure CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=Config.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=Config.ALLOWED_METHODS,
    allow_headers=Config.ALLOWED_HEADERS,
)

# Global application state
class AppState:
    """Application state management."""
    
    def __init__(self):
        self.milvus_client: Optional[MilvusClient] = None
        self.embedding_model: Optional[FashionEmbeddingModel] = None
        self.is_initialized: bool = False

app_state = AppState()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('api_service.log')
    ]
)
logger = logging.getLogger(__name__)

# Ensure upload directory exists
os.makedirs(Config.UPLOAD_DIR, exist_ok=True)

# Mount static files directory for image serving
app.mount("/images", StaticFiles(directory=Config.IMAGES_DIR), name="images")


def initialize_services() -> None:
    """
    Initialize Milvus client and embedding model.
    
    Raises:
        Exception: If initialization fails for any service
    """
    try:
        # Initialize Milvus client
        app_state.milvus_client = MilvusClient(
            uri=Config.MILVUS_URI,
            token=Config.MILVUS_TOKEN
        )
        logger.info("✅ Milvus client initialized successfully")
        
        # Initialize embedding model
        app_state.embedding_model = FashionEmbeddingModel(
            Config.MODEL_PATH, 
            Config.PROCESSOR_PATH
        )
        logger.info("✅ Embedding model loaded successfully")
        
        app_state.is_initialized = True
        logger.info("🎉 All services initialized successfully")
        
    except Exception as e:
        logger.error(f"❌ Service initialization failed: {str(e)}")
        raise


@app.on_event("startup")
async def startup_event():
    """Initialize services on application startup."""
    try:
        initialize_services()
    except Exception as e:
        logger.critical(f"Application startup failed: {str(e)}")
        raise


@app.get("/", include_in_schema=False)
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Multimodal Fashion Retrieval API",
        "version": "1.0.0",
        "status": "operational" if app_state.is_initialized else "initializing",
        "documentation": "/api/docs",
        "endpoints": {
            "health_check": "/api/health",
            "text_search": "/api/search/text",
            "image_search": "/api/search/image", 
            "hybrid_search": "/api/search/hybrid"
        }
    }


@app.get("/api/health", tags=["Monitoring"])
async def health_check():
    """
    Health check endpoint for service monitoring.
    
    Returns:
        JSONResponse: Service health status and component states
    """
    try:
        if not app_state.is_initialized:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Services are still initializing"
            )
        
        # Check Milvus connection
        if app_state.milvus_client is None:
            raise Exception("Milvus client not available")
        
        # Check model availability
        if app_state.embedding_model is None:
            raise Exception("Embedding model not available")
        
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "status": "healthy",
                "service": "multimodal_fashion_retrieval",
                "version": "1.0.0",
                "components": {
                    "milvus_database": "connected",
                    "embedding_model": "loaded",
                    "api_service": "operational"
                }
            }
        )
        
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Service unhealthy: {str(e)}"
        )


def validate_file_upload(file: UploadFile) -> None:
    """
    Validate uploaded file for supported types and size.
    
    Args:
        file (UploadFile): Uploaded file to validate
    
    Raises:
        HTTPException: If file validation fails
    """
    # Check file type
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only image files are supported (JPEG, PNG, etc.)"
        )
    
    # Check file size (max 10MB)
    max_size = 10 * 1024 * 1024  # 10MB
    file.file.seek(0, 2)  # Seek to end to get size
    file_size = file.file.tell()
    file.file.seek(0)  # Reset file pointer
    
    if file_size > max_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File too large. Maximum size is 10MB, got {file_size} bytes"
        )


def format_search_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Format search results with consistent structure.
    
    Args:
        results (List[Dict]): Raw search results from Milvus
    
    Returns:
        List[Dict]: Formatted results with standardized fields
    """
    formatted_results = []
    
    for result in results:
        image_id = result.get("pk", "unknown")
        formatted_results.append({
            "id": image_id,
            "caption": result.get("caption", ""),
            "product_type": result.get("product_type", ""),
            "gender": result.get("gender", ""),
            "similarity_score": float(result.get("distance", 0.0)),
            "image_url": f"/images/{image_id}.jpg",
            "metadata": {
                "product_type": result.get("product_type", ""),
                "gender": result.get("gender", "")
            }
        })
    
    return formatted_results


@app.post("/api/search/text", tags=["Search"])
async def text_search(
    query: str = Form(..., description="Text query for fashion item search", example="red dress with floral pattern"),
    top_k: int = Form(5, description="Number of results to return", ge=1, le=100),
    gender: Optional[str] = Form(None, description="Filter by gender (Men, Women, etc.)"),
    product_type: Optional[str] = Form(None, description="Filter by product type (Dress, Shirt, etc.)")
):
    """
    Perform text-based search for fashion items.
    
    Encodes the text query into embedding space and retrieves similar fashion items
    based on textual descriptions using vector similarity search.
    
    Args:
        query (str): Text description of desired fashion item
        top_k (int): Maximum number of results to return (1-100)
        gender (Optional[str]): Gender filter for results
        product_type (Optional[str]): Product type filter for results
    
    Returns:
        JSONResponse: Search results with metadata and similarity scores
    
    Raises:
        HTTPException: If search operation fails or services are unavailable
    """
    try:
        # Validate service availability
        if not app_state.is_initialized or app_state.embedding_model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Search service not available"
            )
        
        logger.info(f"Text search request: '{query}' with filters gender={gender}, product_type={product_type}")
        
        # Encode text query
        query_embedding = app_state.embedding_model.encode_text(query)
        
        # Perform vector search
        raw_results = search_text_embedding(
            client=app_state.milvus_client,
            query_text_emb=query_embedding,
            top_k=top_k,
            collection_name=Config.COLLECTION_NAME,
            gender=gender,
            product_type=product_type
        )
        
        # Format results
        formatted_results = format_search_results(raw_results)
        
        logger.info(f"Text search completed: found {len(formatted_results)} results")
        
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "success": True,
                "search_type": "text",
                "query": query,
                "filters": {
                    "gender": gender,
                    "product_type": product_type
                },
                "total_results": len(formatted_results),
                "results": formatted_results
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Text search failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Text search operation failed: {str(e)}"
        )


@app.post("/api/search/image", tags=["Search"])
async def image_search(
    file: UploadFile = File(..., description="Image file for visual similarity search"),
    top_k: int = Form(5, description="Number of results to return", ge=1, le=100),
    gender: Optional[str] = Form(None, description="Filter by gender"),
    product_type: Optional[str] = Form(None, description="Filter by product type")
):
    """
    Perform image-based search for fashion items.
    
    Encodes the uploaded image into embedding space and retrieves visually similar
    fashion items using vector similarity search based on visual features.
    
    Args:
        file (UploadFile): Image file for visual search
        top_k (int): Maximum number of results to return (1-100)
        gender (Optional[str]): Gender filter for results
        product_type (Optional[str]): Product type filter for results
    
    Returns:
        JSONResponse: Search results with metadata and similarity scores
    """
    try:
        # Validate service availability
        if not app_state.is_initialized or app_state.embedding_model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Search service not available"
            )
        
        # Validate uploaded file
        validate_file_upload(file)
        
        logger.info(f"Image search request: {file.filename} with filters gender={gender}, product_type={product_type}")
        
        # Create temporary file for processing
        file_extension = Path(file.filename).suffix.lower()
        temp_filename = f"{uuid.uuid4()}{file_extension}"
        temp_file_path = os.path.join(Config.UPLOAD_DIR, temp_filename)
        
        try:
            # Save uploaded file temporarily
            with open(temp_file_path, "wb") as buffer:
                content = await file.read()
                buffer.write(content)
            
            # Encode image
            query_embedding = app_state.embedding_model.encode_image(temp_file_path)
            
            # Perform vector search
            raw_results = search_image_embedding(
                client=app_state.milvus_client,
                query_img_emb=query_embedding,
                top_k=top_k,
                collection_name=Config.COLLECTION_NAME,
                gender=gender,
                product_type=product_type
            )
            
            # Format results
            formatted_results = format_search_results(raw_results)
            
            logger.info(f"Image search completed: found {len(formatted_results)} results")
            
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={
                    "success": True,
                    "search_type": "image",
                    "filename": file.filename,
                    "filters": {
                        "gender": gender,
                        "product_type": product_type
                    },
                    "total_results": len(formatted_results),
                    "results": formatted_results
                }
            )
            
        finally:
            # Clean up temporary file
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Image search failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Image search operation failed: {str(e)}"
        )


@app.post("/api/search/hybrid", tags=["Search"])
async def hybrid_search(
    text_query: str = Form(..., description="Text query for hybrid search"),
    file: UploadFile = File(..., description="Image file for hybrid search"),
    alpha: float = Form(0.5, description="Text weight (0.0-1.0), image weight = 1-alpha", ge=0.0, le=1.0),
    top_k: int = Form(5, description="Number of results to return", ge=1, le=100),
    gender: Optional[str] = Form(None, description="Filter by gender"),
    product_type: Optional[str] = Form(None, description="Filter by product type")
):
    """
    Perform hybrid search combining text and image modalities.
    
    Combines text and image embeddings using weighted fusion to retrieve fashion items
    that match both the textual description and visual appearance.
    
    Args:
        text_query (str): Text description for search
        file (UploadFile): Image file for visual search
        alpha (float): Weight for text modality (0.0-1.0), image weight is 1-alpha
        top_k (int): Maximum number of results to return (1-100)
        gender (Optional[str]): Gender filter for results
        product_type (Optional[str]): Product type filter for results
    
    Returns:
        JSONResponse: Hybrid search results with metadata and combined scores
    """
    try:
        # Validate service availability
        if not app_state.is_initialized or app_state.embedding_model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Search service not available"
            )
        
        # Validate uploaded file
        validate_file_upload(file)
        
        logger.info(f"Hybrid search request: '{text_query}' + {file.filename} with alpha={alpha}")
        
        # Create temporary file for processing
        file_extension = Path(file.filename).suffix.lower()
        temp_filename = f"{uuid.uuid4()}{file_extension}"
        temp_file_path = os.path.join(Config.UPLOAD_DIR, temp_filename)
        
        try:
            # Save uploaded file temporarily
            with open(temp_file_path, "wb") as buffer:
                content = await file.read()
                buffer.write(content)
            
            # Encode both modalities
            text_embedding = app_state.embedding_model.encode_text(text_query)
            image_embedding = app_state.embedding_model.encode_image(temp_file_path)
            
            # Perform hybrid search
            raw_results = hybrid_search_weighted(
                client=app_state.milvus_client,
                query_img_emb=image_embedding,
                query_text_emb=text_embedding,
                alpha=alpha,
                top_k=top_k,
                collection_name=Config.COLLECTION_NAME,
                gender=gender,
                product_type=product_type
            )
            
            # Format results
            formatted_results = format_search_results(raw_results)
            
            logger.info(f"Hybrid search completed: found {len(formatted_results)} results")
            
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={
                    "success": True,
                    "search_type": "hybrid",
                    "text_query": text_query,
                    "filename": file.filename,
                    "weights": {
                        "text_alpha": alpha,
                        "image_beta": 1.0 - alpha
                    },
                    "filters": {
                        "gender": gender,
                        "product_type": product_type
                    },
                    "total_results": len(formatted_results),
                    "results": formatted_results
                }
            )
            
        finally:
            # Clean up temporary file
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Hybrid search failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Hybrid search operation failed: {str(e)}"
        )


@app.get("/api/docs", include_in_schema=False)
async def custom_swagger_ui():
    """Custom Swagger UI endpoint."""
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=app.title + " - Swagger UI",
        oauth2_redirect_url=app.swagger_ui_oauth2_redirect_url
    )


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=Config.HOST,
        port=Config.PORT,
        reload=Config.RELOAD,
        log_level=Config.LOG_LEVEL
    )