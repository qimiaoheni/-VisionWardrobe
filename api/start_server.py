#!/usr/bin/env python3
"""
API Server Startup Script for Multimodal Fashion Retrieval System

This script is responsible for starting the FastAPI server for the multimodal
fashion retrieval system. It configures the server settings, handles path
configurations, and provides startup information.
"""

import uvicorn
import sys
import os
import logging
from pathlib import Path
from typing import Optional


def setup_logging() -> logging.Logger:
    """
    Configure logging settings for the server startup.
    
    Returns:
        logging.Logger: Configured logger instance
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    return logging.getLogger(__name__)


def validate_environment() -> bool:
    """
    Validate that required environment and dependencies are available.
    
    Returns:
        bool: True if environment is valid, False otherwise
    """
    try:
        # Check if required modules can be imported
        import uvicorn
        from main import app  # This will validate the main application
        
        # Check if project path exists
        project_path = '/root/autodl-tmp/multimodel_fasion_retrieval'
        if not os.path.exists(project_path):
            logging.error(f"Project path not found: {project_path}")
            return False
            
        return True
        
    except ImportError as e:
        logging.error(f"Import error: {e}")
        return False
    except Exception as e:
        logging.error(f"Environment validation failed: {e}")
        return False


def get_server_config() -> dict:
    """
    Get server configuration parameters.
    
    Returns:
        dict: Server configuration dictionary
    """
    return {
        "app": "main:app",
        "host": "0.0.0.0",  # Bind to all interfaces
        "port": 8000,
        "reload": True,     # Enable auto-reload for development
        "log_level": "info",
        "workers": 1,       # Single worker for development
        "access_log": True  # Enable access logging
    }


def print_startup_info() -> None:
    """
    Print server startup information and available endpoints.
    """
    print("=" * 60)
    print("🚀 Multimodal Fashion Retrieval API Server")
    print("=" * 60)
    print("📍 Server Information:")
    print(f"   - Host: 0.0.0.0")
    print(f"   - Port: 8000")
    print(f"   - Environment: Development")
    print(f"   - Auto-reload: Enabled")
    print()
    print("📍 Available Endpoints:")
    print("   - API Documentation: http://localhost:8000/docs")
    print("   - Redoc Documentation: http://localhost:8000/redoc")
    print("   - Health Check: http://localhost:8000/api/health")
    print("   - OpenAPI Schema: http://localhost:8000/openapi.json")
    print()
    print("📍 Features:")
    print("   - Text-based fashion search")
    print("   - Image-based similarity search")
    print("   - Hybrid multimodal retrieval")
    print("   - Real-time weight adjustment")
    print("=" * 60)
    print("📝 Starting server... (Press Ctrl+C to stop)")
    print()


def main() -> None:
    """
    Main execution function for starting the API server.
    """
    logger = setup_logging()
    
    try:
        # Add project root to Python path
        project_root = '/root/autodl-tmp/multimodel_fasion_retrieval'
        sys.path.insert(0, project_root)
        
        # Validate environment before starting
        logging.info("Validating server environment...")
        if not validate_environment():
            logging.error("Environment validation failed. Exiting.")
            sys.exit(1)
        
        # Display startup information
        print_startup_info()
        
        # Get server configuration
        config = get_server_config()
        
        # Start the server
        logging.info(f"Starting server on {config['host']}:{config['port']}")
        uvicorn.run(**config)
        
    except KeyboardInterrupt:
        logging.info("Server shutdown requested by user")
    except Exception as e:
        logging.error(f"Failed to start server: {e}")
        sys.exit(1)
    finally:
        logging.info("Server shutdown complete")


if __name__ == "__main__":
    main()