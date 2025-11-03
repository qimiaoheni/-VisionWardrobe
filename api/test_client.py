#!/usr/bin/env python3
"""
API Test Client for Multimodal Fashion Retrieval System

This script provides comprehensive testing for the multimodal fashion retrieval API endpoints.
It tests health checks, text search, image search, and hybrid search functionalities.
"""

import requests
import json
import os
import sys
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass


@dataclass
class TestConfig:
    """Configuration class for API test parameters."""
    base_url: str = "http://localhost:8000"
    test_image_path: str = "../../../dataset/DeepFashion-MultiModal/selected_images/MEN-Denim-id_00000089-28_1_front.jpg"
    timeout: int = 30  # Request timeout in seconds


class APITestClient:
    """
    API Test Client for multimodal fashion retrieval system.
    
    This class provides methods to test all API endpoints including
    health checks, text search, image search, and hybrid search.
    """
    
    def __init__(self, config: TestConfig):
        """
        Initialize the API test client.
        
        Args:
            config (TestConfig): Configuration parameters for testing
        """
        self.config = config
        self.logger = self._setup_logging()
        self.session = requests.Session()
        self.test_results = []
    
    def _setup_logging(self) -> logging.Logger:
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[logging.StreamHandler(sys.stdout)]
        )
        return logging.getLogger(__name__)
    
    def _validate_test_image(self) -> bool:
        """
        Validate that the test image file exists.
        
        Returns:
            bool: True if image exists and is accessible
        """
        image_path = Path(self.config.test_image_path)
        
        if not image_path.exists():
            self.logger.error(f"Test image not found: {image_path}")
            return False
        
        if not image_path.is_file():
            self.logger.error(f"Test image path is not a file: {image_path}")
            return False
        
        self.logger.info(f"Test image validated: {image_path}")
        return True
    
    def _make_request(self, method: str, endpoint: str, **kwargs) -> Optional[requests.Response]:
        """
        Make HTTP request with error handling.
        
        Args:
            method (str): HTTP method (get, post, etc.)
            endpoint (str): API endpoint path
            **kwargs: Additional arguments for requests
            
        Returns:
            Optional[requests.Response]: Response object or None if failed
        """
        url = f"{self.config.base_url}{endpoint}"
        
        try:
            response = self.session.request(method, url, timeout=self.config.timeout, **kwargs)
            return response
        except requests.exceptions.ConnectionError:
            self.logger.error(f"Connection error: Cannot connect to {url}")
        except requests.exceptions.Timeout:
            self.logger.error(f"Request timeout: {url} exceeded {self.config.timeout}s")
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Request failed: {e}")
        
        return None
    
    def test_health_check(self) -> bool:
        """
        Test API health check endpoint.
        
        Returns:
            bool: True if health check passes, False otherwise
        """
        self.logger.info("Testing health check endpoint...")
        
        response = self._make_request("GET", "/api/health")
        if not response:
            return False
        
        success = response.status_code == 200
        status = "PASS" if success else "FAIL"
        
        self.logger.info(f"Health check {status}: Status {response.status_code}")
        
        if success:
            health_data = response.json()
            self.logger.info(f"Health response: {health_data}")
        
        self.test_results.append(("Health Check", success, response.status_code))
        return success
    
    def test_text_search(self, query: str = "red dress", top_k: int = 3, 
                        gender: str = "women", product_type: str = "dress") -> bool:
        """
        Test text-based search functionality.
        
        Args:
            query (str): Text query for search
            top_k (int): Number of results to return
            gender (str): Gender filter
            product_type (str): Product type filter
            
        Returns:
            bool: True if text search test passes
        """
        self.logger.info("Testing text search endpoint...")
        
        payload = {
            "query": query,
            "top_k": top_k,
            "gender": gender,
            "product_type": product_type
        }
        
        response = self._make_request("POST", "/api/search/text", json=payload)
        if not response:
            return False
        
        success = response.status_code == 200
        status = "PASS" if success else "FAIL"
        
        self.logger.info(f"Text search {status}: Status {response.status_code}")
        
        if success:
            result = response.json()
            self.logger.info(f"Query: {result.get('query', 'N/A')}")
            self.logger.info(f"Results found: {result.get('total_results', 0)}")
            
            # Log first result details
            results = result.get('results', [])
            if results:
                first_result = results[0]
                self.logger.info(f"First result ID: {first_result.get('id', 'N/A')}")
                self.logger.info(f"First result similarity: {first_result.get('similarity', 'N/A')}")
        else:
            self.logger.error(f"Text search failed: {response.text}")
        
        self.test_results.append(("Text Search", success, response.status_code))
        return success
    
    def test_image_search(self, top_k: int = 3, gender: str = "men", 
                         product_type: str = "jeans") -> bool:
        """
        Test image-based search functionality.
        
        Args:
            top_k (int): Number of results to return
            gender (str): Gender filter
            product_type (str): Product type filter
            
        Returns:
            bool: True if image search test passes
        """
        self.logger.info("Testing image search endpoint...")
        
        if not self._validate_test_image():
            self.test_results.append(("Image Search", False, "Image not found"))
            return False
        
        try:
            with open(self.config.test_image_path, "rb") as image_file:
                files = {"file": image_file}
                data = {
                    "top_k": top_k,
                    "gender": gender,
                    "product_type": product_type
                }
                
                response = self._make_request("POST", "/api/search/image", files=files, data=data)
                if not response:
                    return False
                
                success = response.status_code == 200
                status = "PASS" if success else "FAIL"
                
                self.logger.info(f"Image search {status}: Status {response.status_code}")
                
                if success:
                    result = response.json()
                    self.logger.info(f"Filename: {result.get('filename', 'N/A')}")
                    self.logger.info(f"Results found: {result.get('total_results', 0)}")
                else:
                    self.logger.error(f"Image search failed: {response.text}")
                
                self.test_results.append(("Image Search", success, response.status_code))
                return success
                
        except IOError as e:
            self.logger.error(f"Failed to read test image: {e}")
            self.test_results.append(("Image Search", False, "File read error"))
            return False
    
    def test_hybrid_search(self, text_query: str = "blue jeans", alpha: float = 0.6,
                          top_k: int = 3, gender: str = "men", 
                          product_type: str = "jeans") -> bool:
        """
        Test hybrid (text + image) search functionality.
        
        Args:
            text_query (str): Text query for hybrid search
            alpha (float): Weight parameter for text vs image (0.0-1.0)
            top_k (int): Number of results to return
            gender (str): Gender filter
            product_type (str): Product type filter
            
        Returns:
            bool: True if hybrid search test passes
        """
        self.logger.info("Testing hybrid search endpoint...")
        
        if not self._validate_test_image():
            self.test_results.append(("Hybrid Search", False, "Image not found"))
            return False
        
        try:
            with open(self.config.test_image_path, "rb") as image_file:
                files = {"file": image_file}
                data = {
                    "text_query": text_query,
                    "alpha": alpha,
                    "top_k": top_k,
                    "gender": gender,
                    "product_type": product_type
                }
                
                response = self._make_request("POST", "/api/search/hybrid", files=files, data=data)
                if not response:
                    return False
                
                success = response.status_code == 200
                status = "PASS" if success else "FAIL"
                
                self.logger.info(f"Hybrid search {status}: Status {response.status_code}")
                
                if success:
                    result = response.json()
                    self.logger.info(f"Text query: {result.get('text_query', 'N/A')}")
                    self.logger.info(f"Alpha weight: {result.get('alpha', 'N/A')}")
                    self.logger.info(f"Results found: {result.get('total_results', 0)}")
                else:
                    self.logger.error(f"Hybrid search failed: {response.text}")
                
                self.test_results.append(("Hybrid Search", success, response.status_code))
                return success
                
        except IOError as e:
            self.logger.error(f"Failed to read test image: {e}")
            self.test_results.append(("Hybrid Search", False, "File read error"))
            return False
    
    def print_test_summary(self) -> None:
        """Print comprehensive test results summary."""
        print("\n" + "="*60)
        print("🧪 API TEST SUMMARY")
        print("="*60)
        
        passed = sum(1 for _, success, _ in self.test_results if success)
        total = len(self.test_results)
        
        print(f"📊 Overall Results: {passed}/{total} tests passed")
        print("-"*60)
        
        for test_name, success, status in self.test_results:
            status_icon = "✅" if success else "❌"
            status_text = "PASS" if success else "FAIL"
            print(f"{status_icon} {test_name}: {status_text} (Status: {status})")
        
        print("="*60)
        
        if passed == total:
            print("🎉 All tests passed! API is functioning correctly.")
        else:
            print("⚠️  Some tests failed. Please check the logs for details.")
    
    def run_all_tests(self) -> bool:
        """
        Execute all API tests in sequence.
        
        Returns:
            bool: True if all tests pass, False otherwise
        """
        self.logger.info("Starting comprehensive API test suite...")
        
        # Run health check first
        if not self.test_health_check():
            self.logger.error("Health check failed. API may not be running.")
            self.print_test_summary()
            return False
        
        # Run functional tests
        self.test_text_search()
        self.test_image_search()
        self.test_hybrid_search()
        
        # Print summary
        self.print_test_summary()
        
        # Return overall success
        return all(success for _, success, _ in self.test_results)


def main():
    """Main execution function for API testing."""
    # Initialize configuration
    config = TestConfig()
    
    # Create test client
    test_client = APITestClient(config)
    
    # Run all tests
    success = test_client.run_all_tests()
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()