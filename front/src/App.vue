<!--
App.vue - Main Application Component for Multimodal Fashion Retrieval System

This is the root component of the fashion retrieval application that manages:
- Search history and results display
- Image upload and preview functionality
- API communication with the backend
- User interface state management

Features:
- Multi-modal search (text, image, hybrid)
- Search history with individual result management
- Real-time image preview
- Responsive grid layout for results display
- Loading states and error handling

-->

<script setup>
import { ref, reactive, nextTick } from 'vue'
import ProductCard from './components/ProductCard.vue'
import ControlPanel from './components/ControlPanel.vue'
import { ElImageViewer } from 'element-plus'
import axios from 'axios'

/**
 * Application Configuration
 */
const API_BASE_URL = 'http://localhost:8000' // Backend API base URL

/**
 * Reactive State Management
 */

// Search history array storing all search sessions
const searchHistory = ref([])

// Loading state for search operations
const loading = ref(false)

// Current search type: 'text', 'image', or 'hybrid'
const searchType = ref('hybrid')

// Uploaded image file and its URL for preview
const uploadedImage = ref(null)
const uploadedImageUrl = ref('')

// Image viewer state for full-screen image preview
const imageViewerVisible = ref(false)
const imageViewerUrl = ref('')

// Reference to history content container for auto-scrolling
const historyContent = ref(null)

/**
 * Search filters and configuration
 */
const filters = reactive({
  gender: '',                    // Gender filter: 'MEN', 'WOMEN', or empty for all
  productType: '不限商品类型',     // Product type filter
  searchText: '',                // Text search query
  textWeight: 0.3,              // Weight for text search in hybrid mode (0-1)
  imageWeight: 0.7,              // Weight for image search in hybrid mode (0-1)
  resultCount: 5,               // Number of results to return
  timeline: {                    // Timeline information (if applicable)
    current: '0:00:00',
    total: '0:11:32'
  }
})

/**
 * Event Handlers
 */

/**
 * Handles image selection from file input
 * @param {File} file - The selected image file
 */
const handleImageSelect = (file) => {
  if (file) {
    uploadedImage.value = file
    uploadedImageUrl.value = URL.createObjectURL(file)
    console.log('Image uploaded:', file.name)
  }
}

/**
 * Opens image in full-screen preview mode
 * @param {string} imageUrl - URL of the image to preview
 */
const handleImagePreview = (imageUrl) => {
  imageViewerUrl.value = imageUrl
  imageViewerVisible.value = true
}

/**
 * Closes the image preview viewer
 */
const closeImageViewer = () => {
  imageViewerVisible.value = false
  imageViewerUrl.value = ''
}

/**
 * Auto-scrolls history container to the bottom
 */
const scrollToBottom = () => {
  nextTick(() => {
    if (historyContent.value) {
      historyContent.value.scrollTop = historyContent.value.scrollHeight
    }
  })
}

/**
 * Main search function that handles all search types
 * @param {Object} searchData - Search parameters and mode
 */
const handleSearch = async (searchData) => {
  const mode = searchData?.mode || searchType.value
  const currentFilters = searchData?.filters || filters

  // Validate input
  if (!currentFilters.searchText && !uploadedImage.value) {
    alert('Please enter search text or select an image')
    return
  }

  loading.value = true
  console.log('Executing search, mode:', mode)

  try {
    let response

    // Text-only search
    if (mode === 'text') {
      const formData = new FormData()
      formData.append('query', currentFilters.searchText)
      formData.append('top_k', currentFilters.resultCount)
      if (currentFilters.gender !== '不限') formData.append('gender', currentFilters.gender)
      if (currentFilters.productType !== '不限商品类型') formData.append('product_type', currentFilters.productType)

      response = await axios.post(`${API_BASE_URL}/api/search/text`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })
    }
    // Image-only search
    else if (mode === 'image') {
      const formData = new FormData()
      formData.append('file', uploadedImage.value)
      formData.append('top_k', currentFilters.resultCount)
      if (currentFilters.gender !== '不限') formData.append('gender', currentFilters.gender)
      if (currentFilters.productType !== '不限商品类型') formData.append('product_type', currentFilters.productType)

      response = await axios.post(`${API_BASE_URL}/api/search/image`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })
    }
    // Hybrid search (text + image)
    else {
      const formData = new FormData()
      formData.append('text_query', currentFilters.searchText)
      formData.append('file', uploadedImage.value)
      formData.append('alpha', currentFilters.textWeight)
      formData.append('top_k', currentFilters.resultCount)
      if (currentFilters.gender !== '不限') formData.append('gender', currentFilters.gender)
      if (currentFilters.productType !== '不限商品类型') formData.append('product_type', currentFilters.productType)

      response = await axios.post(`${API_BASE_URL}/api/search/hybrid`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })
    }

    // Process successful response
    if (response.data.success) {
      const newSearchResult = {
        id: Date.now(),
        timestamp: new Date().toLocaleString(),
        mode: mode,
        query: currentFilters.searchText || 'Image Search',
        results: response.data.results.map(item => ({
          id: item.id,
          image: `${API_BASE_URL}${item.image_url}`,
          similarity: item.score * 100,
          gender: item.gender,
          productType: item.product_type,
          description: item.caption
        })),
        totalResults: response.data.total_results
      }
      
      searchHistory.value.push(newSearchResult)
      scrollToBottom()
      filters.resultCount = response.data.total_results
    }
  } catch (error) {
    console.error('Search failed:', error)
    alert('Search failed, please check your network connection and try again')
  } finally {
    loading.value = false
  }
}

/**
 * Clears all search history and resets input fields
 */
const clearSearchHistory = () => {
  searchHistory.value = []
  uploadedImage.value = null
  uploadedImageUrl.value = ''
  filters.searchText = ''
}

/**
 * Removes a specific search result from history
 * @param {number} resultId - ID of the result to remove
 */
const deleteSearchResult = (resultId) => {
  const index = searchHistory.value.findIndex(result => result.id === resultId)
  if (index !== -1) {
    searchHistory.value.splice(index, 1)
  }
}
</script>

<template>
  <div class="app-container">
    <!-- Search History Section -->
    <div v-if="searchHistory.length > 0" class="history-section">
      <div class="history-header">
        <h3>Search History ({{ searchHistory.length }})</h3>
        <button @click="clearSearchHistory" class="clear-btn">Clear History</button>
      </div>
      
      <div class="history-content" ref="historyContent">
        <!-- Individual Search Result Items -->
        <div v-for="searchResult in searchHistory" :key="searchResult.id" class="search-result-item">
          <div class="result-header">
            <div class="result-info">
              <span class="query-type">
                {{ searchResult.mode === 'text' ? 'Text Search' : 
                   searchResult.mode === 'image' ? 'Image Search' : 'Hybrid Search' }}
              </span>
              <span class="query-text">{{ searchResult.query }}</span>
              <span class="query-time">{{ searchResult.timestamp }}</span>
            </div>
            <button @click="deleteSearchResult(searchResult.id)" class="delete-btn">Delete</button>
          </div>
          
          <!-- Product Results Grid -->
          <div class="product-row">
            <ProductCard 
              v-for="product in searchResult.results" 
              :key="`${searchResult.id}-${product.id}`"
              :product="product"
              @preview-image="handleImagePreview"
            />
          </div>
        </div>
      </div>
    </div>

    <!-- Empty State Section -->
    <div v-else class="default-section">
      <div class="product-section">
        <!-- Placeholder content when no searches have been performed -->
      </div>
    </div>

    <!-- Control Panel Component -->
    <ControlPanel 
      :filters="filters"
      :search-type="searchType"
      :loading="loading"
      @search="handleSearch"
      @select-image="handleImageSelect"
      @preview-image="handleImagePreview"
    />

    <!-- Loading Overlay -->
    <div v-if="loading" class="loading-overlay">
      <div class="loading-spinner">
        <i class="el-icon-loading"></i>
        <p>Searching...</p>
      </div>
    </div>

    <!-- Full-screen Image Viewer -->
    <ElImageViewer 
      v-if="imageViewerVisible" 
      :url-list="[imageViewerUrl]" 
      @close="closeImageViewer"
      :hide-on-click-modal="true"
      :initial-index="0"
    />
  </div>
</template>

<style scoped>
/**
 * Main Application Container Styles
 */
.app-container {
  min-height: 100vh;
  height: 100vh;
  background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
  padding: 20px;
  display: flex;
  flex-direction: column;
  gap: 20px;
  position: relative;
  overflow: hidden;
}

/**
 * Search History Section Styles
 */
.history-section {
  flex: 1;
  overflow-y: auto;
  overflow-x: hidden;
  padding-right: 10px;
  margin-right: -10px;
  display: flex;
  flex-direction: column;
}

.history-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 20px;
  color: #ffffff;
  position: sticky;
  top: 0;
  background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
  padding: 10px 0;
  z-index: 10;
  backdrop-filter: blur(10px);
  flex-shrink: 0;
}

.history-content {
  flex: 1;
  overflow-y: auto;
  overflow-x: hidden;
  padding-right: 10px;
  margin-right: -10px;
}

/**
 * Search Result Item Styles
 */
.search-result-item {
  background: rgba(255, 255, 255, 0.05);
  border-radius: 12px;
  padding: 20px;
  margin-bottom: 20px;
  backdrop-filter: blur(10px);
  border: 1px solid rgba(255, 255, 255, 0.1);
  transition: all 0.3s ease;
}

.search-result-item:hover {
  border-color: rgba(255, 255, 255, 0.2);
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
}

.result-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 16px;
  padding-bottom: 12px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.1);
}

.result-info {
  display: flex;
  align-items: center;
  gap: 12px;
  color: #ffffff;
  flex-wrap: wrap;
}

.query-type {
  background: linear-gradient(135deg, #4CAF50, #45a049);
  padding: 4px 8px;
  border-radius: 4px;
  font-size: 12px;
  font-weight: 600;
  white-space: nowrap;
}

.query-text {
  font-size: 14px;
  font-weight: 500;
  color: #ffffff;
  max-width: 300px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.query-time {
  font-size: 12px;
  color: rgba(255, 255, 255, 0.6);
  white-space: nowrap;
}

/**
 * Button Styles
 */
.clear-btn {
  background: rgba(255, 255, 255, 0.1);
  border: 1px solid rgba(255, 255, 255, 0.2);
  color: #ffffff;
  padding: 6px 12px;
  border-radius: 4px;
  cursor: pointer;
  transition: all 0.3s ease;
}

.clear-btn:hover {
  background: rgba(255, 255, 255, 0.2);
}

.delete-btn {
  background: rgba(255, 59, 48, 0.2);
  border: 1px solid rgba(255, 59, 48, 0.3);
  color: #ff3b30;
  padding: 4px 8px;
  border-radius: 4px;
  cursor: pointer;
  transition: all 0.3s ease;
  font-size: 12px;
  white-space: nowrap;
}

.delete-btn:hover {
  background: rgba(255, 59, 48, 0.3);
  border-color: rgba(255, 59, 48, 0.5);
}

/**
 * Product Grid Layout
 */
.product-row {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 20px;
  margin-bottom: 20px;
}

/**
 * Empty State Styles
 */
.default-section {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
}

.product-section {
  flex: 1;
}

/**
 * Loading Overlay Styles
 */
.loading-overlay {
  position: fixed;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  background: rgba(0, 0, 0, 0.7);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 1000;
}

.loading-spinner {
  background: rgba(255, 255, 255, 0.1);
  padding: 30px;
  border-radius: 12px;
  text-align: center;
  color: #ffffff;
  backdrop-filter: blur(10px);
}

.loading-spinner i {
  font-size: 32px;
  margin-bottom: 16px;
  animation: spin 1s linear infinite;
}

@keyframes spin {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}

/**
 * Scrollbar Styles
 */
.history-section::-webkit-scrollbar,
.history-content::-webkit-scrollbar {
  width: 8px;
}

.history-section::-webkit-scrollbar-track,
.history-content::-webkit-scrollbar-track {
  background: transparent;
}

.history-section::-webkit-scrollbar-thumb,
.history-content::-webkit-scrollbar-thumb {
  background: rgba(255, 255, 255, 0.3);
  border-radius: 4px;
}

.history-section::-webkit-scrollbar-thumb:hover,
.history-content::-webkit-scrollbar-thumb:hover {
  background: rgba(255, 255, 255, 0.5);
}

/**
 * Responsive Design
 */

/* Large screens (1200px and below) */
@media (max-width: 1200px) {
  .product-row {
    grid-template-columns: repeat(3, 1fr);
  }
}

/* Tablets (768px and below) */
@media (max-width: 768px) {
  .product-row {
    grid-template-columns: repeat(2, 1fr);
  }
  
  .result-info {
    flex-direction: column;
    align-items: flex-start;
    gap: 8px;
  }
  
  .result-header {
    flex-direction: column;
    align-items: flex-start;
    gap: 12px;
  }
  
  .query-text {
    max-width: 200px;
  }
}

/* Mobile devices (480px and below) */
@media (max-width: 480px) {
  .product-row {
    grid-template-columns: 1fr;
  }
  
  .app-container {
    padding: 10px;
  }
  
  .history-section {
    padding-right: 5px;
    margin-right: -5px;
  }
}
</style>