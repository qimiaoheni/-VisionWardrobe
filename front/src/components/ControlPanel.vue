<!--
ControlPanel.vue - Multimodal Fashion Search Control Panel Component

This component provides the main control interface for the multimodal fashion retrieval system,
supporting text search, image search, and hybrid search modes with advanced filtering options.

Features:
- Text-based search with real-time filtering
- Image upload and preview functionality
- Hybrid search with adjustable text/image weighting
- Gender and product type filtering
- Responsive design for all screen sizes
-->

<template>
  <div class="control-panel">
    <!-- Main Search Section -->
    <div class="main-section">
      <!-- Filter Controls -->
      <div class="filter-section">
        <div class="filter-item">
          <label class="filter-label">Gender Filter:</label>
          <el-select 
            v-model="localFilters.gender" 
            placeholder="Select Gender" 
            class="filter-select"
            clearable
          >
            <el-option label="Men's" value="MEN" />
            <el-option label="Women's" value="WOMEN" />
            <el-option label="All" value="" />
          </el-select>
        </div>
        
        <div class="filter-item">
          <label class="filter-label">Product Type:</label>
          <el-select 
            v-model="localFilters.productType" 
            placeholder="Select Type" 
            class="filter-select"
            clearable
          >
            <el-option label="All" value="" />
            <el-option label="Denim" value="Denim" />
            <el-option label="Jackets & Vests" value="Jackets_Vests" />
            <el-option label="Pants" value="Pants" />
            <el-option label="Shirts & Polos" value="Shirts_Polos" />
            <el-option label="Shorts" value="Shorts" />
            <el-option label="Suiting" value="Suiting" />
            <el-option label="Sweaters" value="Sweaters" />
            <el-option label="Sweatshirts & Hoodies" value="Sweatshirts_Hoodies" />
            <el-option label="Tees & Tanks" value="Tees_Tanks" />
            <el-option label="Blouses & Shirts" value="Blouses_Shirts" />
            <el-option label="Cardigans" value="Cardigans" />
            <el-option label="Dresses" value="Dresses" />
            <el-option label="Graphic Tees" value="Graphic_Tees" />
            <el-option label="Jackets & Coats" value="Jackets_Coats" />
            <el-option label="Leggings" value="Leggings" />
            <el-option label="Rompers & Jumpsuits" value="Rompers_Jumpsuits" />
            <el-option label="Skirts" value="Skirts" />
          </el-select>
        </div>
      </div>
      
      <!-- Search Input Area -->
      <div class="search-section">
        <div class="search-input-container">
          <el-input
            v-model="localFilters.searchText"
            type="textarea"
            :autosize="{ minRows: 2, maxRows: 4 }"
            placeholder="Enter search description..."
            class="search-textarea"
            clearable
          />
        </div>
        
        <div class="action-buttons">
          <!-- Hidden file input for image selection -->
          <input 
            type="file" 
            ref="fileInput" 
            accept="image/*" 
            style="display: none" 
            @change="handleFileChange" 
          />
          
          <el-button 
            type="primary" 
            @click="triggerFileInput"
            :disabled="loading"
            class="action-btn image-btn"
          >
            <el-icon><Picture /></el-icon>
            Select Image
          </el-button>
          
          <el-button 
            type="primary" 
            @click="handleSearch"
            :loading="loading"
            class="action-btn search-btn main-search-btn"
          >
            <el-icon v-if="!loading"><Search /></el-icon>
            {{ loading ? 'Searching...' : 'Search' }}
          </el-button>
        </div>
      </div>
      
      <!-- Image Preview Section -->
      <div v-if="imageUrl" class="image-preview-section">
        <div class="image-preview-container">
          
          <el-button 
            @click="clearImage" 
            size="small" 
            type="danger" 
            class="clear-image-btn" 
            circle
          >
            <el-icon><Close /></el-icon>
          </el-button>
        </div>
        <span class="image-tip">Click image to preview</span>
      </div>
    </div>
    
    <!-- Advanced Settings Section -->
    <div class="advanced-section">
      <div class="advanced-toggle" @click="showAdvanced = !showAdvanced">
        <span>Advanced Settings</span>
        <el-icon class="toggle-icon" :class="{ 'rotated': showAdvanced }">
          <ArrowDown />
        </el-icon>
      </div>
      
      <div v-show="showAdvanced" class="advanced-content">
        <div class="settings-grid">
          <!-- Text/Image Weight Control -->
          <div class="setting-group">
            <label class="setting-label">Text/Image Weight Ratio</label>
            <div class="weight-control">
              <el-slider
                v-model="localFilters.textWeight"
                :min="0"
                :max="1"
                :step="0.01"
                class="weight-slider"
                @input="updateImageWeight"
              />
              <div class="weight-display">
                <span class="weight-text">Text: {{ localFilters.textWeight.toFixed(2) }}</span>
                <span class="weight-text">Image: {{ localFilters.imageWeight.toFixed(2) }}</span>
              </div>
            </div>
          </div>
          
          <!-- Result Count Control -->
          <div class="setting-group">
            <label class="setting-label">Result Count</label>
            <div class="count-control">
              <el-slider
                v-model="localFilters.resultCount"
                :min="1"
                :max="10"
                :step="1"
                show-input
                class="count-slider"
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, reactive, watch, computed } from 'vue'
import { 
  ArrowDown, 
  Close, 
  Picture, 
  Search 
} from '@element-plus/icons-vue'

/**
 * Component Properties
 * 
 * Defines the interface for parent components to pass data and settings
 * to the control panel.
 */
const props = defineProps({
  filters: {
    type: Object,
    required: true,
    default: () => ({
      gender: '',
      productType: '',
      searchText: '',
      textWeight: 0.5,
      imageWeight: 0.5,
      resultCount: 5
    })
  },
  searchType: {
    type: String,
    default: 'hybrid',
    validator: (value) => ['text', 'image', 'hybrid'].includes(value)
  },
  loading: {
    type: Boolean,
    default: false
  }
})

/**
 * Component Events
 * 
 * Defines the events that this component can emit to parent components.
 */
const emit = defineEmits([
  'search',           // Emitted when search is triggered
  'select-image',      // Emitted when an image is selected
  'preview-image',     // Emitted when image preview is requested
  'update:filters'     // Emitted when filters are updated
])

/**
 * Reactive State
 * 
 * Local state management for the component's interactive elements.
 */
const localFilters = reactive({ ...props.filters })
const imageUrl = ref('')
const showAdvanced = ref(false)
const fileInput = ref(null)

/**
 * Computed Properties
 * 
 * Derived state based on the component's reactive data.
 */
const hasTextInput = computed(() => {
  return localFilters.searchText && localFilters.searchText.trim().length > 0
})

const hasImageInput = computed(() => {
  return imageUrl.value !== ''
})

/**
 * Watchers
 * 
 * React to changes in props or local state.
 */
// Sync props changes to local state
watch(() => props.filters, (newFilters) => {
  Object.assign(localFilters, newFilters)
}, { deep: true })

// Sync local state changes to parent component
watch(localFilters, (newFilters) => {
  emit('update:filters', { ...newFilters })
}, { deep: true })

// Ensure weights always sum to 1
watch(() => localFilters.textWeight, (newValue) => {
  localFilters.imageWeight = parseFloat((1 - newValue).toFixed(2))
})

/**
 * Component Methods
 * 
 * Functions that handle user interactions and component logic.
 */

/**
 * Updates image weight based on text weight changes
 */
const updateImageWeight = (textWeight) => {
  localFilters.imageWeight = parseFloat((1 - textWeight).toFixed(2))
}

/**
 * Triggers the hidden file input for image selection
 */
const triggerFileInput = () => {
  if (fileInput.value) {
    fileInput.value.click()
  }
}

/**
 * Handles file selection changes
 * @param {Event} event - The file input change event
 */
const handleFileChange = (event) => {
  const file = event.target.files[0]
  if (file && file.type.startsWith('image/')) {
    imageUrl.value = URL.createObjectURL(file)
    emit('select-image', file)
  }
}

/**
 * Clears the selected image
 */
const clearImage = () => {
  imageUrl.value = ''
  if (fileInput.value) {
    fileInput.value.value = ''
  }
}

/**
 * Handles image preview requests
 */
const handleImagePreview = () => {
  if (imageUrl.value) {
    emit('preview-image', imageUrl.value)
  }
}

/**
 * Determines the appropriate search mode based on current inputs
 * @returns {string} The search mode: 'text', 'image', or 'hybrid'
 */
const determineSearchMode = () => {
  if (hasTextInput.value && hasImageInput.value) {
    return 'hybrid'
  } else if (hasTextInput.value) {
    return 'text'
  } else if (hasImageInput.value) {
    return 'image'
  }
  return 'hybrid' // Default mode
}

/**
 * Handles search button clicks
 * Determines search mode and emits search event
 */
const handleSearch = () => {
  const searchMode = determineSearchMode()
  
  // Adjust weights based on search mode
  if (searchMode === 'text') {
    localFilters.textWeight = 1
    localFilters.imageWeight = 0
  } else if (searchMode === 'image') {
    localFilters.textWeight = 0
    localFilters.imageWeight = 1
  }
  
  emit('search', {
    mode: searchMode,
    filters: { ...localFilters }
  })
}
</script>

<style scoped lang="scss">
/**
 * Control Panel Styles
 * 
 * Implements a modern glassmorphism design with responsive layout
 * and smooth transitions for the fashion search interface.
 */

.control-panel {
  background: rgba(255, 255, 255, 0.08);
  border-radius: 16px 16px 0 0;
  padding: 24px;
  backdrop-filter: blur(20px);
  border: 1px solid rgba(255, 255, 255, 0.15);
  border-bottom: none;
  max-width: 100%;
  margin: 0;
  box-shadow: 
    0 -8px 32px rgba(0, 0, 0, 0.3),
    0 0 0 1px rgba(255, 255, 255, 0.1) inset;
  position: relative;
  z-index: 100;
  
  // Decorative top border gradient
  &::before {
    content: '';
    position: absolute;
    top: -1px;
    left: 0;
    right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0, 204, 255, 0.5), transparent);
  }
}

/* Main Section Styles */
.main-section {
  margin-bottom: 16px;
}

/* Filter Section Styles */
.filter-section {
  display: flex;
  gap: 20px;
  margin-bottom: 16px;
  flex-wrap: wrap;
}

.filter-item {
  display: flex;
  align-items: center;
  gap: 8px;
}

.filter-label {
  color: #ffffff;
  font-size: 14px;
  white-space: nowrap;
  min-width: 80px;
  font-weight: 500;
}

.filter-select {
  width: 150px;
}

/* Search Section Styles */
.search-section {
  display: flex;
  gap: 16px;
  align-items: flex-start;
}

.search-input-container {
  flex: 1;
}

.search-textarea {
  width: 100%;
  min-height: 60px;
  font-size: 15px;
}

/* Action Buttons Styles */
.action-buttons {
  display: flex;
  flex-direction: column;
  gap: 12px;
  min-width: 140px;
}

.action-btn {
  padding: 10px 16px !important;
  font-size: 14px !important;
  height: auto !important;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  font-weight: 500;
  letter-spacing: 0.5px;
  border-radius: 8px;
  transition: all 0.3s ease;
}

.image-btn {
  background: linear-gradient(135deg, rgba(0, 153, 255, 0.7), rgba(0, 204, 255, 0.5)) !important;
}

.main-search-btn {
  background: linear-gradient(135deg, rgba(0, 102, 255, 0.9), rgba(0, 204, 255, 0.8)) !important;
  font-weight: 600;
  box-shadow: 0 4px 16px rgba(0, 153, 255, 0.4) !important;
  
  &:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(0, 153, 255, 0.6) !important;
  }
}

/* Image Preview Section Styles */
.image-preview-section {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-top: 12px;
  padding: 8px 0;
}

.image-preview-container {
  position: relative;
  display: inline-block;
}

.image-thumb {
  width: 50px;
  height: 50px;
  object-fit: cover;
  border-radius: 8px;
  border: 2px solid #00ccff;
  cursor: pointer;
  transition: all 0.3s ease;
  box-shadow: 0 2px 8px rgba(0, 204, 255, 0.3);
  
  &:hover {
    box-shadow: 0 4px 16px rgba(0, 204, 255, 0.5);
    transform: scale(1.05);
  }
}

.clear-image-btn {
  position: absolute;
  top: -8px;
  right: -8px;
  width: 20px !important;
  height: 20px !important;
  min-height: 20px !important;
  padding: 0 !important;
  background: rgba(255, 107, 107, 0.9) !important;
  border: 1px solid #ff6b6b !important;
  
  &:hover {
    background: rgba(255, 82, 82, 1) !important;
    transform: scale(1.1);
  }
}

.image-tip {
  color: #00ccff;
  font-size: 13px;
  opacity: 0.8;
}

/* Advanced Settings Styles */
.advanced-section {
  border-top: 1px solid rgba(255, 255, 255, 0.1);
  padding-top: 16px;
  margin-top: 16px;
}

.advanced-toggle {
  display: flex;
  align-items: center;
  justify-content: space-between;
  cursor: pointer;
  padding: 10px 0;
  color: #00ccff;
  font-size: 14px;
  font-weight: 500;
  transition: all 0.2s ease;
  
  &:hover {
    color: #33d6ff;
  }
}

.toggle-icon {
  transition: transform 0.3s ease;
  font-size: 16px;
  
  &.rotated {
    transform: rotate(180deg);
  }
}

.advanced-content {
  padding-top: 16px;
  animation: slideDown 0.3s ease;
}

@keyframes slideDown {
  from {
    opacity: 0;
    transform: translateY(-10px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

.settings-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 24px;
}

.setting-group {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.setting-label {
  color: #ffffff;
  font-size: 14px;
  font-weight: 500;
  margin-bottom: 8px;
}

.weight-control,
.count-control {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.weight-slider,
.count-slider {
  width: 100%;
}

.weight-display {
  display: flex;
  justify-content: space-between;
  margin-top: 8px;
}

.weight-text {
  color: #00ccff;
  font-size: 13px;
  font-weight: 500;
}

/* Responsive Design */
@media (max-width: 768px) {
  .control-panel {
    padding: 16px;
  }
  
  .filter-section {
    flex-direction: column;
    gap: 12px;
  }
  
  .search-section {
    flex-direction: column;
    gap: 16px;
  }
  
  .action-buttons {
    flex-direction: row;
    min-width: auto;
    justify-content: center;
    align-items: flex-start;
  }
  
  .image-preview-section {
    justify-content: center;
  }
  
  .settings-grid {
    grid-template-columns: 1fr;
    gap: 20px;
  }
}

@media (max-width: 480px) {
  .filter-item {
    flex-direction: column;
    align-items: flex-start;
    gap: 8px;
  }
  
  .filter-select {
    width: 100%;
  }
  
  .action-buttons {
    flex-direction: column;
  }
}

/* Element Plus Component Overrides */
:deep(.el-button--primary) {
  background: linear-gradient(135deg, rgba(0, 102, 255, 0.9), rgba(0, 204, 255, 0.8)) !important;
  border: none !important;
  box-shadow: 
    0 4px 16px rgba(0, 153, 255, 0.3),
    0 0 0 1px rgba(0, 204, 255, 0.3) inset,
    0 0 20px rgba(0, 204, 255, 0.1) !important;
  color: #ffffff !important;
  text-shadow: 0 0 10px rgba(255, 255, 255, 0.5) !important;
  font-weight: 500 !important;
  letter-spacing: 1px !important;
  position: relative;
  overflow: hidden;
  z-index: 1;
}

:deep(.el-button--primary):hover {
  background: linear-gradient(135deg, rgba(0, 102, 255, 1), rgba(0, 204, 255, 0.9)) !important;
  box-shadow: 0 6px 20px rgba(0, 153, 255, 0.5) !important;
  transform: translateY(-2px);
}

:deep(.el-button--primary):active {
  background: linear-gradient(135deg, rgba(0, 82, 204, 1), rgba(0, 184, 235, 0.9)) !important;
  box-shadow: 0 2px 10px rgba(0, 153, 255, 0.4) !important;
  transform: translateY(0);
}

:deep(.el-input__wrapper),
:deep(.el-textarea__inner),
:deep(.el-select .el-input__wrapper) {
  background: rgba(0, 30, 60, 0.2) !important;
  border: 1px solid rgba(0, 153, 255, 0.3) !important;
  box-shadow: 0 0 0 1px rgba(0, 153, 255, 0.1) inset !important;
  border-radius: 8px !important;
  backdrop-filter: blur(5px) !important;
}

:deep(.el-input__wrapper:hover),
:deep(.el-textarea__inner:hover),
:deep(.el-select .el-input__wrapper:hover) {
  border-color: rgba(0, 204, 255, 0.5) !important;
  box-shadow: 0 0 0 1px rgba(0, 204, 255, 0.2) inset !important;
}

:deep(.el-input__wrapper.is-focus),
:deep(.el-textarea__inner:focus),
:deep(.el-select .el-input__wrapper.is-focus) {
  border-color: rgba(0, 204, 255, 0.8) !important;
  box-shadow: 0 0 0 1px rgba(0, 204, 255, 0.3) inset, 0 0 10px rgba(0, 204, 255, 0.2) !important;
}

:deep(.el-input__inner),
:deep(.el-textarea__inner) {
  color: #ffffff !important;
  background: transparent !important;
}

:deep(.el-input__inner::placeholder),
:deep(.el-textarea__inner::placeholder) {
  color: rgba(255, 255, 255, 0.5) !important;
}

:deep(.el-slider__runway) {
  background-color: rgba(0, 153, 255, 0.15) !important;
}

:deep(.el-slider__bar) {
  background-color: #00ccff !important;
  background: linear-gradient(90deg, #0066ff, #00ccff) !important;
}

:deep(.el-slider__button) {
  border-color: #00ccff !important;
  background-color: #ffffff !important;
  box-shadow: 0 0 10px rgba(0, 204, 255, 0.5) !important;
}

:deep(.el-slider__button:hover) {
  transform: scale(1.2) !important;
  box-shadow: 0 0 15px rgba(0, 204, 255, 0.7) !important;
}
</style>