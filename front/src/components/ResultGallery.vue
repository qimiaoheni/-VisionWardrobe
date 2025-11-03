<!--
ResultGallery.vue - Search Results Gallery Component

Displays search results in a paginated gallery layout with image cards.
Shows loading states, empty states, and pagination controls.

Props:
  results (Array): Array of search result objects
  loading (Boolean): Whether results are currently loading

Features:
- Paginated display of search results
- Responsive grid layout
- Loading skeleton states
- Empty state handling
- Image overlay with metadata
-->

<template>
  <div class="result-gallery">
    <!-- Empty State -->
    <el-empty 
      v-if="!loading && (!results || results.length === 0)" 
      description="暂无检索结果" 
    />
    
    <!-- Results Grid -->
    <el-row v-else :gutter="24">
      <el-col 
        v-for="item in pagedResults" 
        :key="item.id" 
        :span="8" 
        class="gallery-col"
      >
        <el-card shadow="hover" class="result-card">
          <div class="image-container">
            
            <!-- Image Information Overlay -->
            <div class="caption-overlay">
              <div class="caption-main">{{ item.caption || '无描述' }}</div>
              <div class="caption-sub">
                <span>类型: {{ item.product_type || '-' }}</span>
                <span>性别: {{ item.gender || '-' }}</span>
                <span>得分: {{ item.similarity }}</span>
              </div>
            </div>
          </div>
        </el-card>
      </el-col>
    </el-row>
    
    <!-- Pagination Controls -->
    <div 
      v-if="results && results.length > pageSize" 
      class="pagination-container"
    >
      <el-pagination
        background
        layout="prev, pager, next"
        :total="results.length"
        :page-size="pageSize"
        v-model:current-page="currentPage"
      />
    </div>
    
    <!-- Loading State -->
    <el-skeleton 
      v-if="loading" 
      :rows="2" 
      animated 
      class="loading-skeleton"
    />
  </div>
</template>

<script setup>
import { ref, computed, watch } from 'vue'

/**
 * Component Props Definition
 * 
 * @property {Array} results - Search results array containing product objects
 * @property {boolean} loading - Loading state indicator
 */
const props = defineProps({
  results: {
    type: Array,
    default: () => []
  },
  loading: {
    type: Boolean,
    default: false
  }
})

/**
 * Reactive State
 */
const pageSize = 6
const currentPage = ref(1)

/**
 * Computed Properties
 */

/**
 * Returns paginated subset of results for current page
 * 
 * @returns {Array} Paginated results array
 */
const pagedResults = computed(() => {
  if (!props.results || props.results.length === 0) return []
  
  const startIndex = (currentPage.value - 1) * pageSize
  const endIndex = startIndex + pageSize
  
  return props.results.slice(startIndex, endIndex)
})

/**
 * Watchers
 */

/**
 * Resets to first page when results change
 */
watch(() => props.results, () => {
  currentPage.value = 1
})
</script>

<style scoped>
/* Main Container */
.result-gallery {
  margin-top: 32px;
}

/* Grid Layout */
.gallery-col {
  margin-bottom: 24px;
}

/* Result Card Styles */
.result-card {
  border-radius: 12px;
  overflow: hidden;
}

/* Image Container */
.image-container {
  position: relative;
}

.result-image {
  width: 100%;
  height: 260px;
  object-fit: cover;
  border-radius: 8px;
}

/* Caption Overlay */
.caption-overlay {
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  background: rgba(0, 0, 0, 0.45);
  color: #fff;
  padding: 12px 16px 8px 16px;
  border-radius: 0 0 8px 8px;
  font-size: 15px;
}

.caption-main {
  font-weight: bold;
  font-size: 16px;
  margin-bottom: 2px;
}

.caption-sub {
  font-size: 13px;
  opacity: 0.92;
  display: flex;
  gap: 12px;
}

/* Pagination Styles */
.pagination-container {
  text-align: center;
  margin-top: 16px;
}

/* Loading State */
.loading-skeleton {
  margin-top: 32px;
}

/* Responsive Design */
@media (max-width: 768px) {
  .gallery-col {
    margin-bottom: 16px;
  }
  
  .caption-overlay {
    padding: 8px 12px 6px 12px;
    font-size: 14px;
  }
  
  .caption-main {
    font-size: 15px;
  }
  
  .caption-sub {
    font-size: 12px;
    flex-direction: column;
    gap: 4px;
  }
}
</style>