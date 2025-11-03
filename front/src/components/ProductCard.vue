<!--
ProductCard.vue - Product Display Card Component

Displays individual fashion product information including image, metadata, and similarity score.
Handles image loading errors and supports image preview functionality.

Props:
  product (Object): Product data object containing:
    - id: Product identifier
    - image: Image URL
    - similarity: Similarity score (0-1)
    - gender: Product gender category
    - productType: Type of product
    - description: Product description

Emits:
  preview-image: Emitted when product image is clicked for preview
-->

<template>
  <div class="product-card">
    <!-- Product Image Section -->
    <div class="card-image">
      
    </div>
    
    <!-- Product Information Section -->
    <div class="card-content">
      <div class="product-id">ID: {{ product.id }}</div>
      <div class="similarity">相似度: {{ Number(product.similarity).toFixed(2) }}%</div>
      <div class="gender">性别: {{ product.gender }}</div>
      <div class="product-type">商品类型: {{ product.productType }}</div>
      <div class="description">描述: {{ product.description }}</div>
    </div>
  </div>
</template>

<script setup>
import { ref } from 'vue'

/**
 * Component Props
 * 
 * @property {Object} product - Product data object
 * @property {string} product.id - Product identifier
 * @property {string} product.image - Product image URL
 * @property {number} product.similarity - Similarity score (0-1)
 * @property {string} product.gender - Gender category
 * @property {string} product.productType - Product type
 * @property {string} product.description - Product description
 */
const props = defineProps({
  product: {
    type: Object,
    required: true
  }
})

/**
 * Component Events
 * 
 * @event preview-image - Emitted when product image is clicked
 */
const emit = defineEmits(['preview-image'])

/**
 * Handles image loading errors by replacing with placeholder
 * 
 * @param {Event} event - Image error event
 */
const handleImageError = (event) => {
  // Replace failed image with placeholder
  event.target.src = '/placeholder.svg'
}

/**
 * Handles image click events for preview
 */
const handleImageClick = () => {
  emit('preview-image', props.product.image)
}
</script>

<style scoped>
/* Product Card Container */
.product-card {
  background: rgba(255, 255, 255, 0.1);
  border-radius: 12px;
  overflow: hidden;
  backdrop-filter: blur(10px);
  border: 1px solid rgba(255, 255, 255, 0.2);
  transition: all 0.3s ease;
  height: 100%;
  display: flex;
  flex-direction: column;
}

/* Hover Effects */
.product-card:hover {
  transform: translateY(-2px);
  box-shadow: 0 8px 25px rgba(0, 0, 0, 0.3);
  border-color: rgba(255, 255, 255, 0.3);
}

/* Image Section */
.card-image {
  width: 100%;
  height: 200px;
  overflow: hidden;
  position: relative;
}

.card-image img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  transition: transform 0.3s ease;
}

.clickable-image {
  cursor: pointer;
}

.product-card:hover .card-image img {
  transform: scale(1.05);
}

/* Content Section */
.card-content {
  padding: 16px;
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

/* Text Styles */
.product-id {
  font-size: 12px;
  color: #ffffff;
  font-weight: 600;
  word-break: break-all;
  line-height: 1.3;
}

.similarity {
  font-size: 14px;
  color: #4CAF50;
  font-weight: 600;
}

.gender {
  font-size: 12px;
  color: #ffffff;
  opacity: 0.9;
}

.product-type {
  font-size: 12px;
  color: #ffffff;
  opacity: 0.9;
}

.description {
  font-size: 11px;
  color: #ffffff;
  opacity: 0.8;
  line-height: 1.4;
  flex: 1;
  overflow: hidden;
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
}

/* Mobile Responsive Design */
@media (max-width: 768px) {
  .card-content {
    padding: 12px;
  }
  
  .product-id {
    font-size: 11px;
  }
  
  .similarity {
    font-size: 13px;
  }
  
  .gender,
  .product-type {
    font-size: 11px;
  }
  
  .description {
    font-size: 10px;
  }
}
</style>