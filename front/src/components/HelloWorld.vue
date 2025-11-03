<!--
HelloWorld.vue - Simple Welcome Component

A basic welcome component that displays a greeting message and technology stack information.
This component is used as a starting point for the Vue 3 application.

Props:
  msg (String): The main welcome message to display
-->

<script setup>
/**
 * Component Props Definition
 * 
 * @param {string} msg - Required welcome message
 */
defineProps({
  msg: {
    type: String,
    required: true,
  },
})
</script>

<template>
  <div class="greetings">
    <!-- Main welcome message -->
    <h1 class="green">{{ msg }}</h1>
    
    <!-- Technology stack information -->
    <h3>
      You've successfully created a project with
      <a href="https://vite.dev/" target="_blank" rel="noopener">Vite</a> +
      <a href="https://vuejs.org/" target="_blank" rel="noopener">Vue 3</a>.
    </h3>
  </div>
</template>

<style scoped>
/* Main heading styles */
h1 {
  font-weight: 500;
  font-size: 2.6rem;
  position: relative;
  top: -10px;
}

/* Subheading styles */
h3 {
  font-size: 1.2rem;
}

/* Center alignment for mobile devices */
.greetings h1,
.greetings h3 {
  text-align: center;
}

/* Left alignment for desktop devices */
@media (min-width: 1024px) {
  .greetings h1,
  .greetings h3 {
    text-align: left;
  }
}
</style>