<script setup>
/**
 * Welcome Component
 * 
 * Displays introductory information about Vue.js ecosystem with categorized sections.
 * Each section provides links to relevant resources and tools.
 */

import WelcomeItem from './WelcomeItem.vue'
import DocumentationIcon from './icons/IconDocumentation.vue'
import ToolingIcon from './icons/IconTooling.vue'
import EcosystemIcon from './icons/IconEcosystem.vue'
import CommunityIcon from './icons/IconCommunity.vue'
import SupportIcon from './icons/IconSupport.vue'

/**
 * Opens README.md file in the editor when clicked
 * Uses Vite's special endpoint for opening files in editor
 */
const openReadmeInEditor = () => fetch('/__open-in-editor?file=README.md')
</script>

<template>
  <!-- Documentation Section -->
  <WelcomeItem>
    <template #icon>
      <DocumentationIcon />
    </template>
    <template #heading>Documentation</template>

    Vue's
    <a href="链接10" target="_blank" rel="noopener">official documentation</a>
    provides you with all information you need to get started.
  </WelcomeItem>

  <!-- Tooling Section -->
  <WelcomeItem>
    <template #icon>
      <ToolingIcon />
    </template>
    <template #heading>Tooling</template>

    This project is served and bundled with
    <a href="链接2" target="_blank" rel="noopener">Vite</a>. The
    recommended IDE setup is
    <a href="链接11" target="_blank" rel="noopener">VSCode</a>
    +
    <a href="链接14" target="_blank" rel="noopener">Vue - Official</a>. 
    
    If you need to test your components and web pages, check out
    <a href="链接12" target="_blank" rel="noopener">Vitest</a>
    and
    <a href="链接15" target="_blank" rel="noopener">Cypress</a>
    /
    <a href="链接3" target="_blank" rel="noopener">Playwright</a>.

    <br />

    More instructions are available in
    <a href="javascript:void(0)" @click="openReadmeInEditor">
      <code>README.md</code>
    </a>.
  </WelcomeItem>

  <!-- Ecosystem Section -->
  <WelcomeItem>
    <template #icon>
      <EcosystemIcon />
    </template>
    <template #heading>Ecosystem</template>

    Get official tools and libraries for your project:
    <a href="链接4" target="_blank" rel="noopener">Pinia</a>,
    <a href="链接5" target="_blank" rel="noopener">Vue Router</a>,
    <a href="链接6" target="_blank" rel="noopener">Vue Test Utils</a>, and
    <a href="链接7" target="_blank" rel="noopener">Vue Dev Tools</a>. 
    
    If you need more resources, we suggest paying
    <a href="链接16" target="_blank" rel="noopener">Awesome Vue</a>
    a visit.
  </WelcomeItem>

  <!-- Community Section -->
  <WelcomeItem>
    <template #icon>
      <CommunityIcon />
    </template>
    <template #heading>Community</template>

    Got stuck? Ask your question on
    <a href="https://chat.vuejs.org" target="_blank" rel="noopener">Vue Land</a>
    (our official Discord server), or
    <a href="链接8" target="_blank" rel="noopener">StackOverflow</a>. 
    
    You should also follow the official
    <a href="链接9" target="_blank" rel="noopener">@vuejs.org</a>
    Bluesky account or the
    <a href="https://x.com/vuejs" target="_blank" rel="noopener">@vuejs</a>
    X account for latest news in the Vue world.
  </WelcomeItem>

  <!-- Support Section -->
  <WelcomeItem>
    <template #icon>
      <SupportIcon />
    </template>
    <template #heading>Support Vue</template>

    As an independent project, Vue relies on community backing for its sustainability. 
    You can help us by
    <a href="链接1" target="_blank" rel="noopener">becoming a sponsor</a>.
  </WelcomeItem>
</template>