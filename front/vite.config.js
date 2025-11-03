/**
 * Vite Configuration File for Multimodal Fashion Retrieval System
 * 
 * This file configures the Vite build tool for the Vue.js frontend application.
 * It sets up development server proxies, path aliases, and build optimizations
 * specifically tailored for the fashion retrieval system.
 * 
 * @see https://vite.dev/config/
 */

import { fileURLToPath, URL } from 'node:url'
import { defineConfig, loadEnv } from 'vite'
import vue from '@vitejs/plugin-vue'
import vueDevTools from 'vite-plugin-vue-devtools'

// Environment variables configuration
const getServerConfig = (mode) => {
  const env = loadEnv(mode, process.cwd(), '')
  
  return {
    host: env.VITE_HOST || '127.0.0.1',
    port: parseInt(env.VITE_PORT) || 5173,
    strictPort: true,
    open: env.VITE_AUTO_OPEN === 'true',
    cors: true,
    proxy: {
      '/api': {
        target: env.VITE_API_URL || 'http://127.0.0.1:8000',
        changeOrigin: true,
        secure: false,
        rewrite: (path) => path.replace(/^\/api/, '/api'),
        configure: (proxy, options) => {
          proxy.on('error', (err) => {
            console.log('Proxy Error:', err)
          })
          proxy.on('proxyReq', (proxyReq, req) => {
            console.log('Proxy Request:', req.method, req.url)
          })
        }
      },
      '/images': {
        target: env.VITE_API_URL || 'http://127.0.0.1:8000',
        changeOrigin: true,
        secure: false,
        rewrite: (path) => path.replace(/^\/images/, '/images')
      },
      '/uploads': {
        target: env.VITE_API_URL || 'http://127.0.0.1:8000',
        changeOrigin: true,
        secure: false,
        rewrite: (path) => path.replace(/^\/uploads/, '/uploads')
      }
    }
  }
}

/**
 * Vite Configuration Function
 * 
 * Main configuration function that sets up the build tool for different environments.
 * Supports development, production, and testing configurations.
 * 
 * @param {Object} config - Configuration object containing mode and other options
 * @param {string} config.mode - The current environment mode ('development', 'production', etc.)
 * @param {string} config.command - The command being run ('serve', 'build')
 * @returns {import('vite').UserConfig} Vite configuration object
 */
export default defineConfig(({ mode, command }) => {
  // Load environment variables based on current mode
  const env = loadEnv(mode, process.cwd(), '')
  const isDevelopment = mode === 'development'
  const isProduction = mode === 'production'
  const isBuildCommand = command === 'build'

  return {
    /**
     * Vue.js Plugin Configuration
     * 
     * Configures Vue 3 support with optional development tools
     */
    plugins: [
      // Vue 3 plugin with template compilation options
      vue({
        template: {
          compilerOptions: {
            isCustomElement: (tag) => tag.startsWith('media-')
          }
        },
        reactivityTransform: false // Disabled for Vue 3.3+ compatibility
      }),
      
      // Vue DevTools for development environment only
      ...(isDevelopment ? [vueDevTools()] : [])
    ],

    /**
     * Development Server Configuration
     * 
     * Sets up the dev server with proxy rules for API and static files
     */
    server: getServerConfig(mode),

    /**
     * Preview Server Configuration
     * 
     * Configuration for the production build preview server
     */
    preview: {
      host: env.VITE_PREVIEW_HOST || '127.0.0.1',
      port: parseInt(env.VITE_PREVIEW_PORT) || 4173,
      strictPort: true,
      open: env.VITE_PREVIEW_OPEN === 'true'
    },

    /**
     * Build Configuration
     * 
     * Production build optimizations and output settings
     */
    build: {
      target: 'esnext',
      minify: isProduction ? 'esbuild' : false,
      sourcemap: isDevelopment,
      rollupOptions: {
        output: {
          manualChunks: {
            'vue-vendor': ['vue', 'vue-router', 'pinia'],
            'element-ui': ['element-plus'],
            'utils': ['lodash', 'axios']
          },
          chunkFileNames: 'assets/js/[name]-[hash].js',
          entryFileNames: 'assets/js/[name]-[hash].js',
          assetFileNames: (assetInfo) => {
            const extType = assetInfo.name.split('.')[1]
            if (/png|jpe?g|svg|gif|tiff|bmp|ico/i.test(extType)) {
              return 'assets/images/[name]-[hash][extname]'
            }
            if (/css|less|scss/i.test(extType)) {
              return 'assets/css/[name]-[hash][extname]'
            }
            return 'assets/[name]-[hash][extname]'
          }
        },
        external: [],
        treeshake: true
      },
      chunkSizeWarningLimit: 1000,
      cssCodeSplit: true,
      assetsInlineLimit: 4096
    },

    /**
     * Resolve Configuration
     * 
     * Path aliases and module resolution settings
     */
    resolve: {
      alias: {
        '@': fileURLToPath(new URL('./src', import.meta.url)),
        '@components': fileURLToPath(new URL('./src/components', import.meta.url)),
        '@assets': fileURLToPath(new URL('./src/assets', import.meta.url)),
        '@utils': fileURLToPath(new URL('./src/utils', import.meta.url)),
        '@stores': fileURLToPath(new URL('./src/stores', import.meta.url))
      },
      extensions: ['.js', '.ts', '.jsx', '.tsx', '.vue', '.json']
    },

    /**
     * CSS Configuration
     * 
     * Preprocessor and CSS optimization settings
     */
    css: {
      preprocessorOptions: {
        scss: {
          additionalData: `
            @import "@assets/styles/variables.scss";
            @import "@assets/styles/mixins.scss";
          `
        }
      },
      postcss: {
        plugins: []
      }
    },

    /**
     * Environment Variables Configuration
     * 
     * Defines variables that will be exposed to the client code
     */
    define: {
      __APP_VERSION__: JSON.stringify(process.env.npm_package_version || '1.0.0'),
      __BUILD_DATE__: JSON.stringify(new Date().toISOString()),
      __DEV__: isDevelopment,
      __PROD__: isProduction
    },

    /**
     * Optimize Dependencies Configuration
     * 
     * Pre-bundling of dependencies for faster development server starts
     */
    optimizeDeps: {
      include: [
        'vue',
        'vue-router',
        'element-plus',
        'axios',
        'lodash'
      ],
      exclude: []
    },

    /**
     * Logging Configuration
     * 
     * Controls the level of detail in build and server logs
     */
    logLevel: isDevelopment ? 'info' : 'warn',
    clearScreen: false,

    /**
     * Experimental Features
     * 
     * Enables upcoming Vite features and optimizations
     */
    experimental: {
      renderBuiltUrl(filename, { hostType }) {
        if (hostType === 'js') {
          return { runtime: `window.__assetsPath__ + ${JSON.stringify(filename)}` }
        }
        return { relative: true }
      }
    }
  }
})