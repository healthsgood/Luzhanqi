import { defineConfig } from 'vite';
import solid from 'vite-plugin-solid';
import { VitePWA } from 'vite-plugin-pwa';

export default defineConfig({
  plugins: [
    solid(),
    VitePWA({
      registerType: 'autoUpdate',
      includeAssets: ['icons/*.png'],
      workbox: {
        globPatterns: ['**/*.{js,css,html,svg,webmanifest}', 'icons/*.png'],
        runtimeCaching: [
          {
            urlPattern: /\/art\/.*\.webp$/i,
            handler: 'CacheFirst',
            options: {
              cacheName: 'courtyard-art-cache',
              expiration: {
                maxEntries: 6,
                maxAgeSeconds: 60 * 60 * 24 * 30
              }
            }
          }
        ]
      },
      manifest: {
        name: '军棋',
        short_name: '军棋',
        description: '院中旧纸盘 · 怀旧翻棋 3D PWA',
        theme_color: '#1e1712',
        background_color: '#1e1712',
        display: 'fullscreen',
        orientation: 'any',
        icons: [
          {
            src: '/icons/icon-192.png',
            sizes: '192x192',
            type: 'image/png'
          },
          {
            src: '/icons/icon-512.png',
            sizes: '512x512',
            type: 'image/png',
            purpose: 'any maskable'
          }
        ]
      }
    })
  ],
  optimizeDeps: {
    exclude: ['onnxruntime-web', 'onnxruntime-web/webgpu']
  },
  worker: {
    format: 'es'
  },
  build: {
    target: 'esnext'
  },
  test: {
    environment: 'node'
  }
});
