import { defineConfig } from 'vite';
import solid from 'vite-plugin-solid';
import { VitePWA } from 'vite-plugin-pwa';

export default defineConfig({
  plugins: [
    solid(),
    VitePWA({
      registerType: 'autoUpdate',
      includeAssets: ['art/*.webp', 'icons/*.png'],
      workbox: {
        globPatterns: ['**/*.{js,css,html,png,webp,jpeg,svg,webmanifest}'],
        maximumFileSizeToCacheInBytes: 3 * 1024 * 1024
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
  build: {
    target: 'esnext'
  },
  test: {
    environment: 'node'
  }
});
