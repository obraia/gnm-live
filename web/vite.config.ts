import { defineConfig } from 'vite';

// In development (`npm run dev`), /api and /ws are proxied to the GNM Live server on port 8000.
export default defineConfig({
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/ws': { target: 'ws://127.0.0.1:8000', ws: true },
    },
  },
  build: { target: 'es2022', chunkSizeWarningLimit: 1000 },
});
