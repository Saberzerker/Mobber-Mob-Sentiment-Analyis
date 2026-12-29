import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  base: './', // relative links, so the built page works from any sub-path
  plugins: [react()],
  worker: { format: 'es' }, // the model worker loads onnxruntime-web with a dynamic import
  optimizeDeps: { exclude: ['onnxruntime-web'] }, // it finds its own wasm file
  server: {
    fs: { allow: ['..'] }, // the page reads ../results and ../models at build time
    proxy: {
      '/analyze': 'http://localhost:8000',
      '/health': 'http://localhost:8000',
    },
  },
});
