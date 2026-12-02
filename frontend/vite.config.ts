import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Dev (npm run dev): the backend runs on 127.0.0.1:IRIS_BACKEND_PORT (8765); Vite proxies the WebSocket and status
// API to it. Vite's own port is fixed (strict) so it always matches the backend's allowed origins.
const backend = `127.0.0.1:${process.env.IRIS_BACKEND_PORT || 8765}`;
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: "127.0.0.1",
    port: Number(process.env.IRIS_UI_PORT || 5180),
    strictPort: true,
    proxy: {
      "/ws": { target: `ws://${backend}`, ws: true },
      "/api": { target: `http://${backend}` },
    },
  },
  build: { target: "es2022", chunkSizeWarningLimit: 1200 },
});
