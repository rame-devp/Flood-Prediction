import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Vite dev server proxies /api to the FastAPI backend. The port defaults to
// 8000; set API_PORT when starting the backend somewhere else, e.g.
//   $env:API_PORT = "8010"; npm run dev
// `npm run build` emits static files that FastAPI serves directly.
const apiPort = process.env.API_PORT || "8000";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: Number(process.env.VITE_PORT) || 5173,
    proxy: {
      "/api": {
        target: `http://127.0.0.1:${apiPort}`,
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
  },
});
