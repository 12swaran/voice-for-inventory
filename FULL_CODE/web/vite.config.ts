import path from "node:path"
import tailwindcss from "@tailwindcss/vite"
import react from "@vitejs/plugin-react"
import { defineConfig } from "vite"

// The built files in dist/ are committed and served by FULL_CODE/api/main.py, so nobody needs Node to run Zenvo.
// While developing, `npm run dev` forwards /api requests to that Python server on port 8600.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": path.resolve(import.meta.dirname, "./src") } },
  server: { proxy: { "/api": "http://127.0.0.1:8600" } },
  build: { chunkSizeWarningLimit: 1100 },
})
