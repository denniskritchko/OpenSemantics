import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The FastAPI backend (uvicorn opensemantics.api.app:app) runs on port 8000.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://localhost:8000" } },
});
