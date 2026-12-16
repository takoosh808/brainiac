import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base "./" so the built site works from any folder or Cloudflare Pages path.
export default defineConfig({ base: "./", plugins: [react()], build: { chunkSizeWarningLimit: 700 } });
