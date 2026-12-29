import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  build: {
    // Shipped inside the Python package, so users don't need Node.
    outDir: "../text2cypher_composer/webapp/static",
    emptyOutDir: true,
  },
  server: {
    // `text2cypher-composer-app --no-browser` must be running. The server only accepts
    // same-origin requests, so the dev server's origin is dropped.
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8321",
        changeOrigin: true,
        configure: (proxy) => proxy.on("proxyReq", (req) => req.removeHeader("origin")),
      },
    },
  },
});
