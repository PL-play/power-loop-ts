import { resolve } from "node:path";
import { defineConfig } from "vitest/config";

export default defineConfig({
  resolve: {
    alias: {
      "#platform": resolve(import.meta.dirname, "src/platform/node.ts"),
    },
  },
  test: {
    environment: "node",
    include: ["tests/**/*.test.ts"],
    exclude: process.env.POWER_LOOP_RUN_REAL === "1" ? [] : ["tests/real/**"],
    testTimeout: 30000,
    hookTimeout: 30000,
  },
});
