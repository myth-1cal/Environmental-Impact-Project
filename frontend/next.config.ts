import type { NextConfig } from "next";
import path from "path";

const nextConfig: NextConfig = {
  // Pin the workspace root to this folder. Without this, Next picks the wrong
  // root because of an unrelated package-lock.json in the user's home dir.
  turbopack: {
    root: path.join(__dirname),
  },
};

export default nextConfig;
