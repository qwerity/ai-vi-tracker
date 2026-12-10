// pm2 process file. Build first (`./build.sh`, which fills dist/), then `pm2 start ecosystem.config.cjs`.
const path = require("path");
const dist = path.join(__dirname, "dist");
const log = path.join(dist, "data/logs/vi-tracker.log");

module.exports = {
  apps: [
    {
      name: "vi-tracker",
      script: path.join(dist, "vi-tracker"),
      args: "serve --address 127.0.0.1:8765 --data-dir data --make-classifier models/siglip2-so400m-vision.onnx",
      // Relative paths (.env, data/, models/) are resolved from dist/.
      cwd: dist,
      interpreter: "none",
      // Output and errors go to the same file.
      out_file: log,
      error_file: log,
      merge_logs: true,
      autorestart: true,
      max_restarts: 5,
      min_uptime: "10s",
      kill_timeout: 5000,
    },
  ],
};
