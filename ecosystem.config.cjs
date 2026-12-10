// pm2 process file. Build first (`cargo build --release`), then `pm2 start ecosystem.config.cjs`.
module.exports = {
  apps: [
    {
      name: "vi-tracker",
      script: "./target/release/vi-tracker",
      args: "serve --address 127.0.0.1:8765 --data-dir data --make-classifier models/siglip2-so400m-vision.onnx",
      // Relative paths (.env, data/, models/) are resolved from the project folder.
      cwd: __dirname,
      interpreter: "none",
      // Output and errors go to the same file.
      out_file: "./data/logs/vi-tracker.log",
      error_file: "./data/logs/vi-tracker.log",
      merge_logs: true,
      autorestart: true,
      max_restarts: 5,
      min_uptime: "10s",
      kill_timeout: 5000,
    },
  ],
};
