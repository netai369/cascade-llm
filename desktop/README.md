# Cascade LLM Desktop (Electron)

Lightweight Electron wrapper that launches `cascade-llm` (and on macOS Apple Silicon, `scripts/mlx_vlm_omni_server.py`) and opens the built-in Studio & Console in a native desktop window with a macOS menu-bar tray icon.

## Run in development

1. Build the Rust binary (and on macOS run `./scripts/setup_mac_mlx.sh` once):
   ```bash
   cargo build --release
   ```
2. Install Electron dependencies and launch:
   ```bash
   cd desktop
   npm install
   npm start
   ```

## Build a macOS `.app` / `.dmg` (Apple Silicon)

```bash
cd desktop
npm run dist:mac
```

The packaged `.app`, `.dmg`, and `.zip` are written to `desktop/dist/`.
