const { app, BrowserWindow, Menu, Tray, nativeImage, dialog } = require("electron");
const { spawn } = require("child_process");
const crypto = require("crypto");
const fs = require("fs");
const http = require("http");
const path = require("path");

const GATEWAY_PORT = Number(process.env.CASCADE_PORT || 3000);
const MLX_PORT = Number(process.env.CASCADE_MLX_PORT || 8080);
const MLX_MODEL = process.env.CASCADE_MLX_MODEL || "LiquidAI/LFM3-Omni-2B-MLX-4bit";
const GATEWAY_URL = `http://127.0.0.1:${GATEWAY_PORT}`;

let mainWindow = null;
let tray = null;
let gatewayProc = null;
let mlxProc = null;
let quitting = false;

function resolvePaths() {
  const isPackaged = app.isPackaged;
  const repoRoot = path.resolve(__dirname, "..");
  const binPath = isPackaged
    ? path.join(process.resourcesPath, "bin", process.platform === "win32" ? "cascade-llm.exe" : "cascade-llm")
    : path.join(repoRoot, "target", "release", process.platform === "win32" ? "cascade-llm.exe" : "cascade-llm");
  const scriptsDir = isPackaged
    ? path.join(process.resourcesPath, "scripts")
    : path.join(repoRoot, "scripts");
  const dataDir = isPackaged
    ? path.join(app.getPath("userData"), "cascade-data")
    : path.join(repoRoot, "data");
  const localDir = isPackaged
    ? path.join(app.getPath("userData"), "cascade-local")
    : path.join(repoRoot, "models", "cascade-local");
  fs.mkdirSync(dataDir, { recursive: true });
  fs.mkdirSync(localDir, { recursive: true });
  return { binPath, scriptsDir, dataDir, localDir };
}

function httpGetJson(url) {
  return new Promise((resolve, reject) => {
    const req = http.get(url, { timeout: 1500 }, (res) => {
      let raw = "";
      res.on("data", (c) => { raw += c; });
      res.on("end", () => {
        if (res.statusCode && res.statusCode < 400) {
          try { resolve(JSON.parse(raw)); } catch { resolve(raw); }
        } else {
          reject(new Error(`HTTP ${res.statusCode}`));
        }
      });
    });
    req.on("error", reject);
    req.on("timeout", () => { req.destroy(new Error("timeout")); });
  });
}

async function waitForUrl(url, timeoutMs = 45000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      await httpGetJson(url);
      return true;
    } catch {
      await new Promise((r) => setTimeout(r, 400));
    }
  }
  return false;
}

async function startServices() {
  const { binPath, scriptsDir, dataDir, localDir } = resolvePaths();
  if (!fs.existsSync(binPath)) {
    dialog.showErrorBox(
      "Cascade LLM binary missing",
      `Expected binary at:\n${binPath}\n\nBuild it first with:\ncargo build --release`
    );
    app.quit();
    return false;
  }

  // On macOS, launch MLX Omni server if venv exists and port is not already busy.
  if (process.platform === "darwin") {
    const venvPy = path.join(localDir, "mlx-vlm-venv", "bin", "python");
    const omniScript = path.join(scriptsDir, "mlx_vlm_omni_server.py");
    const alreadyUp = await waitForUrl(`http://127.0.0.1:${MLX_PORT}/v1/models`, 800);
    if (!alreadyUp && fs.existsSync(venvPy) && fs.existsSync(omniScript)) {
      mlxProc = spawn(
        venvPy,
        [omniScript, "--model", MLX_MODEL, "--host", "127.0.0.1", "--port", String(MLX_PORT)],
        { stdio: "ignore", detached: false }
      );
      await waitForUrl(`http://127.0.0.1:${MLX_PORT}/v1/models`, 45000);
    }
  }

  const gatewayUp = await waitForUrl(`${GATEWAY_URL}/health`, 800);
  if (!gatewayUp) {
    const pass = process.env.CASCADE_ADMIN_PASSWORD || "cascade-local-login";
    const passMd5 = process.env.CASCADE_ADMIN_PASSWORD_MD5 || crypto.createHash("md5").update(pass).digest("hex");
    const adminKey = process.env.CASCADE_ADMIN_KEY || "cascade-local-key";

    const env = {
      ...process.env,
      CASCADE_STANDALONE: "true",
      CASCADE_HOST: "127.0.0.1",
      CASCADE_PORT: String(GATEWAY_PORT),
      CASCADE_HOST_GATEWAY: "false",
      CASCADE_DB: path.join(dataDir, "cascade.db"),
      CASCADE_LOCAL_DATA_DIR: localDir,
      CASCADE_ADMIN_USER: process.env.CASCADE_ADMIN_USER || "admin",
      CASCADE_ADMIN_PASSWORD_MD5: passMd5,
      CASCADE_ADMIN_KEY: adminKey,
      LARGE_TEXT_URL: process.env.LARGE_TEXT_URL || `http://127.0.0.1:${MLX_PORT}/v1/chat/completions`,
      LARGE_MLLM_URL: process.env.LARGE_MLLM_URL || `http://127.0.0.1:${MLX_PORT}/v1/chat/completions`,
      SMALL_MLLM_URL: process.env.SMALL_MLLM_URL || `http://127.0.0.1:${MLX_PORT}/v1/chat/completions`,
      OCR_URL: process.env.OCR_URL || `http://127.0.0.1:${MLX_PORT}/v1/chat/completions`,
      STT_URL: process.env.STT_URL || `http://127.0.0.1:${MLX_PORT}/v1/audio/transcriptions`,
      TTS_URL: process.env.TTS_URL || `http://127.0.0.1:${MLX_PORT}/v1/audio/speech`,
      MAIN_MODEL_NAME: process.env.MAIN_MODEL_NAME || MLX_MODEL,
      SMALL_MODEL_NAME: process.env.SMALL_MODEL_NAME || MLX_MODEL,
    };

    gatewayProc = spawn(binPath, [], { env, stdio: "ignore", detached: false });
    const ready = await waitForUrl(`${GATEWAY_URL}/health`, 30000);
    if (!ready) {
      dialog.showErrorBox("Cascade LLM failed to start", `Gateway did not become healthy on ${GATEWAY_URL}`);
      return false;
    }
  }
  return true;
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1320,
    height: 860,
    minWidth: 960,
    minHeight: 640,
    title: "Cascade LLM",
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
    },
  });
  mainWindow.loadURL(GATEWAY_URL);
  mainWindow.on("close", (e) => {
    if (process.platform === "darwin" && !quitting) {
      e.preventDefault();
      mainWindow.hide();
    }
  });
}

function createTray() {
  const icon = nativeImage.createEmpty();
  tray = new Tray(icon);
  tray.setTitle("Cascade");
  tray.setToolTip("Cascade LLM");
  tray.setContextMenu(Menu.buildFromTemplate([
    { label: "Open Cascade Studio", click: () => { if (mainWindow) { mainWindow.show(); mainWindow.focus(); } } },
    { type: "separator" },
    { label: "Quit Cascade LLM", click: () => { quitting = true; app.quit(); } },
  ]));
}

app.whenReady().then(async () => {
  const ok = await startServices();
  if (!ok) return;
  createWindow();
  if (process.platform === "darwin") createTray();
});

app.on("activate", () => {
  if (mainWindow) mainWindow.show();
});

app.on("before-quit", () => {
  quitting = true;
  if (gatewayProc && !gatewayProc.killed) gatewayProc.kill("SIGTERM");
  if (mlxProc && !mlxProc.killed) mlxProc.kill("SIGTERM");
});
