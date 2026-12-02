// IRIS AI dev launcher:  npm run dev   (from the project root or frontend/)
//  * backend: FastAPI/uvicorn on 127.0.0.1:<PORT from .env, default 8765> with --reload, so edits to backend/app
//    restart the server automatically (no stale server running old code)
//  * frontend: Vite with hot reload on 127.0.0.1:<IRIS_UI_PORT, default 5180> (strict, so it never silently moves
//    to a port the backend's origin check does not allow)
//  * opens the browser once the backend reports healthy; Ctrl+C stops both.
// Flags: --no-browser   --prod (serve the built UI from the backend instead of Vite, no reload)
import { spawn, spawnSync, execSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import net from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FRONTEND = path.join(ROOT, "frontend");
const BACKEND = path.join(ROOT, "backend");
const isWin = process.platform === "win32";
const PY = path.join(BACKEND, ".venv", isWin ? "Scripts/python.exe" : "bin/python");
const args = new Set(process.argv.slice(2));
const PROD = args.has("--prod");

const c = { cyan: (s) => `\x1b[36m${s}\x1b[0m`, green: (s) => `\x1b[32m${s}\x1b[0m`, red: (s) => `\x1b[31m${s}\x1b[0m`, yellow: (s) => `\x1b[33m${s}\x1b[0m` };
const fail = (msg) => { console.error(c.red(`\n${msg}\n`)); process.exit(1); };

// ---- .env (only PORT / ALLOWED_ORIGINS are read here; the backend loads the rest itself)
const env = {};
const envFile = path.join(ROOT, ".env");
if (!existsSync(envFile) && existsSync(path.join(ROOT, ".env.example"))) {
  console.log(c.yellow("No .env yet: copy .env.example to .env and put your GEMINI_API_KEY in it."));
}
if (existsSync(envFile)) {
  for (const line of readFileSync(envFile, "utf8").split(/\r?\n/)) {
    const m = line.match(/^\s*([A-Z0-9_]+)\s*=\s*(.*?)\s*$/);
    if (m) env[m[1]] = m[2];
  }
  if (!env.GEMINI_API_KEY && !process.env.GEMINI_API_KEY) {
    console.log(c.yellow("GEMINI_API_KEY is empty in .env: the local models will load, but Iris cannot answer until you add it."));
  }
}
const PORT = Number(process.env.PORT || env.PORT || 8765);
const UI_PORT = Number(process.env.IRIS_UI_PORT || 5180);

// ---- preconditions
if (!existsSync(PY)) fail("The Python backend is not installed yet. Run once:\n  powershell -ExecutionPolicy Bypass -File scripts\\install.ps1");
if (!existsSync(path.join(FRONTEND, "node_modules"))) {
  console.log(c.cyan("Installing frontend packages..."));
  const r = spawnSync("npm", ["install", "--no-fund", "--no-audit"], { cwd: FRONTEND, stdio: "inherit", shell: isWin });
  if (r.status !== 0) fail("npm install failed");
}

const portFree = (port) => new Promise((resolve) => {
  const s = net.createServer().once("error", () => resolve(false)).once("listening", () => s.close(() => resolve(true)));
  s.listen(port, "127.0.0.1");
});
if (!(await portFree(PORT))) fail(`Port ${PORT} is already in use. An older Iris server is probably still running: close its window (or end that python.exe), or set PORT in .env.`);
if (!PROD && !(await portFree(UI_PORT))) fail(`Port ${UI_PORT} is in use. Set another UI port, e.g. in PowerShell:  $env:IRIS_UI_PORT=5190; npm run dev`);

if (PROD) {
  console.log(c.cyan("Building the interface..."));
  const r = spawnSync("npm", ["run", "build"], { cwd: FRONTEND, stdio: "inherit", shell: isWin });
  if (r.status !== 0) fail("frontend build failed");
}

// ---- processes
const uiOrigins = [`http://127.0.0.1:${UI_PORT}`, `http://localhost:${UI_PORT}`, `http://127.0.0.1:${PORT}`, `http://localhost:${PORT}`];
const origins = [...new Set([...(env.ALLOWED_ORIGINS || "").split(",").map((s) => s.trim()).filter(Boolean), ...uiOrigins])];
const childEnv = { ...process.env, CACTUS_TELEMETRY: "0", PYTHONIOENCODING: "utf-8", PYTHONUNBUFFERED: "1", ALLOWED_ORIGINS: origins.join(","), IRIS_BACKEND_PORT: String(PORT) };

const children = [];
function run(name, cmd, cmdArgs, opts) {
  const p = spawn(cmd, cmdArgs, { ...opts, env: childEnv, stdio: "inherit" });
  p.on("exit", (code) => {
    if (!stopping) { console.error(c.red(`\n${name} exited (code ${code}). Stopping Iris.`)); shutdown(code ?? 1); }
  });
  children.push(p);
  return p;
}

const uvicornArgs = ["-m", "uvicorn", "app.main:app", "--app-dir", BACKEND, "--host", "127.0.0.1", "--port", String(PORT), "--log-level", "info"];
if (!PROD) uvicornArgs.push("--reload", "--reload-dir", path.join(BACKEND, "app"));
run("backend", PY, uvicornArgs, { cwd: ROOT });
if (!PROD) run("frontend", isWin ? "npm.cmd" : "npm", ["run", "dev:ui", "--", "--port", String(UI_PORT), "--strictPort"], { cwd: FRONTEND, shell: isWin });

let stopping = false;
function shutdown(code = 0) {
  if (stopping) return;
  stopping = true;
  for (const p of children) {
    try {
      if (isWin) execSync(`taskkill /pid ${p.pid} /T /F`, { stdio: "ignore" });
      else p.kill("SIGTERM");
    } catch { /* already gone */ }
  }
  process.exit(code);
}
process.on("SIGINT", () => shutdown(0));
process.on("SIGTERM", () => shutdown(0));

// ---- wait for the backend, then open the browser
const url = PROD ? `http://127.0.0.1:${PORT}` : `http://127.0.0.1:${UI_PORT}`;
for (let i = 0; i < 600 && !stopping; i++) {
  try {
    const r = await fetch(`http://127.0.0.1:${PORT}/api/health`);
    if (r.ok) break;
  } catch { /* not up yet */ }
  await new Promise((r) => setTimeout(r, 500));
}
console.log(c.green(`\n  IRIS AI is running ->  ${url}   (Ctrl+C to stop)\n`));
if (!args.has("--no-browser")) {
  if (isWin) spawn("cmd", ["/c", "start", "", url], { stdio: "ignore", detached: true });
  else spawn(process.platform === "darwin" ? "open" : "xdg-open", [url], { stdio: "ignore", detached: true });
}
