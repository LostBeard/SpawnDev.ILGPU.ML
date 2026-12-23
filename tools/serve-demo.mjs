// Minimal static file server for the published Blazor Demo.
// COOP/COEP credentialless so SharedArrayBuffer / Wasm threads work (matches PMT).
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = process.argv[2]
  ? path.resolve(process.argv[2])
  : path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../publish-demo-audit/wwwroot");
const PORT = Number(process.argv[3] || 5000);
// A folder with models in the layout {owner}/{name}/{file}, or Hugging Face's cache folder (hub): served as /models/{owner}/{name}/resolve/{revision}/{file} for the
// AI Chat page's here=1, with ranges and without reading a file into memory (they have tens of GB).
const MODELS = process.argv[4] ? path.resolve(process.argv[4]) : null;

function modelFile(urlPath) {
  const m = /^\/models\/([\w.-]+)\/([\w.-]+)\/resolve\/[\w.-]+\/(.+)$/.exec(urlPath);
  if (!MODELS || !m) return null;
  const inside = (f) => f.startsWith(MODELS + path.sep);      // owner and name can be ".." too
  const plain = path.join(MODELS, m[1], m[2], m[3]);
  if (!inside(plain)) return null;
  if (fs.existsSync(plain)) return plain;
  const snapshots = path.join(MODELS, `models--${m[1]}--${m[2]}`, "snapshots");
  if (!fs.existsSync(snapshots)) return null;
  return fs.readdirSync(snapshots).map((s) => path.join(snapshots, s, m[3])).find((f) => inside(f) && fs.existsSync(f)) ?? null;
}

function sendModel(req, res, file) {
  const size = fs.statSync(file).size, r = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || "");
  const from = r ? Number(r[1]) : 0, to = r && r[2] ? Math.min(Number(r[2]), size - 1) : size - 1;
  if (from >= size) return send(res, 416, "", { "Content-Range": `bytes */${size}` });
  res.writeHead(r ? 206 : 200, {
    "Cross-Origin-Resource-Policy": "same-origin", "Content-Type": "application/octet-stream", "Accept-Ranges": "bytes", "Content-Length": to - from + 1,
    ETag: `"${size}-${Math.round(fs.statSync(file).mtimeMs)}"`, ...(r ? { "Content-Range": `bytes ${from}-${to}/${size}` } : {}),
  });
  if (req.method === "HEAD") return res.end();
  const s = fs.createReadStream(file, { start: from, end: to, highWaterMark: 4 << 20 });
  s.on("error", () => res.destroy()); res.on("close", () => s.destroy()); s.pipe(res);
}

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript",
  ".mjs": "application/javascript",
  ".css": "text/css",
  ".json": "application/json",
  ".wasm": "application/wasm",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
  ".woff": "font/woff",
  ".woff2": "font/woff2",
  ".ttf": "font/ttf",
  ".map": "application/json",
  ".txt": "text/plain",
  ".bin": "application/octet-stream",
  ".onnx": "application/octet-stream",
  ".tflite": "application/octet-stream",
  ".gguf": "application/octet-stream",
  ".wav": "audio/wav",
  ".mp3": "audio/mpeg",
  ".br": "application/octet-stream",
  ".gz": "application/octet-stream",
};

function send(res, status, body, headers = {}) {
  res.writeHead(status, {
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "credentialless",
    ...headers,
  });
  res.end(body);
}

const server = http.createServer((req, res) => {
  try {
    let urlPath = decodeURIComponent((req.url || "/").split("?")[0]);
    if (urlPath.startsWith("/models/")) {
      const model = modelFile(urlPath);
      return model ? sendModel(req, res, model) : send(res, 404, "no such model file");
    }
    if (urlPath.endsWith("/")) urlPath += "index.html";
    let filePath = path.join(ROOT, urlPath);
    if (!filePath.startsWith(ROOT)) return send(res, 403, "forbidden");

    if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      // SPA fallback for Blazor routes
      filePath = path.join(ROOT, "index.html");
    }
    if (!fs.existsSync(filePath)) return send(res, 404, "not found");

    const ext = path.extname(filePath).toLowerCase();
    const data = fs.readFileSync(filePath);
    send(res, 200, data, {
      "Content-Type": MIME[ext] || "application/octet-stream",
      "Cache-Control": "no-cache",
    });
  } catch (e) {
    send(res, 500, String(e));
  }
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`Serving ${ROOT}`);
  console.log(`http://127.0.0.1:${PORT}/  (COOP/COEP credentialless)`);
});
