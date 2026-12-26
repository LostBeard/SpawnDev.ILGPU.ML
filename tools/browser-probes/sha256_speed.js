// How fast is a SHA-256 that goes on part by part in a worker? Plain JavaScript against the same loop in WebAssembly (written by hand below, no SIMD), in Chrome, on parts of 64 MiB as the downloader
// writes them; crypto.subtle beside them, which wants everything at once.      node tools/browser-probes/sha256_speed.js [MB]
const { chromium } = require(process.env.PW || 'L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core'); const crypto = require('crypto');
const MB = +(process.argv[2] || 512);
const K = [...Array(64)].map(() => 0); { let n = 0; for (let c = 2; n < 64; c++) { let p = true; for (let d = 2; d * d <= c; d++) if (c % d === 0) { p = false; break; } if (p) { const r = Math.cbrt(c); K[n++] = Math.floor((r - Math.floor(r)) * 2 ** 32) >>> 0; } } }
// The WebAssembly module as bytes: memory imported, one function blocks(ptr, count) that runs the compression over 64-byte blocks; state at 0 (8 words), K at 64, W at 320.
function wasm() {
  const leb = v => { const o = []; do { let b = v & 127; v >>>= 7; if (v) b |= 128; o.push(b); } while (v); return o; }, sleb = v => { const o = []; for (;;) { const b = v & 127; v >>= 7; if ((v === 0 && !(b & 64)) || (v === -1 && (b & 64))) { o.push(b); return o; } o.push(b | 128); } };
  const get = i => [0x20, ...leb(i)], set = i => [0x21, ...leb(i)], tee = i => [0x22, ...leb(i)], c = v => [0x41, ...sleb(v)], load = o => [0x28, 2, ...leb(o)], store = o => [0x36, 2, ...leb(o)], add = 0x6A, and = 0x71, xor = 0x73, shr = 0x76, rotr = 0x78;
  // params: 0 ptr, 1 count; locals: 2..9 a..h, 10 t1, 11 x, 12 i(unused)
  const b = [], st = r => r, V = [2, 3, 4, 5, 6, 7, 8, 9]; let body = [];
  const bswap = [...tee(11), ...c(8), rotr, ...c(0xFF00FF00 | 0), and, ...get(11), ...c(24), rotr, ...c(0x00FF00FF), and, 0x72];
  body.push(0x03, 0x40);      // loop
  for (let i = 0; i < 16; i++) body.push(...c(0), ...get(0), ...load(i * 4), ...bswap, ...store(320 + i * 4));
  for (let i = 16; i < 64; i++) {
    const w = j => [...c(0), ...load(320 + j * 4)];
    body.push(...c(0), ...w(i - 15), ...tee(11), ...c(7), rotr, ...get(11), ...c(18), rotr, xor, ...get(11), ...c(3), shr, xor, ...w(i - 2), ...tee(11), ...c(17), rotr, ...get(11), ...c(19), rotr, xor, ...get(11), ...c(10), shr, xor, add, ...w(i - 7), add, ...w(i - 16), add, ...store(320 + i * 4));
  }
  for (let i = 0; i < 8; i++) body.push(...c(0), ...load(i * 4), ...set(V[i]));
  for (let i = 0; i < 64; i++) {      // the letters move, not the values
    const v = k => V[((k - i) % 8 + 8) % 8], [A, B, C, D, E, F, G, H] = [0, 1, 2, 3, 4, 5, 6, 7].map(v);
    body.push(...get(H), ...get(E), ...c(6), rotr, ...get(E), ...c(11), rotr, xor, ...get(E), ...c(25), rotr, xor, add, ...get(F), ...get(G), xor, ...get(E), and, ...get(G), xor, add, ...c(K[i] | 0), add, ...c(0), ...load(320 + i * 4), add, ...set(10));
    body.push(...get(D), ...get(10), add, ...set(D), ...get(10), ...get(A), ...c(2), rotr, ...get(A), ...c(13), rotr, xor, ...get(A), ...c(22), rotr, xor, add, ...get(A), ...get(B), xor, ...get(C), and, ...get(A), ...get(B), and, xor, add, ...set(H));
  }
  for (let i = 0; i < 8; i++) body.push(...c(0), ...c(0), ...load(i * 4), ...get(V[i]), add, ...store(i * 4));
  body.push(...get(0), ...c(64), add, ...set(0), ...get(1), ...c(-1), add, ...tee(1), 0x0D, 0, 0x0B);
  const fn = [1, ...leb(11), 0x7F, ...body, 0x0B], sec = (id, d) => [id, ...leb(d.length), ...d], s = t => [t.length, ...Buffer.from(t)];
  return [0, 0x61, 0x73, 0x6D, 1, 0, 0, 0, ...sec(1, [1, 0x60, 2, 0x7F, 0x7F, 0]), ...sec(2, [1, ...s('e'), ...s('m'), 2, 0, 1]), ...sec(3, [1, 0]), ...sec(7, [1, ...s('blocks'), 0, 0]), ...sec(10, [1, ...leb(fn.length), ...fn])];
}
const worker = `onmessage = async ({ data: { parts, K, code } }) => { const out = {}, H0 = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19], total = parts.reduce((n, p) => n + p.length, 0), hex = h => Array.from(h, x => (x >>> 0).toString(16).padStart(8, '0')).join('');
  const last = () => { const t = new Uint8Array(64); t[0] = 128; new DataView(t.buffer).setUint32(56, Math.floor(total / 2 ** 29)); new DataView(t.buffer).setUint32(60, (total * 8) >>> 0); return t; };      // the parts are whole blocks
  { const k = new Int32Array(K), w = new Int32Array(64), h = new Int32Array(H0); const run = p => { const v = new DataView(p.buffer, p.byteOffset); for (let o = 0; o < p.length; o += 64) { for (let i = 0; i < 16; i++) w[i] = v.getInt32(o + i * 4); for (let i = 16; i < 64; i++) { const x = w[i - 15], y = w[i - 2]; w[i] = (((x >>> 7 | x << 25) ^ (x >>> 18 | x << 14) ^ x >>> 3) + ((y >>> 17 | y << 15) ^ (y >>> 19 | y << 13) ^ y >>> 10) + w[i - 7] + w[i - 16]) | 0; }
      let a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], q = h[7]; for (let i = 0; i < 64; i++) { const t = (q + ((e >>> 6 | e << 26) ^ (e >>> 11 | e << 21) ^ (e >>> 25 | e << 7)) + ((f ^ g) & e ^ g) + k[i] + w[i]) | 0; q = g; g = f; f = e; e = (d + t) | 0; const u = (t + ((a >>> 2 | a << 30) ^ (a >>> 13 | a << 19) ^ (a >>> 22 | a << 10)) + ((a ^ b) & c ^ a & b)) | 0; d = c; c = b; b = a; a = u; } h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += q; } };
    const t = performance.now(); for (const p of parts) run(p); run(last()); out.js = [total / 1e6 / ((performance.now() - t) / 1000), hex(h)]; }
  { const m = new WebAssembly.Memory({ initial: 1 + 16 }), i = (await WebAssembly.instantiate(new Uint8Array(code), { e: { m } })).instance.exports, u = new Uint8Array(m.buffer), s = new Int32Array(m.buffer, 0, 8); s.set(H0); const t = performance.now(), STEP = 1 << 20; for (const p of [...parts, last()]) for (let o = 0; o < p.length; o += STEP) { const n = Math.min(STEP, p.length - o); u.set(p.subarray(o, o + n), 65536); i.blocks(65536, n / 64); } out.wasm = [total / 1e6 / ((performance.now() - t) / 1000), hex(s)]; }
  { const all = new Uint8Array(total); let o = 0; for (const p of parts) { all.set(p, o); o += p.length; } const t = performance.now(), d = new Uint8Array(await crypto.subtle.digest('SHA-256', all)); out.subtle = [total / 1e6 / ((performance.now() - t) / 1000), Array.from(d, x => x.toString(16).padStart(2, '0')).join('')]; }
  postMessage(out); };`;
(async () => {
  const b = await chromium.launch({ executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless: true }), p = await b.newPage(); await p.route('**/*', r => r.fulfill({ contentType: 'text/html', body: '<p>empty' })); await p.goto('https://speed.test/');      // crypto.subtle wants https; nothing leaves this PC
  const r = await p.evaluate(async ({ MB, K, code, worker }) => {
    const parts = []; for (let i = 0; i < MB / 64; i++) { const u = new Uint8Array(64 << 20), w = new Uint32Array(u.buffer); let x = 7 + i; for (let k = 0; k < w.length; k++) w[k] = x = (Math.imul(x, 1664525) + 1013904223) >>> 0; parts.push(u); }
    const w = new Worker(URL.createObjectURL(new Blob([worker], { type: 'text/javascript' }))); const rounds = []; for (let i = 0; i < 3; i++) rounds.push(await new Promise((f, e) => { w.onmessage = m => f(m.data); w.onerror = m => e(new Error(m.message)); w.postMessage({ parts, K, code }); })); return rounds;
  }, { MB, K, code: wasm(), worker });
  const h = crypto.createHash('sha256'); for (let i = 0; i < MB / 64; i++) { const w = new Uint32Array((64 << 20) / 4); let x = 7 + i; for (let k = 0; k < w.length; k++) w[k] = x = (Math.imul(x, 1664525) + 1013904223) >>> 0; h.update(Buffer.from(w.buffer)); } const want = h.digest('hex');
  for (const k of ['js', 'wasm', 'subtle']) console.log(`${k.padEnd(7)} ${r.map(x => x[k][0].toFixed(0)).join(', ')} MB/s, ${r.every(x => x[k][1] === want) ? 'right' : 'WRONG ' + r[0][k][1]}`); await b.close();
})();
