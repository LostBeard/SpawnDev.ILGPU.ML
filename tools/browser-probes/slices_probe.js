// Ranges the size of an expert's tensors from the browser's storage, in the system's cache: blob slices (32 at once, then each file asked again, one after another, as SpawnJS's OPFSRangeReader does it without workers) in the page and in a SharedWorker,
// and what the asking costs when all files are asked at once; many small files, because a stored model has one for each 128 MB and a call touches nearly as many files as it has ranges;
// against 8 workers with sync access handles. Says what a SharedWorker has, too. node slices_probe.js <playwright> <profile>
const { chromium } = require(process.argv[2]), http = require('http');
const FILES = 64, SIZE = 2 ** 24, R = 471040;
const slices = `async (R, FILES, SIZE, counts) => {
  const dir = await navigator.storage.getDirectory(), hs = [], fs = []; for (let i = 0; i < FILES; i++) { hs.push(await dir.getFileHandle('slices' + i)); fs.push(await hs[i].getFile()); }
  const blob = new Blob(fs), mid = l => { const s = [...l].sort((a, b) => a - b); return s[s.length >> 1].toFixed(1) + ' (' + s[0].toFixed(1) + ' to ' + s[s.length - 1].toFixed(1) + ')'; }, out = {};
  const call = async at => { const t = performance.now(), all = new Uint8Array(at.length * R); for (let k = 0; k < at.length; k += 32) await Promise.all(at.slice(k, k + 32).map(async (o, i) => all.set(new Uint8Array(await blob.slice(o, o + R).arrayBuffer()), (k + i) * R)));
    const read = performance.now() - t; for (const f of new Set(at.map(o => Math.floor(o / SIZE)))) await hs[f].getFile(); const one = performance.now() - t - read, u = performance.now(); await Promise.all([...new Set(at.map(o => Math.floor(o / SIZE)))].map(f => hs[f].getFile())); return [read, one, performance.now() - u]; };
  for (const n of counts) { const a = [], b = [], c = []; for (let r = 0; r < 21; r++) { const at = Array.from({ length: n }, () => Math.floor(Math.random() * (FILES * SIZE - R))); const [x, y, z] = await call(at); if (r) { a.push(x); b.push(y); c.push(z); } } out[n + ' ranges, ms: read and copied / files asked one by one / all at once'] = mid(a) + ' / ' + mid(b) + ' / ' + mid(c); }
  return out; }`;
(async () => {
  const head = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' };
  const srv = http.createServer((q, r) => {
    if (q.url == '/shared.js') { r.writeHead(200, { ...head, 'Content-Type': 'text/javascript' }); r.end(`onconnect = e => { const p = e.ports[0]; p.onmessage = async m => { try { p.postMessage({ has: { Worker: typeof Worker, SharedArrayBuffer: typeof SharedArrayBuffer, isolated: self.crossOriginIsolated, syncHandle: 'createSyncAccessHandle' in FileSystemFileHandle.prototype, gpu: !!navigator.gpu }, times: await (${slices})(...m.data) }); } catch (x) { p.postMessage({ failed: String(x) }); } }; };`); }
    else { r.writeHead(200, { ...head, 'Content-Type': 'text/html' }); r.end('<title>probe</title>'); } }).listen(5394, '127.0.0.1');
  const c = await chromium.launchPersistentContext(process.argv[3], { channel: 'chrome', headless: true }), p = await c.newPage(); await p.goto('http://127.0.0.1:5394/');
  await p.evaluate(async ([FILES, SIZE]) => { const dir = await navigator.storage.getDirectory(), b = new Uint8Array(2 ** 24); for (let i = 0; i < b.length; i += 65536) crypto.getRandomValues(b.subarray(i, i + 65536)); for (let f = 0; f < FILES; f++) { const w = await (await dir.getFileHandle('slices' + f, { create: true })).createWritable(); for (let n = 0; n < SIZE; n += b.length) await w.write(b); await w.close(); } }, [FILES, SIZE]);
  const counts = [3, 15, 40];
  for (let round = 0; round < 2; round++) {
    console.log('slices, page:', JSON.stringify(await p.evaluate(`(${slices})(${R}, ${FILES}, ${SIZE}, ${JSON.stringify(counts)})`), null, 1));
    console.log('slices, SharedWorker:', JSON.stringify(await p.evaluate(a => new Promise(ok => { const s = new SharedWorker('/shared.js'); s.port.onmessage = m => ok(m.data); s.port.postMessage(a); }), [R, FILES, SIZE, counts]), null, 1));
    console.log('8 workers, sync handles, one SharedArrayBuffer:', JSON.stringify(await p.evaluate(async ([R, FILES, SIZE, counts]) => {
      const url = URL.createObjectURL(new Blob([`const a = {}; onmessage = async e => { const { open, at, to, R, size, all } = e.data; if (open) for (const f of open) a[f] = await (await (await navigator.storage.getDirectory()).getFileHandle('slices' + f)).createSyncAccessHandle({ mode: 'read-only' }); if (at) at.forEach((o, i) => a[Math.floor(o / size)].read(new Uint8Array(all, to[i] * R, R), { at: Math.min(o % size, size - R) })); postMessage(1); }`], { type: 'text/javascript' }));
      const ws = Array.from({ length: 8 }, () => new Worker(url)), ask = (w, m) => new Promise((ok, no) => { w.onmessage = ok; w.onerror = x => no(new Error(x.message)); w.postMessage(m); }); await Promise.all(ws.map((w, k) => ask(w, { open: Array.from({ length: FILES }, (_, f) => f).filter(f => f % 8 == k) }))); const out = {};
      for (const n of counts) { const l = [], all = new SharedArrayBuffer(n * R); for (let r = 0; r < 21; r++) { const at = Array.from({ length: n }, () => Math.floor(Math.random() * (FILES * SIZE - R))), t = performance.now(); await Promise.all(ws.map((w, k) => { const own = at.map((o, i) => [o, i]).filter(x => Math.floor(x[0] / SIZE) % 8 == k); return own.length ? ask(w, { at: own.map(x => x[0]), to: own.map(x => x[1]), R, size: SIZE, all }) : 0; })); if (r) l.push(performance.now() - t); } l.sort((a, b) => a - b); out[n + ' ranges, ms'] = `${l[l.length >> 1].toFixed(1)} (${l[0].toFixed(1)} to ${l[l.length - 1].toFixed(1)})`; }
      await Promise.all(ws.map(w => w.terminate())); return out; }, [R, FILES, SIZE, counts]), null, 1));
  }
  await p.evaluate(async FILES => { const dir = await navigator.storage.getDirectory(); for (let f = 0; f < FILES; f++) await dir.removeEntry('slices' + f).catch(() => 0); }, FILES);
  await c.close(); srv.close();
})().catch(e => { console.log('FAILED', e.message.slice(0, 400)); process.exit(1); });
