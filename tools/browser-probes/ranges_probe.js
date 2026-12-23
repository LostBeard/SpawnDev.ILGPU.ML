// 1, 8 and 40 ranges of 0.45 MB from a 4 GB file in the browser's storage, truly cold (purge.py between two browser starts, every place read once) and again; one worker against eight. node ranges_probe.js <playwright> <profile>
const { chromium } = require(process.argv[2]); const { execSync } = require('child_process'); const http = require('http');
(async () => {
  const srv = http.createServer((q, r) => { r.writeHead(200, { 'Content-Type': 'text/html' }); r.end('<title>probe</title>'); }).listen(5393, '127.0.0.1');
  const open = async () => { const c = await chromium.launchPersistentContext(process.argv[3], { channel: 'chrome', headless: true }), p = await c.newPage(); await p.goto('http://127.0.0.1:5393/'); return [c, p]; };
  let [c, p] = await open();
  await p.evaluate(async () => { const h = await (await navigator.storage.getDirectory()).getFileHandle('experts.bin', { create: true }), w = await h.createWritable(), b = new Uint8Array(2 ** 26); for (let i = 0; i < b.length; i += 65536) crypto.getRandomValues(b.subarray(i, i + 65536)); for (let i = 0; i < 64; i++) await w.write(b); await w.close(); });
  await c.close();
  for (const workers of [8, 1]) {
    console.log(execSync(`python tools/browser-probes/purge.py "${process.argv[3]}"`).toString().trim()); [c, p] = await open();
    console.log(`${workers} worker(s):`, JSON.stringify(await p.evaluate(async W => {
      const R = 471040, total = Math.floor(4 * 2 ** 30 / R), out = {}, places = Array.from({ length: total }, (_, i) => i); for (let i = total - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [places[i], places[j]] = [places[j], places[i]]; }
      const src = `let a; onmessage = async e => { if (!a) a = await (await (await navigator.storage.getDirectory()).getFileHandle('experts.bin')).createSyncAccessHandle({ mode: 'read-only' }); const { at, R } = e.data, b = new Uint8Array(at.length * R); at.forEach((o, i) => a.read(b.subarray(i * R, (i + 1) * R), { at: o })); postMessage(b, [b.buffer]); }`, url = URL.createObjectURL(new Blob([src], { type: 'text/javascript' }));
      const ws = Array.from({ length: W }, () => new Worker(url)), ask = (w, at) => new Promise((ok, no) => { w.onmessage = m => ok(m.data); w.onerror = m => no(new Error(m.message)); w.postMessage({ at, R }); }); await Promise.all(ws.map(w => ask(w, [])));
      const call = async at => { const t = performance.now(); await Promise.all(ws.map((w, k) => { const own = at.filter((_, i) => i % W == k); return own.length ? ask(w, own) : 0; })); return performance.now() - t; }, show = l => { const s = [...l].sort((a, b) => a - b); return `${s[s.length >> 1].toFixed(1)} (${s[0].toFixed(1)} to ${s[s.length - 1].toFixed(1)})`; };
      for (const n of [1, 8, 40]) { const cold = [], again = []; for (let r = 0; r < 11; r++) { const at = places.splice(0, n).map(i => i * R); cold.push(await call(at)); again.push(await call(at)); } out[`${n} ranges, ms: cold / again`] = show(cold) + ' / ' + show(again); }
      return out;
    }, workers))); await c.close();
  }
  srv.close();
})().catch(e => { console.log('FAILED', e.message.slice(0, 400)); process.exit(1); });
