// Expert-sized ranges (0.45 MB) from 24 files of 128 MB in the browser's storage (in Windows' file cache), three ways: "hub" = what OPFSRangeReader does (a file belongs to one worker, the first worker collects and copies),
// "own" = every worker sends its part to the page, "shared" = all workers write into one SharedArrayBuffer. Then into mapped GPU buffers. node shared_read_probe.js <playwright> <profile>
const { chromium } = require(process.argv[2]); const http = require('http');
(async () => {
  const srv = http.createServer((q, r) => { r.writeHead(200, { 'Content-Type': 'text/html', 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'credentialless' }); r.end('<title>probe</title>'); }).listen(5393, '127.0.0.1');
  const c = await chromium.launchPersistentContext(process.argv[3], { channel: 'chrome', headless: true }), p = await c.newPage(); p.on('console', m => console.log('  page:', m.text())); await p.goto('http://127.0.0.1:5393/');
  const out = await p.evaluate(async () => {
    const F = 24, S = 2 ** 27, R = 471040, W = 8, root = await navigator.storage.getDirectory(), b = new Uint8Array(2 ** 25); for (let i = 0; i < b.length; i += 65536) crypto.getRandomValues(b.subarray(i, i + 65536));
    for (let f = 0; f < F; f++) { const w = await (await root.getFileHandle('p' + f, { create: true })).createWritable(); for (let i = 0; i < S / b.length; i++) await w.write(b); await w.close(); }
    const src = `const h = {}, kids = [], calls = new Map(); let id = 0; const open = f => h[f] ??= navigator.storage.getDirectory().then(d => d.getFileHandle('p' + f)).then(x => x.createSyncAccessHandle({ mode: 'read-only' }));
      const read = async (parts, out) => { for (const [f, at, to] of parts) (await open(f)).read(out.subarray(to, to + ${R}), { at }); };
      const serve = port => async ({ data: m }) => { if (m.kid) { kids.push(m.kid); m.kid.onmessage = e => { calls.get(e.data.id)(e.data.b); calls.delete(e.data.id); }; return; } if (m.hub) { m.hub.onmessage = serve(m.hub); return; }
        if (m.shared) { await read(m.parts, new Uint8Array(m.shared)); port.postMessage({ id: m.id }); return; }
        if (m.split) { const out = new Uint8Array(m.bytes), waits = m.split.map((parts, w) => { if (!parts.length) return; if (!w) return read(parts, out); const own = parts.map(([f, at], i) => [f, at, i * ${R}]), k = ++id; kids[w - 1].postMessage({ id: k, parts: own, bytes: parts.length * ${R} }); return new Promise(ok => calls.set(k, ok)).then(x => parts.forEach((q, i) => out.set(x.subarray(i * ${R}, (i + 1) * ${R}), q[2]))); }); await Promise.all(waits); port.postMessage({ id: m.id, b: out }, [out.buffer]); return; }
        const o = new Uint8Array(m.bytes); await read(m.parts, o); port.postMessage({ id: m.id, b: o }, [o.buffer]); }; onmessage = serve(self);`;
    const url = URL.createObjectURL(new Blob([src], { type: 'text/javascript' })), ws = Array.from({ length: W }, () => new Worker(url)), wait = new Map(); let id = 0; ws.forEach((w, i) => { w.onmessage = e => { wait.get(e.data.id)(e.data.b); wait.delete(e.data.id); }; w.onerror = e => console.log('worker', e.message); if (i) { const ch = new MessageChannel(); ws[0].postMessage({ kid: ch.port1 }, [ch.port1]); w.postMessage({ hub: ch.port2 }, [ch.port2]); } });
    const ask = (w, m) => new Promise(ok => { m.id = ++id; wait.set(m.id, ok); ws[w].postMessage(m); }), pick = (n, files) => { const f0 = Math.floor(Math.random() * F); return Array.from({ length: n }, (_, i) => [(f0 + i % files) % F, Math.floor(Math.random() * (S - R)), i * R]); };
    const byFile = q => { const s = Array.from({ length: W }, () => []); q.forEach(x => s[x[0] % W].push(x)); return s; }, inTurn = q => { const s = Array.from({ length: W }, () => []); q.forEach((x, i) => s[i % W].push(x)); return s; }, pool = new SharedArrayBuffer(R * 40);
    const ways = {
      hub: q => ask(0, { split: byFile(q), bytes: q.length * R }),
      own: q => Promise.all(inTurn(q).map((s, w) => s.length ? ask(w, { parts: s.map(([f, at], i) => [f, at, i * R]), bytes: s.length * R }) : 0)),
      shared: q => Promise.all(inTurn(q).map((s, w) => s.length ? ask(w, { parts: s, shared: pool }) : 0)) };
    const a = await navigator.gpu.requestAdapter(), dev = await a.requestDevice(), gpu = dev.createBuffer({ size: R * 40, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }), mid = l => +l.sort((x, y) => x - y)[l.length >> 1].toFixed(2), res = {};
    for (const n of [5, 8, 40]) for (const files of [1, 8]) { const line = []; for (const k in ways) { const ms = []; for (let r = 0; r < 14; r++) { const q = pick(n, files), t = performance.now(); await ways[k](q); ms.push(performance.now() - t); } line.push(`${k} ${mid(ms.slice(3))}`); } res[`${n} ranges in ${files} file(s), ms`] = line.join(', '); }
    { const full = [], held = []; for (let r = 0; r < 14; r++) { const q = pick(24, 8), t = performance.now(); await ways.shared(q); const m = performance.now(), s = dev.createBuffer({ size: R * 24, usage: GPUBufferUsage.COPY_SRC, mappedAtCreation: true }); new Uint8Array(s.getMappedRange()).set(new Uint8Array(pool, 0, R * 24)); s.unmap(); const e = dev.createCommandEncoder(); e.copyBufferToBuffer(s, 0, gpu, 0, R * 24); dev.queue.submit([e.finish()]); held.push(performance.now() - m); await dev.queue.onSubmittedWorkDone(); full.push(performance.now() - t); s.destroy(); } res['8 experts of 3 parts, shared, to the GPU, ms: all / page blocked'] = `${mid(full.slice(3))} / ${mid(held.slice(3))}`; }
    return res;
  }); for (const k in out) console.log(`${k}: ${out[k]}`);
  await c.close(); srv.close();
})().catch(e => { console.log('FAILED', e.message.slice(0, 400)); process.exit(1); });
