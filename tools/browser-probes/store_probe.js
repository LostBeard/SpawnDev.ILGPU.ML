// What a browser tab can do for Qwen4's experts (2.3 MB each, 20 GB in all): GPU buffer limits, uploads from memory, memory a tab may hold. The runner watches the PC's free RAM and stops the page's allocations.
// node store_probe.js <playwright folder> <profile folder> [most GB in memory]
const { chromium } = require(process.argv[2]); const { execSync } = require('child_process'); const http = require('http');
const free = () => +execSync('powershell -NoProfile -Command "[int](Get-Counter \'\\Memory\\Available MBytes\').CounterSamples[0].CookedValue"').toString();
(async () => {
  const srv = http.createServer((q, r) => { r.writeHead(200, { 'Content-Type': 'text/html', 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'credentialless' }); r.end('<title>probe</title>'); }).listen(5393, '127.0.0.1');
  const ctx = await chromium.launchPersistentContext(process.argv[3], { channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=d3d11'] }); const page = await ctx.newPage(); page.on('console', m => console.log('   page:', m.text()));
  await page.goto('http://127.0.0.1:5393/');
  console.log(JSON.stringify(await page.evaluate(async () => {
    const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }), i = a.info, l = a.limits;
    window.dev = await a.requestDevice({ requiredLimits: { maxBufferSize: l.maxBufferSize, maxStorageBufferBindingSize: l.maxStorageBufferBindingSize, maxStorageBuffersPerShaderStage: l.maxStorageBuffersPerShaderStage } }); dev.lost.then(e => console.log('DEVICE LOST', e.message));
    return { gpu: `${i.vendor} ${i.architecture} ${i.description}`, maxBufferMB: l.maxBufferSize / 2 ** 20, maxBindingMB: l.maxStorageBufferBindingSize / 2 ** 20, storageBuffers: l.maxStorageBuffersPerShaderStage };
  })));
  // uploads: 32 experts of 2.3 MB from one big array to slots of one buffer, as writeBuffer; the queue's end is the clock
  console.log('uploads', JSON.stringify(await page.evaluate(async () => {
    const E = 2301952, n = 32, src = new Uint8Array(E * 64); for (let i = 0; i < src.length; i += 4096) src[i] = i; const out = [];
    const b = dev.createBuffer({ size: E * n, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    for (let r = 0; r < 5; r++) { await dev.queue.onSubmittedWorkDone(); const t = performance.now(); for (let k = 0; k < n; k++) dev.queue.writeBuffer(b, k * E, src, ((k * 37) % 64) * E, E); const q = performance.now() - t; await dev.queue.onSubmittedWorkDone(); out.push([+(q / n).toFixed(2), +((performance.now() - t) / n).toFixed(2)]); }
    b.destroy(); return { msPerExpert_queued_done: out };
  })));
  // GPU pool: buffers of 1 GB until one is refused
  console.log('pool', JSON.stringify(await page.evaluate(async () => {
    const held = []; let why = '';
    for (let g = 0; g < 11; g++) { dev.pushErrorScope('out-of-memory'); dev.pushErrorScope('validation'); const b = dev.createBuffer({ size: 2 ** 30, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); dev.queue.writeBuffer(b, 0, new Uint8Array(1024)); const v = await dev.popErrorScope(), o = await dev.popErrorScope(); if (v || o) { why = (v || o).message.slice(0, 160); break; } held.push(b); }
    await dev.queue.onSubmittedWorkDone(); const n = held.length; held.forEach(b => b.destroy()); return { oneGBBuffers: n, why };
  })));
  // experts from a file in the browser's storage: 2.3 MB ranges at random places, 1 / 4 / 8 workers with sync handles; the file was just written, so Windows has it in RAM. Then the whole way: read, hand over, writeBuffer
  console.log('storage', JSON.stringify(await page.evaluate(async () => {
    const E = 2301952, GB = 4, root = await navigator.storage.getDirectory(), h = await root.getFileHandle('experts.bin', { create: true }), out = {};
    if ((await h.getFile()).size < GB * 2 ** 30) { const t = performance.now(), w = await h.createWritable(), c = new Uint8Array(2 ** 26); for (let i = 0; i < c.length; i += 65536) crypto.getRandomValues(c.subarray(i, i + 65536)); for (let i = 0; i < GB * 16; i++) await w.write(c); await w.close(); out.written_MBs = Math.round(GB * 1024 / ((performance.now() - t) / 1000)); }
    const src = `let a; onmessage = async e => { if (!a) a = await (await (await navigator.storage.getDirectory()).getFileHandle('experts.bin')).createSyncAccessHandle({ mode: 'read-only' }); const b = new Uint8Array(e.data.E); a.read(b, { at: e.data.at }); postMessage(b, [b.buffer]); }`, url = URL.createObjectURL(new Blob([src], { type: 'text/javascript' }));
    const total = Math.floor(GB * 2 ** 30 / E), pool = dev.createBuffer({ size: E * 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    for (const k of [1, 4, 8]) {
      const ws = Array.from({ length: k }, () => new Worker(url)), ask = (w, at) => new Promise((ok, no) => { w.onmessage = m => ok(m.data); w.onerror = m => no(new Error(m.message)); w.postMessage({ E, at }); });
      await Promise.all(ws.map(w => ask(w, 0)));
      for (const gpu of [false, true]) { const ms = []; for (let r = 0; r < 4; r++) { let i = 0; const n = 48; await dev.queue.onSubmittedWorkDone(); const t = performance.now(); await Promise.all(ws.map(async w => { while (i < n) { const s = i++, b = await ask(w, Math.floor(Math.random() * total) * E); if (gpu) dev.queue.writeBuffer(pool, s * E, b); } })); if (gpu) await dev.queue.onSubmittedWorkDone(); ms.push(+((performance.now() - t) / n).toFixed(2)); } out[`${k} workers${gpu ? ', to the GPU' : ''}, ms an expert`] = ms; }
      ws.forEach(w => w.terminate());
    }
    pool.destroy(); return out;
  })));
  // memory: arrays of 512 MB, every page touched, while the PC keeps 4 GB free
  const most = +(process.argv[4] || 20); let held = 0, last = ''; const start = free();
  for (; held < most; held += .5) {
    if (free() < 4500) { last = `stopped by the runner: ${free()} MB of RAM left`; break; }
    const e = await page.evaluate(() => { try { (window.keep ??= []).push(new Uint8Array(2 ** 29)); const a = keep[keep.length - 1]; for (let i = 0; i < a.length; i += 4096) a[i] = 1; return ''; } catch (e) { return e.message; } }).catch(e => 'page: ' + e.message.slice(0, 120));
    if (e) { last = e; break; }
  }
  console.log(`memory: ${held} GB held by the tab in arrays of 512 MB; ${last || 'the limit asked for'}; free RAM ${start} MB before, ${free()} at the end`);
  // Tuvok's question: 1, 8 and 40 ranges of 0.45 MB in one call, first time (the memory test has pushed the file out of Windows' cache) and again, 8 workers
  await page.reload(); await page.waitForTimeout(3000); console.log(`free RAM after the page let go: ${free()} MB`);
  console.log('ranges of 0.45 MB', JSON.stringify(await page.evaluate(async () => {
    const R = 471040, size = (await (await (await navigator.storage.getDirectory()).getFileHandle('experts.bin')).getFile()).size, total = Math.floor(size / R), out = {};
    const src = `let a; onmessage = async e => { if (!a) a = await (await (await navigator.storage.getDirectory()).getFileHandle('experts.bin')).createSyncAccessHandle({ mode: 'read-only' }); const { at, R } = e.data, b = new Uint8Array(at.length * R); at.forEach((o, i) => a.read(b.subarray(i * R, (i + 1) * R), { at: o })); postMessage(b, [b.buffer]); }`, url = URL.createObjectURL(new Blob([src], { type: 'text/javascript' }));
    const ws = Array.from({ length: 8 }, () => new Worker(url)), ask = (w, at) => new Promise((ok, no) => { w.onmessage = m => ok(m.data); w.onerror = m => no(new Error(m.message)); w.postMessage({ at, R }); }); await Promise.all(ws.map(w => ask(w, [])));
    const call = async at => { const t = performance.now(); await Promise.all(ws.map((w, k) => { const own = at.filter((_, i) => i % 8 == k); return own.length ? ask(w, own) : 0; })); return performance.now() - t; }, mid = l => +l.sort((a, b) => a - b)[l.length >> 1].toFixed(1);
    for (const n of [1, 8, 40]) { const cold = [], warm = []; for (let r = 0; r < 9; r++) { const at = Array.from({ length: n }, () => Math.floor(Math.random() * total) * R); cold.push(await call(at)); warm.push(await call(at)); } out[`${n} ranges, ms a call, cold / repeated (median of 9)`] = [mid(cold), mid(warm), 'cold all: ' + cold.map(v => v.toFixed(0)).join(' ')]; }
    ws.forEach(w => w.terminate()); return out;
  })));
  await ctx.close(); srv.close();
})().catch(e => { console.log('FAILED', e.message); process.exit(1); });
