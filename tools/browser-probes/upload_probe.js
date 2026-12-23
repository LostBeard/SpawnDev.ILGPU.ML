// Ways to bring experts (1.375 MB) to the GPU from an array in the tab, 1 and 8 at once: how long the calling thread is blocked, and until the queue is done. Then 2, 4, 6, 8 GB of pool in 2 GB buffers, filled
// completely, read by a compute shader (sum checked; its speed says whether the buffer is in GPU memory). node upload_probe.js <playwright folder> <profile folder>
const { chromium } = require(process.argv[2]); const { execSync } = require('child_process'); const http = require('http');
const card = () => execSync('nvidia-smi --query-gpu=memory.used,clocks.sm --format=csv,noheader').toString().trim();
(async () => {
  const srv = http.createServer((q, r) => { r.writeHead(200, { 'Content-Type': 'text/html', 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'credentialless' }); r.end('<title>probe</title>'); }).listen(5393, '127.0.0.1');
  const ctx = await chromium.launchPersistentContext(process.argv[3], { channel: 'chrome', headless: true }), page = await ctx.newPage(); await page.goto('http://127.0.0.1:5393/'); console.log('card before', card());
  const ways = await page.evaluate(async () => {
    const a = await navigator.gpu.requestAdapter(), l = a.limits; window.dev = await a.requestDevice({ requiredLimits: { maxBufferSize: l.maxBufferSize, maxStorageBufferBindingSize: l.maxStorageBufferBindingSize } }); dev.addEventListener('uncapturederror', e => (window.errors ??= []).push(e.error.message.slice(0, 200)));
    const E = 1441792, S = 48, q = dev.queue, now = () => performance.now(), src = new Uint8Array(E * S), sab = new Uint8Array(new SharedArrayBuffer(E * S)); for (let i = 0; i < src.length; i += 4096) src[i] = sab[i] = i;
    const pool = dev.createBuffer({ size: E * S, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }), ring = Array.from({ length: 16 }, () => { const b = dev.createBuffer({ size: E, usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC, mappedAtCreation: true }); return { b, ready: Promise.resolve() }; }); let turn = 0, wait = 0;
    const from = (s, k) => s.subarray((k % S) * E, (k % S) * E + E), copy = (e, b, k) => e.copyBufferToBuffer(b, 0, pool, (k % S) * E, E), out = { adapter: `${a.info.vendor} ${a.info.architecture}`, isolated: crossOriginIsolated };
    const run = {
      'writeBuffer, array': async (n, k) => { for (let i = 0; i < n; i++) q.writeBuffer(pool, ((k + i) % S) * E, from(src, k + i)); },
      'writeBuffer, shared array': async (n, k) => { for (let i = 0; i < n; i++) q.writeBuffer(pool, ((k + i) % S) * E, from(sab, k + i)); },
      'new buffer, mappedAtCreation': async (n, k) => { const e = dev.createCommandEncoder(), own = []; for (let i = 0; i < n; i++) { const b = dev.createBuffer({ size: E, usage: GPUBufferUsage.COPY_SRC, mappedAtCreation: true }); new Uint8Array(b.getMappedRange()).set(from(src, k + i)); b.unmap(); copy(e, b, k + i); own.push(b); } q.submit([e.finish()]); own.forEach(b => b.destroy()); },
      'ring of 16, mapAsync': null };
    for (const n of [1, 8]) for (const name in run) {
      const blocked = [], done = [], again = [];
      for (let r = 0; r < 24; r++) {
        const k = r * n; await q.onSubmittedWorkDone(); await new Promise(f => setTimeout(f, 4)); let t;
        if (run[name]) { t = now(); run[name](n, k); }
        else {
          const own = Array.from({ length: n }, () => ring[turn++ % 16]); await Promise.all(own.map(o => o.ready)); t = now(); const e = dev.createCommandEncoder();
          own.forEach((o, i) => { new Uint8Array(o.b.getMappedRange()).set(from(src, k + i)); o.b.unmap(); copy(e, o.b, k + i); }); q.submit([e.finish()]); const m = now(); own.forEach(o => o.ready = o.b.mapAsync(GPUMapMode.WRITE)); blocked.push(now() - t); await q.onSubmittedWorkDone(); done.push(now() - t); await Promise.all(own.map(o => o.ready)); again.push(now() - m); continue;
        }
        blocked.push(now() - t); await q.onSubmittedWorkDone(); done.push(now() - t);
      }
      const mid = l => { const s = l.slice(4).sort((x, y) => x - y); return +s[s.length >> 1].toFixed(2); }; out[`${n} x 1.375 MB, ${name}`] = `blocked ${mid(blocked)} ms, done ${mid(done)}` + (again.length ? `, mapped again ${mid(again)}` : '');
    }
    pool.destroy(); ring.forEach(o => o.b.destroy()); return out;
  }); for (const k in ways) console.log(`${k}: ${ways[k]}`);
  await page.evaluate(() => {
    const m = dev.createShaderModule({ code: `@group(0) @binding(0) var<storage, read> a: array<vec4<u32>>; @group(0) @binding(1) var<storage, read_write> o: atomic<u32>;
      @compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3<u32>) { var s = vec4<u32>(0); for (var i = 0u; i < 64u; i++) { s += a[g.x * 64u + i]; } atomicAdd(&o, s.x + s.y + s.z + s.w); }` });
    window.sum = dev.createComputePipeline({ layout: 'auto', compute: { module: m, entryPoint: 'main' } }); window.held = [];
  });
  for (let gb = 2; gb <= 8; gb += 2) {
    const r = await page.evaluate(async no => {
      const G = 2 ** 31 - 2 ** 26, q = dev.queue, C = 2 ** 26, b = dev.createBuffer({ size: G, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }), c = new Uint32Array(C / 4); held.push(b); let t = performance.now(), want = 0; const parts = G / C;
      for (let k = 0; k < parts; k++) { c.fill(no * 32 + k + 1); want = (want + (no * 32 + k + 1) * 2 ** 24) % 2 ** 32; q.writeBuffer(b, k * C, c); if (k % 4 == 3) await q.onSubmittedWorkDone(); } await q.onSubmittedWorkDone(); const fill = Math.round(G / 1e6 / (performance.now() - t) * 1000);
      const o = dev.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }), rd = dev.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), speeds = []; let right = true;
      for (let round = 0; round < 3; round++) for (let i = 0; i < held.length; i++) {
        q.writeBuffer(o, 0, new Uint32Array(1)); await q.onSubmittedWorkDone(); const g = dev.createBindGroup({ layout: sum.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: held[i] } }, { binding: 1, resource: { buffer: o } }] }), e = dev.createCommandEncoder(), p = e.beginComputePass(); p.setPipeline(sum); p.setBindGroup(0, g); p.dispatchWorkgroups(G / 16 / 64 / 256); p.end(); e.copyBufferToBuffer(o, 0, rd, 0, 4);
        t = performance.now(); q.submit([e.finish()]); await q.onSubmittedWorkDone(); if (round) speeds.push(Math.round(G / 1e9 / (performance.now() - t) * 1000)); await rd.mapAsync(GPUMapMode.READ); const got = new Uint32Array(rd.getMappedRange())[0]; rd.unmap(); if (i == held.length - 1 && got != want) right = false;
      }
      const small = new Uint8Array(1441792), s = []; for (let i = 0; i < 24; i++) { await q.onSubmittedWorkDone(); t = performance.now(); q.writeBuffer(held[i % held.length], i * 1441792, small); await q.onSubmittedWorkDone(); s.push(performance.now() - t); } c.fill(no * 32 + 1); q.writeBuffer(b, 0, c); s.sort((x, y) => x - y);
      return `filled at ${fill} MB/s, read by a shader at ${speeds.join(', ')} GB/s, sum ${right ? 'right' : 'WRONG'}, one expert then ${s[12].toFixed(2)} ms${window.errors ? ', ERRORS ' + errors.join('; ') : ''}`;
    }, gb / 2 - 1).catch(e => 'FAILED ' + e.message.slice(0, 300)); console.log(`pool ${gb} GB: ${r}; card ${card()}`); if (r.startsWith('FAILED')) break;
  }
  await ctx.close(); srv.close();
})().catch(e => { console.log('FAILED', e.message.slice(0, 400)); process.exit(1); });
