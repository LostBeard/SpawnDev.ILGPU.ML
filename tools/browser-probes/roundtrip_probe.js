// What a question to the card costs in the browser: a small program runs, its 80 bytes come back through mapAsync, 40 times one after another as for the 40 expert choices of a Qwen4 token.
// Also: with an upload of 1.4 MB after every answer (one missing expert), and with the tab in the foreground or not (headless here).      node tools/browser-probes/roundtrip_probe.js
const { chromium } = require(process.env.PW || 'L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core');
(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless: !process.env.HEADED }), p = await b.newPage();
  await p.route('http://localhost:9/', r => r.fulfill({ contentType: 'text/html', body: '<p>probe</p>' })); await p.goto('http://localhost:9/');
  console.log(JSON.stringify(await p.evaluate(async () => {
    const a = await navigator.gpu.requestAdapter(), d = await a.requestDevice(), U = GPUBufferUsage, q = d.queue, out = { gpu: a.info.architecture };
    const module = d.createShaderModule({ code: '@group(0) @binding(0) var<storage, read_write> x: array<u32>; @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) i: vec3u) { var v = x[i.x]; for (var k = 0u; k < 200u; k++) { v = v * 1664525u + 1013904223u; } x[i.x] = v; }' });
    const pipe = await d.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
    const work = d.createBuffer({ size: 1 << 20, usage: U.STORAGE | U.COPY_SRC | U.COPY_DST }), pool = d.createBuffer({ size: 64 << 20, usage: U.STORAGE | U.COPY_DST }), bind = d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: work } }] });
    const reads = Array.from({ length: 4 }, () => d.createBuffer({ size: 80, usage: U.MAP_READ | U.COPY_DST })), expert = new Uint8Array(1408 * 1024);
    const ask = async (i, groups) => { const r = reads[i % 4], e = d.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(pipe); c.setBindGroup(0, bind); c.dispatchWorkgroups(groups); c.end(); e.copyBufferToBuffer(work, 0, r, 0, 80); q.submit([e.finish()]); await r.mapAsync(GPUMapMode.READ); const v = new Uint32Array(r.getMappedRange())[0]; r.unmap(); return v; };
    const token = async (groups, upload) => { const t = performance.now(); for (let i = 0; i < 40; i++) { await ask(i, groups); if (upload) q.writeBuffer(pool, (i % 40) * 1408 * 1024, expert); } return performance.now() - t; };
    const median = async f => { const v = []; for (let i = 0; i < 15; i++) v.push(await f()); return +v.slice(2).sort((x, y) => x - y)[6].toFixed(1); };
    out['40 questions, ms'] = await median(() => token(1, false)); out['40 questions behind a little work'] = await median(() => token(4000, false)); out['40 questions, an expert uploaded after each'] = await median(() => token(1, true));
    out['the 40 answers read at once'] = await median(async () => { const t = performance.now(); const e = d.createCommandEncoder(); const r = reads[0]; for (let i = 0; i < 40; i++) { const c = e.beginComputePass(); c.setPipeline(pipe); c.setBindGroup(0, bind); c.dispatchWorkgroups(1); c.end(); } e.copyBufferToBuffer(work, 0, r, 0, 80); q.submit([e.finish()]); await r.mapAsync(GPUMapMode.READ); r.unmap(); return performance.now() - t; });
    return out;
  }), null, 1)); await b.close();
})().catch(e => { console.log('ERR ' + e.message); process.exit(1); });
