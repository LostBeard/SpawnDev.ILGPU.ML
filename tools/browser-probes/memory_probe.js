// How much of the card a page can fill, and what tells it that the card is full: buffers of 1 GB, one after another, and after each one all of them are read. WebGPU has no question for free memory. On Windows Chrome moves
// the least recently used memory out before it creates more (Dawn, ResidencyManagerD3D12.cpp), so an out-of-memory error may never come; the reads getting slower would be the sign. Then buffers are given back until it is fast again.
// It FILLS THE CARD: only where nothing else uses it.      node tools/browser-probes/memory_probe.js [most GB, default 16]
const { chromium } = require(process.env.PW || 'L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core');
(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless: !process.env.HEADED }), p = await b.newPage(); p.on('console', m => console.log(m.text()));
  try {
    await p.route('http://localhost:9/', r => r.fulfill({ contentType: 'text/html', body: '<p>probe</p>' })); await p.goto('http://localhost:9/');
    console.log(JSON.stringify(await p.evaluate(async most => {
      const GB = 1 << 30, a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }), L = a.limits, U = GPUBufferUsage;
      if (L.maxStorageBufferBindingSize < GB || L.maxBufferSize < GB) return { gpu: a.info.architecture, error: `buffers of ${L.maxBufferSize} bytes, bindings of ${L.maxStorageBufferBindingSize}` };
      const d = await a.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: GB, maxBufferSize: GB } }), q = d.queue; let lost = null; d.lost.then(i => lost = `${i.reason} ${i.message}`);
      // 65,535 groups of 64 threads read 16 vectors of 16 bytes each: all of the buffer but its last 16 KB. The sum is stored only if it has a value it never has, so the reads stay in the program
      const module = d.createShaderModule({ code: '@group(0) @binding(0) var<storage, read> x: array<vec4u>; @group(0) @binding(1) var<storage, read_write> o: array<u32>; @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) i: vec3u) { var v = vec4u(0u); for (var k = 0u; k < 16u; k++) { v += x[i.x + k * 4194240u]; } if (v.x == 1234567u) { o[0] = v.y; } }' });
      const pipe = await d.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } }), out = d.createBuffer({ size: 256, usage: U.STORAGE }), parts = [], rows = [];
      const read = async part => { const t = performance.now(), e = d.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(pipe); c.setBindGroup(0, part.bind); c.dispatchWorkgroups(65535); c.end(); q.submit([e.finish()]); await q.onSubmittedWorkDone(); return performance.now() - t; };
      // three rounds over all parts, the median of each part: the first round also clears a new buffer
      const all = async () => { const ms = parts.map(() => []); for (let r = 0; r < 4 && !lost; r++) for (let i = 0; i < parts.length && !lost; i++) { const t = await read(parts[i]); if (r) ms[i].push(t); } return ms.map(v => +v.sort((x, y) => x - y)[v.length >> 1]?.toFixed(1)); };
      const note = (what, ms) => { const s = [...ms].sort((x, y) => x - y), row = { what, gb: parts.length, median: s[s.length >> 1], slowest: s[s.length - 1], sum: +ms.reduce((x, y) => x + y, 0).toFixed(1) }; rows.push(row); console.log(JSON.stringify(row)); return row; };
      let first = 0, slow = 0, error = null;
      while (parts.length < most && !lost && slow < 3) {
        d.pushErrorScope('out-of-memory'); d.pushErrorScope('validation'); const t = performance.now(), buffer = d.createBuffer({ size: GB, usage: U.STORAGE | U.COPY_DST }), wrong = await d.popErrorScope(), full = await d.popErrorScope();
        if (wrong || full) { error = `${full ? 'out of memory' : 'validation'} at ${parts.length + 1} GB: ${(full || wrong).message}`.slice(0, 300); break; }
        parts.push({ buffer, bind: d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer } }, { binding: 1, resource: { buffer: out } }] }) });
        const row = note(`added, ${(performance.now() - t).toFixed(0)} ms to create`, await all()); first ||= row.median; if (row.sum > 3 * first * parts.length) slow++;      // three more after the first slow one: how it goes on
      }
      while (slow && parts.length > 1 && !lost) { parts.pop().buffer.destroy(); await q.onSubmittedWorkDone(); if (note('given back', await all()).sum < 1.5 * first * parts.length) break; }
      return { gpu: `${a.info.vendor} ${a.info.architecture}`, oneGb: first, error, lost, fastWith: rows.filter(r => r.sum < 1.5 * first * r.gb).reduce((m, r) => Math.max(m, r.gb), 0) };
    }, +(process.argv[2] || 16)), null, 1));
  } finally { await b.close(); }
})().catch(e => { console.error(e); process.exit(1); });
