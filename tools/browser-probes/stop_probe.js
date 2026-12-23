// How a recorded step can stop on the card: 1,200 dispatches in 40 blocks (a Qwen4 token), direct, indirect, or direct with a check at each program's start. Times from the first command to the answer
// in the page (one mapAsync, 2.7 ms of it), and the part spent in JavaScript.      node tools/browser-probes/stop_probe.js      GROUPS (default 1,256): workgroups a dispatch
const { chromium } = require(process.env.PW || 'L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core');
const body = async groupsList => {
  const a = await navigator.gpu.requestAdapter(), d = await a.requestDevice(), U = GPUBufferUsage, q = d.queue, out = {}, N = 1200, B = 40, per = N / B, MAX = 1024 * 64; const errors = []; d.onuncapturederror = e => errors.push(e.error.message.slice(0, 200));
  const buf = (size, usage) => d.createBuffer({ size, usage }), S = U.STORAGE | U.COPY_SRC | U.COPY_DST;
  // each program adds 1 to its buffer; eight buffers in turn, as a step has many; guard: a read-only binding with the stop flag
  const code = guard => `@group(0) @binding(0) var<storage, read_write> x: array<u32>; ${guard ? '@group(0) @binding(1) var<storage, read> stop: array<i32>;' : ''}
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) i: vec3u) { ${guard ? 'if (stop[0] >= 0) { return; }' : ''} var v = x[i.x]; for (var k = 0u; k < 64u; k++) { v = (v ^ (v << 1u)) & 0xffffffffu; v = v ^ (v >> 31u); } x[i.x] = x[i.x] + 1u + (v & 0u); }`;
  const make = async (c, layout = 'auto') => d.createComputePipelineAsync({ layout, compute: { module: d.createShaderModule({ code: c }), entryPoint: 'main' } });
  const plain = await make(code(false)), guarded = await make(code(true)), xs = Array.from({ length: 8 }, () => buf(MAX * 4, S)), stop = buf(16, S), args = buf(N * 12, S | U.INDIRECT), read = buf(64, U.MAP_READ | U.COPY_DST);
  // the stop pass behind each block: when the flag is set, the counts of everything behind the block become 0
  const zero = await make(`@group(0) @binding(0) var<storage, read_write> a: array<u32>; @group(0) @binding(1) var<storage, read> stop: array<i32>; @group(0) @binding(2) var<uniform> first: vec4u;
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) i: vec3u) { if (stop[0] >= 0 && first.x + i.x < ${N * 3}u) { a[first.x + i.x] = 0u; } }`);
  const bg = (p, ...b) => d.createBindGroup({ layout: p.getBindGroupLayout(0), entries: b.map((buffer, binding) => ({ binding, resource: { buffer } })) });
  const plainB = xs.map(x => bg(plain, x)), guardB = xs.map(x => bg(guarded, x, stop)), from = Array.from({ length: B }, (_, b) => { const u = buf(16, U.UNIFORM | U.COPY_DST); q.writeBuffer(u, 0, new Uint32Array([(b + 1) * per * 3, 0, 0, 0])); return u; }), zeroB = from.map(u => bg(zero, args, stop, u));
  for (const groups of groupsList) {
    const counts = new Uint32Array(N * 3); for (let i = 0; i < N; i++) counts.set([groups, 1, 1], i * 3);
    const step = async (way, stopped) => {
      q.writeBuffer(stop, 0, new Int32Array([stopped ? 7 : -1])); if (way.includes('indirect')) q.writeBuffer(args, 0, counts); const e0 = d.createCommandEncoder(); e0.clearBuffer(xs[0], 0, 64); q.submit([e0.finish()]); await q.onSubmittedWorkDone();
      const t = performance.now(), e = d.createCommandEncoder(); let c = e.beginComputePass();
      for (let i = 0; i < N; i++) {
        if (way.includes('a pass each') && i) { c.end(); c = e.beginComputePass(); }
        if (way.includes('check')) { c.setPipeline(guarded); c.setBindGroup(0, guardB[i % 8]); c.dispatchWorkgroups(groups); }
        else { c.setPipeline(plain); c.setBindGroup(0, plainB[i % 8]); if (way.includes('indirect')) c.dispatchWorkgroupsIndirect(args, i * 12); else c.dispatchWorkgroups(groups); }
        if (way.includes('stop passes') && i % per === per - 1 && i < N - 1) { const b = (i / per) | 0; c.setPipeline(zero); c.setBindGroup(0, zeroB[b]); c.dispatchWorkgroups(Math.ceil((N - (b + 1) * per) * 3 / 64)); }
      }
      c.end(); e.copyBufferToBuffer(xs[0], 0, read, 0, 64); q.submit([e.finish()]); const js = performance.now() - t; await read.mapAsync(GPUMapMode.READ); const ran = new Uint32Array(read.getMappedRange())[0]; read.unmap(); return [performance.now() - t, js, ran];
    };
    for (const [way, stopped] of [['direct', false], ['direct, a pass each', false], ['indirect', false], ['indirect, stop passes', false], ['indirect, stop passes', true], ['check at the start', false], ['check at the start', true]]) {
      const v = []; for (let k = 0; k < 12; k++) v.push(await step(way, stopped)); const m = i => v.slice(3).map(x => x[i]).sort((x, y) => x - y)[4]; out[`${groups} groups, ${way}${stopped ? ', STOPPED' : ''}`] = `${m(0).toFixed(1)} ms (JavaScript ${m(1).toFixed(1)}), the first buffer was written ${m(2)} times`;
    }
  }
  if (errors.length) out.errors = errors.slice(0, 3); out.gpu = a.info.architecture; return out;
};
(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless: true }), p = await b.newPage();
  await p.route('http://localhost:9/', r => r.fulfill({ contentType: 'text/html', body: '<p>probe</p>' })); await p.goto('http://localhost:9/');
  console.log(JSON.stringify(await p.evaluate(body, (process.env.GROUPS || '1,256').split(',').map(Number)), null, 1)); await b.close();
})().catch(e => { console.log('ERR ' + e.message); process.exit(1); });
