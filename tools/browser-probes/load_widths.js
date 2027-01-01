// What does a load of 16 bytes cost in Chrome beside one of 4, and does the way it is declared matter? On Windows it costs as much as four (RTX 4070, 2026-12-31: 0.42 to 0.45 and 1.5 T loads a second; through CUDA 0.87 and more).
//      node tools/browser-probes/load_widths.js
const { chromium } = require(process.env.PW || 'L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core'); const fs = require('fs'); const J = 16, idx = n => [...Array(n).keys()];
// a thread reads word j of 32 side by side, four threads the same one, as PromptDots does
const F = {
  'vec4<f32>': ['array<vec4<f32>>', j => `s = s ^ bitcast<vec4<u32>>(x[at + ${j * 32}u]);`],
  'vec4<u32>': ['array<vec4<u32>>', j => `s = s ^ x[at + ${j * 32}u];`],
  'mat4x4, a column': ['array<mat4x4<f32>>', j => `s = s ^ bitcast<vec4<u32>>(x[(at >> 2u) + ${j * 8}u][at & 3u]);`],
  'two vec2': ['array<vec2<u32>>', j => `s = s ^ vec4<u32>(x[2u * at + ${j * 64}u], x[2u * at + ${j * 64 + 1}u]);`],
  'four words': ['array<u32>', j => `s = s ^ vec4<u32>(x[4u * at + ${j * 128}u], x[4u * at + ${j * 128 + 1}u], x[4u * at + ${j * 128 + 2}u], x[4u * at + ${j * 128 + 3}u]);`],
  'one word only': ['array<u32>', j => `s.x = s.x ^ x[4u * at + ${j * 128}u];`],
};
const code = ([t, l], ro) => `@group(0) @binding(0) var<storage, read_write> o : array<vec4<u32>>; @group(0) @binding(1) var<storage, ${ro ? 'read' : 'read_write'}> x : ${t}; @group(0) @binding(2) var<storage, read> p : array<u32>;
@compute @workgroup_size(32) fn main(@builtin(local_invocation_index) tid : u32, @builtin(workgroup_id) g : vec3u) { var s = vec4<u32>(tid); let lane = tid >> 2u;
for (var i = 0u; i < p[0]; i++) { let at = ((i + g.x) % p[1]) * ${J * 32}u + lane + 8u * (i & 3u);
${idx(J).map(l).join('\n')}
} o[g.x * 32u + tid] = s; }`;
(async () => {
  const dir = fs.mkdtempSync(require('path').join(process.env.PROBE_DIR || require('os').tmpdir(), 'loads-')), ctx = await chromium.launchPersistentContext(dir, { channel: 'chrome', headless: false, args: ['--enable-unsafe-webgpu', '--window-position=-2400,0', '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding'] });
  try {
    const page = ctx.pages()[0] || await ctx.newPage(); await page.route('http://127.0.0.1/', r => r.fulfill({ contentType: 'text/html', body: '<p>loads' })); await page.goto('http://127.0.0.1/');
    const V = []; for (const ro of [false, true]) for (const [n, f] of Object.entries(F)) V.push([n + (ro ? ', read' : ''), code(f, ro)]);
    console.log((await page.evaluate(async ([V, J]) => {
      const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }), d = await a.requestDevice(), out = [], groups = 46 * 32, n = 6000;
      const o = d.createBuffer({ size: groups * 512, usage: 128 }), x = d.createBuffer({ size: 1 << 22, usage: 128 | 8 }), p = d.createBuffer({ size: 16, usage: 128 | 8 }); d.queue.writeBuffer(x, 0, new Uint32Array(1 << 20).map((_, i) => i * 77)); d.queue.writeBuffer(p, 0, new Uint32Array([n, 4, 0, 0]));
      for (const [name, code] of V) {
        d.pushErrorScope('validation'); const pipe = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: d.createShaderModule({ code }), entryPoint: 'main' } }), g = d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [o, x, p].map((buffer, binding) => ({ binding, resource: { buffer } })) });
        let best = 1e9; for (let r = 0; r < 5; r++) { const e = d.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(pipe); c.setBindGroup(0, g); c.dispatchWorkgroups(groups); c.end(); const t = performance.now(); d.queue.submit([e.finish()]); await d.queue.onSubmittedWorkDone(); if (r) best = Math.min(best, performance.now() - t); }
        const err = await d.popErrorScope(); out.push(`${name.padEnd(26)} ${(groups * 32 * n * J / best / 1e9).toFixed(3)} T loads a second (${best.toFixed(1)} ms)${err ? ' ' + err.message.slice(0, 200) : ''}`);
      } return out;
    }, [V, J])).join('\n'));
  } finally { await ctx.close(); fs.rmSync(dir, { recursive: true, force: true }); }
})();
