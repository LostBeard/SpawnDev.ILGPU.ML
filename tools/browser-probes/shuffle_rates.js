// How fast do threads of a subgroup pass each other values in Chrome, beside loads from a buffer? Threads that need the same inputs could load a part each and pass it on.
// It does not pay: on an RTX 2060 (2026-12-31) a shuffle of 16 bytes takes as long as a load of 16, 0.23 T a second each, whatever the kind (any lane, broadcast, xor, quads), and an eighth loaded with the rest passed on came out at half of that.
//      node tools/browser-probes/shuffle_rates.js
const { chromium } = require(process.env.PW || 'L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core'); const fs = require('fs'); const J = 16, idx = n => [...Array(n).keys()];
// 32 threads, four teams of eight that need the same words; counted: words of 16 bytes that a thread gets
const F = {
  'load 16 bytes': j => `s = s ^ x[at + ${j * 32}u];`,
  'shuffle 16 bytes, team | j': j => `s = s ^ subgroupShuffle(v + ${j}u, (tid & 24u) | ${j % 8}u);`,
  'shuffle 4 bytes, team | j': j => `s.x = s.x ^ subgroupShuffle(v.x + ${j}u, (tid & 24u) | ${j % 8}u);`,
  'shuffle 16 bytes, j only': j => `s = s ^ subgroupShuffle(v + ${j}u, ${2 * j}u + (i & 1u));`,
  'broadcast 16 bytes': j => `s = s ^ subgroupBroadcast(v + ${j}u, ${2 * j}u);`,
  'shuffle xor 16 bytes': j => `s = s ^ subgroupShuffleXor(v + ${j}u, ${j % 8}u);`,
  'quad broadcast 16 bytes': j => `s = s ^ quadBroadcast(v + ${j}u, ${j % 4}u);`,
  'quad swap 16 bytes': j => `s = s ^ quadSwapX(v + ${j}u);`,
  'no exchange (the sums alone)': j => `s = s ^ (v + ${j}u);`,
};
// a thread loads an eighth and gets the rest from its team
const shared = `var w0 = x[at + 32u * (tid & 7u)]; var w1 = x[at + 32u * (8u + (tid & 7u))];\n` + idx(J).map(j => `s = s ^ subgroupShuffle(w${j >> 3}, (tid & 24u) | ${j & 7}u);`).join('\n');
const quads = `var w0 = x[at + 32u * (tid & 3u)]; var w1 = x[at + 32u * (4u + (tid & 3u))]; var w2 = x[at + 32u * (8u + (tid & 3u))]; var w3 = x[at + 32u * (12u + (tid & 3u))];\n` + idx(J).map(j => `s = s ^ quadBroadcast(w${j >> 2}, ${j & 3}u);`).join('\n');
const code = body => `enable subgroups;
@group(0) @binding(0) var<storage, read_write> o : array<vec4<u32>>; @group(0) @binding(1) var<storage, read_write> x : array<vec4<u32>>; @group(0) @binding(2) var<storage, read> p : array<u32>;
@compute @workgroup_size(32) fn main(@builtin(subgroup_invocation_id) tid : u32, @builtin(workgroup_id) g : vec3u) { var s = vec4<u32>(tid); let lane = tid >> 3u; var v = vec4<u32>(tid, tid * 3u, g.x, 7u);
for (var i = 0u; i < p[0]; i++) { let at = ((i + g.x) % p[1]) * ${J * 32}u + lane + 8u * (i & 3u); v = v * 3u + s.yzwx;
${body}
} o[g.x * 32u + tid] = s; }`;
(async () => {
  const dir = fs.mkdtempSync(require('path').join(process.env.PROBE_DIR || require('os').tmpdir(), 'shuffles-')), ctx = await chromium.launchPersistentContext(dir, { channel: 'chrome', headless: false, args: ['--enable-unsafe-webgpu', '--enable-features=WebGPUService,SkiaGraphite', '--ignore-gpu-blocklist', '--disable-software-rasterizer', '--enable-webgpu-developer-features', '--no-sandbox', '--window-position=-2400,0', '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding'] });
  try {
    const page = ctx.pages()[0] || await ctx.newPage(); await page.route('http://127.0.0.1/', r => r.fulfill({ contentType: 'text/html', body: '<p>shuffles' })); await page.goto('http://127.0.0.1/');
    const V = Object.entries(F).map(([n, l]) => [n, code(idx(J).map(l).join('\n'))]); V.push(['an eighth loaded, the rest passed', code(shared)], ['a quarter loaded, quad broadcast', code(quads)]);
    console.log((await page.evaluate(async ([V, J]) => {
      let a = null, tries = 0; while (!a && tries++ < 20) { a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }) ?? await navigator.gpu.requestAdapter(); if (!a) await new Promise(r => setTimeout(r, 500)); } if (!a) return 'no adapter'; if (!a.features.has('subgroups')) return 'no subgroups here';
      const d = await a.requestDevice({ requiredFeatures: ['subgroups'] }), out = [`${a.info.vendor} ${a.info.architecture}, subgroups of ${a.info.subgroupMinSize} to ${a.info.subgroupMaxSize}`], groups = 46 * 32, n = 4000;
      const o = d.createBuffer({ size: groups * 512, usage: 128 }), x = d.createBuffer({ size: 1 << 22, usage: 128 | 8 }), p = d.createBuffer({ size: 16, usage: 128 | 8 }); d.queue.writeBuffer(x, 0, new Uint32Array(1 << 20).map((_, i) => i * 77)); d.queue.writeBuffer(p, 0, new Uint32Array([n, 4, 0, 0]));
      const made = []; for (const [name, code] of V) { d.pushErrorScope('validation'); const pipe = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: d.createShaderModule({ code }), entryPoint: 'main' } }).catch(e => null), err = await d.popErrorScope(); if (!pipe) { out.push(`${name}: ${err?.message.slice(0, 200)}`); continue; }
        const used = [o, x, p].map((buffer, binding) => ({ binding, resource: { buffer } })).filter(e => e.binding != 1 || /\bx\[/.test(code)); made.push({ name, pipe, g: d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: used }), best: 1e9 }); }
      for (let r = 0; r < 6; r++) for (const m of made) { const e = d.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(m.pipe); c.setBindGroup(0, m.g); c.dispatchWorkgroups(groups); c.end(); const t = performance.now(); d.queue.submit([e.finish()]); await d.queue.onSubmittedWorkDone(); if (r) m.best = Math.min(m.best, performance.now() - t); }
      for (const m of made) out.push(`${m.name.padEnd(36)} ${(groups * 32 * n * J / m.best / 1e9).toFixed(3)} T a second (${m.best.toFixed(1)} ms)`);
      return out.join('\n');
    }, [V, J])));
  } finally { await ctx.close(); fs.rmSync(dir, { recursive: true, force: true }); }
})();
