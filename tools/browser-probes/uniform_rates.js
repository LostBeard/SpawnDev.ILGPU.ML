// A word that all 32 threads of a group need: does it cost less from a uniform buffer, where the card can take it as an operand, than from a storage buffer, where every thread loads it?
// Dot products a second, each loaded word used for one product a thread (so the loads are the limit) or for four.
// It does not. RTX 2060, 2027-01-01, T products a second with each word used once / four times: storage buffer 0.84 / 2.2, uniform buffer with the same index for all 0.29 / 1.7, with an index a lane 0.29 / 1.1. A uniform buffer is never taken as an operand here.
//      node tools/browser-probes/uniform_rates.js
const { chromium } = require(process.env.PW || 'L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core'); const fs = require('fs'); const J = 16, idx = n => [...Array(n).keys()];
const at = { same: `at + J * 4u`, lane: `at + J * 4u + lane` };      // four lanes side by side, in one line of the cache
const load = { 'storage, a lane each': ['x', at.lane], 'storage, the same for all': ['x', at.same], 'uniform, a lane each': ['u', at.lane], 'uniform, the same for all': ['u', at.same], 'nothing loaded': [null] };
const body = ([b, where], uses) => idx(J).map(j => `{ let v = ${b ? `${b}[${where.replace('J', j)}]` : `k + ${j}u`}; ` + idx(uses).map(c => `s${c} = vec4<i32>(dot4I8Packed(v.x, w${c}) + s${c}.x, dot4I8Packed(v.y, w${c}) + s${c}.y, dot4I8Packed(v.z, w${c}) + s${c}.z, dot4I8Packed(v.w, w${c}) + s${c}.w); w${c} = w${c} ^ ${0x01010101 * (j + 1)}u;`).join(' ') + ' }').join('\n');
const code = (l, uses) => `@group(0) @binding(0) var<storage, read_write> o : array<vec4<i32>>; @group(0) @binding(1) var<storage, read_write> x : array<vec4<u32>>; @group(0) @binding(2) var<storage, read> p : array<u32>; @group(0) @binding(3) var<uniform> u : array<vec4<u32>, 4096>;
@compute @workgroup_size(32) fn main(@builtin(local_invocation_index) tid : u32, @builtin(workgroup_id) g : vec3u) { let lane = tid >> 3u; ${idx(uses).map(c => `var s${c} = vec4<i32>(0); var w${c} = tid * ${7 + c}u;`).join(' ')}
for (var i = 0u; i < p[0]; i++) { let at = ((i + g.x) % p[1]) * ${J * 4}u; let k = vec4<u32>(i * 77u);
${body(l, uses)}
} o[g.x * 32u + tid] = ${idx(uses).map(c => 's' + c).join(' + ')}; }`;
(async () => {
  const dir = fs.mkdtempSync(require('path').join(process.env.PROBE_DIR || require('os').tmpdir(), 'uniforms-')), ctx = await chromium.launchPersistentContext(dir, { channel: 'chrome', headless: false, args: ['--enable-unsafe-webgpu', '--enable-features=WebGPUService,SkiaGraphite', '--ignore-gpu-blocklist', '--disable-software-rasterizer', '--enable-webgpu-developer-features', '--no-sandbox', '--window-position=-2400,0', '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding'] });
  try {
    const page = ctx.pages()[0] || await ctx.newPage(); await page.route('http://127.0.0.1/', r => r.fulfill({ contentType: 'text/html', body: '<p>uniforms' })); await page.goto('http://127.0.0.1/');
    const V = []; for (const uses of [1, 4]) for (const [n, l] of Object.entries(load)) V.push([`${n}, used ${uses} x`, code(l, uses), uses]);
    console.log((await page.evaluate(async ([V, J]) => {
      let a = null, tries = 0; while (!a && tries++ < 20) { a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }) ?? await navigator.gpu.requestAdapter(); if (!a) await new Promise(r => setTimeout(r, 500)); } if (!a) return 'no adapter';
      const d = await a.requestDevice(), out = [`${a.info.vendor} ${a.info.architecture}`], groups = 46 * 32, n = 2000;
      const o = d.createBuffer({ size: groups * 512, usage: 128 }), x = d.createBuffer({ size: 1 << 22, usage: 128 | 8 }), p = d.createBuffer({ size: 16, usage: 128 | 8 }), u = d.createBuffer({ size: 65536, usage: 64 | 8 }); d.queue.writeBuffer(u, 0, new Uint32Array(1 << 14).map((_, i) => i * 77)); d.queue.writeBuffer(x, 0, new Uint32Array(1 << 20).map((_, i) => i * 77)); d.queue.writeBuffer(p, 0, new Uint32Array([n, 48, 0, 0]));
      const made = []; for (const [name, code, uses] of V) { d.pushErrorScope('validation'); const pipe = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: d.createShaderModule({ code }), entryPoint: 'main' } }).catch(e => null), err = await d.popErrorScope(); if (!pipe) { out.push(`${name}: ${err?.message.slice(0, 200)}`); continue; }
        const used = [o, x, p, u].map((buffer, binding) => ({ binding, resource: { buffer } })).filter(e => (e.binding != 1 || /\bx\[/.test(code)) && (e.binding != 3 || /\bu\[/.test(code))); made.push({ name, uses, pipe, g: d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: used }), best: 1e9 }); }
      for (let r = 0; r < 6; r++) for (const m of made) { const e = d.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(m.pipe); c.setBindGroup(0, m.g); c.dispatchWorkgroups(groups); c.end(); const t = performance.now(); d.queue.submit([e.finish()]); await d.queue.onSubmittedWorkDone(); if (r) m.best = Math.min(m.best, performance.now() - t); }
      for (const m of made) out.push(`${m.name.padEnd(36)} ${(groups * 32 * n * J * 4 * m.uses / m.best / 1e9).toFixed(3)} T a second (${m.best.toFixed(1)} ms)`);
      return out.join('\n');
    }, [V, J])));
  } finally { await ctx.close(); fs.rmSync(dir, { recursive: true, force: true }); }
})();
