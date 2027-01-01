// How many packed dot products of bytes, and how many fp32 multiply-adds, does the card do a second through Chrome's WebGPU, and does the way the sum is written matter? Registers only, no loads.
//      node tools/browser-probes/dot_rates.js
const { chromium } = require(process.env.PW || 'L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core'); const fs = require('fs'), os = require('os'), path = require('path');
const Y = 8, S = 12, idx = n => [...Array(n).keys()];
const D = (y, s, f = 'I') => `dot4${f}8Packed(y${y}, w${s})`;
const forms = {
  'sum = sum + dot, signed': idx(Y).map(y => idx(S).map(s => `s${s} = s${s} + ${D(y, s)};`).join(' ')).join('\n'),
  'sum = dot + sum, signed': idx(Y).map(y => idx(S).map(s => `s${s} = ${D(y, s)} + s${s};`).join(' ')).join('\n'),
  'sum = sum + (dot + dot)': idx(Y / 2).map(y => idx(S).map(s => `s${s} = s${s} + (${D(2 * y, s)} + ${D(2 * y + 1, s)});`).join(' ')).join('\n'),
  'sum = (sum + dot) + dot': idx(Y / 2).map(y => idx(S).map(s => `s${s} = (s${s} + ${D(2 * y, s)}) + ${D(2 * y + 1, s)};`).join(' ')).join('\n'),
  'unsigned dots': idx(Y).map(y => idx(S).map(s => `s${s} = s${s} + i32(${D(y, s, 'U')});`).join(' ')).join('\n'),
  'dots without a sum (xor)': idx(Y).map(y => idx(S).map(s => `s${s} = s${s} ^ ${D(y, s)};`).join(' ')).join('\n'),
  'integer sums only': idx(Y).map(y => idx(S).map(s => `s${s} = s${s} + (i32(y${y}) ^ s${(s + 1) % S});`).join(' ')).join('\n'),
  'fp32 multiply-adds': idx(Y).map(y => idx(S).map(s => `f${s} = fma(g${y}, v${s}, f${s});`).join(' ')).join('\n'),
};
const shader = body => `@group(0) @binding(0) var<storage, read_write> o : array<i32>; @group(0) @binding(1) var<storage, read> p : array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id : vec3u) {
${idx(Y).map(y => `var y${y} = p[${y}] + id.x; var g${y} = f32(p[${y}]);`).join(' ')}
${idx(S).map(s => `let w${s} = p[${8 + s}] ^ id.x; let v${s} = f32(p[${8 + s}]) * 1e-9; var s${s} = i32(id.x); var f${s} = 0f;`).join(' ')}
for (var i = 0u; i < p[31]; i++) {
${body}
${idx(Y).map(y => `y${y} += 0x01010101u; g${y} += 1f;`).join(' ')}
}
o[id.x] = ${idx(S).map(s => `s${s}`).join(' ^ ')} ^ bitcast<i32>(${idx(S).map(s => `f${s}`).join(' + ')}); }`;
(async () => {
  const dir = fs.mkdtempSync(path.join(process.env.PROBE_DIR || os.tmpdir(), 'dots-')), ctx = await chromium.launchPersistentContext(dir, { channel: 'chrome', headless: false, args: ['--enable-unsafe-webgpu', '--window-position=-2400,0', '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding', '--disable-background-timer-throttling'] });
  try {
    const page = ctx.pages()[0] || await ctx.newPage(); await page.route('http://127.0.0.1/', r => r.fulfill({ contentType: 'text/html', body: '<p>dots' })); await page.goto('http://127.0.0.1/');
    const out = await page.evaluate(async shaders => {
      const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }), d = await a.requestDevice(), groups = 46 * 32, lines = [`${a.info.vendor} ${a.info.architecture}, packed dots: ${navigator.gpu.wgslLanguageFeatures.has('packed_4x8_integer_dot_product')}`];
      const o = d.createBuffer({ size: groups * 256, usage: 128 }), p = d.createBuffer({ size: 128, usage: 128 | 8 }), n = new Uint32Array(32).map((_, i) => 0x01020304 * (i + 1)); n[31] = 40000; d.queue.writeBuffer(p, 0, n);
      for (const [name, code, per] of shaders) {
        d.pushErrorScope('validation'); const pipe = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: d.createShaderModule({ code }), entryPoint: 'main' } }), g = d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: o } }, { binding: 1, resource: { buffer: p } }] });
        let best = 1e9; for (let r = 0; r < 5; r++) { const e = d.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(pipe); c.setBindGroup(0, g); c.dispatchWorkgroups(groups); c.end(); const t = performance.now(); d.queue.submit([e.finish()]); await d.queue.onSubmittedWorkDone(); if (r) best = Math.min(best, performance.now() - t); }
        const err = await d.popErrorScope(); lines.push(`${name.padEnd(28)} ${(groups * 64 * n[31] * per / best / 1e9).toFixed(2)} T a second (${best.toFixed(1)} ms)${err ? ' ' + err.message : ''}`);
      }
      return lines;
    }, Object.entries(forms).map(([k, b]) => [k, shader(b), Y * S]));
    console.log(out.join('\n'));
  } finally { await ctx.close(); fs.rmSync(dir, { recursive: true, force: true }); }
})();
