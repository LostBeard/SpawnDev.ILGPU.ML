// Does WebGPU take bytes that lie in shared memory (as IRangeReadStream may give them)? writeBuffer, and set() into a mapped staging buffer; read back and compared byte by byte.
//   node tools/browser-probes/shared_upload_probe.js      needs playwright-core (PW: its folder) and an installed Chrome
const { chromium } = require(process.env.PW || 'L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core');
(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless: true }), p = await b.newPage();
  await p.route('http://localhost:9/', r => r.fulfill({ contentType: 'text/html', body: '<p>probe</p>', headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' } }));
  await p.goto('http://localhost:9/');
  console.log(JSON.stringify(await p.evaluate(async () => {
    const out = { isolated: crossOriginIsolated, chrome: navigator.userAgent.match(/Chrome\/[\d.]+/)[0] }, a = await navigator.gpu.requestAdapter(), d = await a.requestDevice(), N = 471040 * 8; out.gpu = a.info.vendor + ' ' + a.info.architecture;
    const src = new Uint8Array(new SharedArrayBuffer(N + 512), 256, N); for (let i = 0; i < N; i++) src[i] = (i * 31 + (i >> 9)) & 255;
    const U = GPUBufferUsage, back = async from => { const r = d.createBuffer({ size: N, usage: U.MAP_READ | U.COPY_DST }), e = d.createCommandEncoder(); e.copyBufferToBuffer(from, 0, r, 0, N); d.queue.submit([e.finish()]); await r.mapAsync(GPUMapMode.READ); const g = new Uint8Array(r.getMappedRange()); let bad = 0; for (let i = 0; i < N; i++) if (g[i] !== src[i]) bad++; r.destroy(); return bad; };
    const device = () => d.createBuffer({ size: N, usage: U.STORAGE | U.COPY_SRC | U.COPY_DST });
    try { const t = device(); d.queue.writeBuffer(t, 0, src, 0, N); out.writeBuffer = `${await back(t)} wrong bytes`; } catch (e) { out.writeBuffer = 'REFUSED: ' + e.message; }
    try { const s = d.createBuffer({ size: N, usage: U.MAP_WRITE | U.COPY_SRC, mappedAtCreation: true }), t = device(); new Uint8Array(s.getMappedRange()).set(src); s.unmap(); const e = d.createCommandEncoder(); e.copyBufferToBuffer(s, 0, t, 0, N); d.queue.submit([e.finish()]); out.mapped = `${await back(t)} wrong bytes`; } catch (e) { out.mapped = 'REFUSED: ' + e.message; }
    return out;
  }), null, 1)); await b.close();
})().catch(e => { console.log('ERR ' + e.message); process.exit(1); });
