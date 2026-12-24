// Do messages with a SharedArrayBuffer arrive when a worker sends them to another worker through a MessagePort? Firefox 159 on a Mac now and then hands the receiver a "messageerror" instead of the message, and who does not listen for that waits
// forever (2026-12-24: SpawnDev.SpawnJS's OPFSRangeReader did). Nothing of ours is in here: two kinds of messages, with and without shared memory, from one worker to seven, each answered.
//   node tools/browser-probes/shared_port_probe.js firefox|chrome [messages of each kind]                     on this PC
//   LOCAL_ID=<BrowserStackLocal identifier> URL=<a cross-origin isolated page> node ... firefox               Playwright's Firefox on a BrowserStack Mac
const D = 'L:/Projects/SpawnGen/tools/studio-browser-test', pw = require(process.env.PW || D + '/node_modules/playwright-core'), http = require('http'); const which = process.argv[2] || 'firefox', N = +(process.argv[3] || 4000);
(async () => {
  let b, s, url = process.env.URL;
  if (process.env.LOCAL_ID) {
    const bs = require(D + '/browserstack'), caps = { browser: 'playwright-firefox', browser_version: 'latest', os: 'OS X', os_version: process.env.BS_OS_VERSION || 'Golden Gate', name: 'shared memory through ports', build: 'ILGPU.ML Qwen4', 'browserstack.username': process.env.BROWSERSTACK_USERNAME, 'browserstack.accessKey': process.env.BROWSERSTACK_ACCESS_KEY, 'client.playwrightVersion': require(D + '/node_modules/playwright-core/package.json').version, 'browserstack.local': 'true', 'browserstack.localIdentifier': process.env.LOCAL_ID };
    b = await pw.firefox.connect(`wss://cdp.browserstack.com/playwright?caps=${encodeURIComponent(JSON.stringify(caps))}`, { timeout: 120000 }).catch(e => { console.log('FAIL ' + bs.mask(e.message).slice(0, 300)); process.exit(1); });
  } else {
    s = http.createServer((q, r) => { r.setHeader('Content-Type', 'text/html'); r.setHeader('Cross-Origin-Opener-Policy', 'same-origin'); r.setHeader('Cross-Origin-Embedder-Policy', 'require-corp'); r.end('<!DOCTYPE html><p>probe</p>'); }).listen(0, '127.0.0.1'); await new Promise(r => s.on('listening', r)); url = `http://127.0.0.1:${s.address().port}/`;
    b = which === 'firefox' ? await pw.firefox.launch({ headless: true }) : await pw.chromium.launch({ executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless: true });
  }
  const p = await (await b.newContext()).newPage(); await p.goto(url, { timeout: 120000 }); await p.waitForTimeout(process.env.LOCAL_ID ? 6000 : 300);
  // how: '' plain; m: shared memory; n: a new one for every eighth message; t: small arrays handed over (transferred); f: the receiver reads a file of the page's file system meanwhile; g: other memory made and dropped all the time
  for (const how of (process.env.HOW || ',m,t,mt,mn,mtn,mtf,mtnfg').split(',')) console.log(`${which} ${b.version()}, isolated ${await p.evaluate(() => self.crossOriginIsolated)}, ${('[' + how + ']').padEnd(8)}: ` + await p.evaluate(async ([N, how]) => {
    const src = `const ports = []; let seen = 0, sent = 0, back = 0, lost = 0, N = 0, how = '', file = null, junk = null; const mem = [1, 2, 3, 4].map(k => new SharedArrayBuffer(k << 20));
      const next = () => { for (let k = 0; k < 7 && sent < N; k++) { if (how.includes('n') && sent % 8 === 0) mem[(sent >> 3) % 4] = new SharedArrayBuffer(1 << 20); if (how.includes('g')) junk = new Float64Array(100000); const m = [++sent, new Int32Array(8), new Float64Array(8), how.includes('m') ? new Uint8Array(mem[sent % 4], 0, 1000) : null]; ports[sent % 7].postMessage(m, how.includes('t') ? [m[1].buffer, m[2].buffer] : []); } };
      self.onmessage = ({ data }) => { const [op, x, y] = data; if (op === 'hub') { x.onmessage = async e => { seen++; if (file) await (await file.getFile()).slice(0, 70000).arrayBuffer(); if (e.data[3]) e.data[3][0] = 1; x.postMessage({ ok: 1 }); }; x.onmessageerror = () => x.postMessage({ ok: 0 }); }
        if (op === 'kid') { ports.push(x); x.onmessage = e => { back++; if (!e.data.ok) lost++; if (back === N) self.postMessage({ sent, back, lost }); else if (back === sent) next(); }; } if (op === 'file') file = x; if (op === 'go') { N = x; how = y; next(); } if (op === 'how') self.postMessage({ sent, back, lost, late: true }); };`;
    const at = URL.createObjectURL(new Blob([src], { type: 'text/javascript' })), w = Array.from({ length: 8 }, () => new Worker(at)); for (let i = 1; i < 8; i++) { const c = new MessageChannel(); w[i].postMessage(['hub', c.port1], [c.port1]); w[0].postMessage(['kid', c.port2], [c.port2]); }
    if (how.includes('f')) { const f = await (await navigator.storage.getDirectory()).getFileHandle('probe', { create: true }), o = await f.createWritable(); await o.write(new Uint8Array(100000)); await o.close(); for (let i = 1; i < 8; i++) w[i].postMessage(['file', f]); }
    const t0 = performance.now(), r = await new Promise(r => { w[0].onmessage = e => r(e.data); w[0].postMessage(['go', N, how]); setTimeout(() => w[0].postMessage(['how']), 60000); }); w.forEach(x => x.terminate());
    return `${r.sent} messages, ${r.lost} arrived as "messageerror", ${r.sent - r.back} not at all, ${((performance.now() - t0) / 1000).toFixed(1)} s`;
  }, [N, how]));
  await b.close(); s?.close(); process.exit(0);
})().catch(e => { console.log('FAIL ' + String(e).slice(0, 400)); process.exit(1); });
