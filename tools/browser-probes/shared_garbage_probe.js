// Shared memory that workers have written into: when does the browser give it back? One array a read, as OPFSRangeReader makes them: a first worker allocates it, others write it, the page uses it and drops it.
// fresh: a new SharedArrayBuffer for every read. own: a new ArrayBuffer of one worker, transferred. again: one SharedArrayBuffer for all reads. Stops at the first failed allocation, or when the PC has less than 6 GB left.
//   node tools/browser-probes/shared_garbage_probe.js [MB a read, default 200] [reads, default 120] [kinds, default fresh,own,again]
const { chromium } = require(process.env.PW || 'L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core'); const os = require('os');
(async () => {
  const [mb = '200', reads = '120', kinds = 'fresh,own,again'] = process.argv.slice(2);
  for (const kind of kinds.split(',')) {
    const b = await chromium.launch({ executablePath: process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless: true }), p = await b.newPage();
    await p.route('http://localhost:9/', r => r.fulfill({ contentType: 'text/html', body: '<p>x</p>', headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' } })); await p.goto('http://localhost:9/');
    await p.evaluate(kind => {
      const kid = `onmessage = e => { const [port, a, from, to] = e.data; a.fill(7, from, to); port.postMessage(1); };`;
      const first = `const kids = []; let again = null; onmessage = async e => { if (e.data.kid) { kids.push(e.data.kid); return; } const { size, kind } = e.data;
        try {
          const a = kind === 'own' ? new Uint8Array(size) : kind === 'again' ? (again ??= new Uint8Array(new SharedArrayBuffer(size))) : new Uint8Array(new SharedArrayBuffer(size));
          if (kind === 'own') { a.fill(7); postMessage(a, [a.buffer]); return; }
          await Promise.all(kids.map((k, i) => new Promise(done => { const c = new MessageChannel(); c.port1.onmessage = () => { c.port1.close(); done(); }; k.postMessage([c.port2, a, size / kids.length * i, size / kids.length * (i + 1)], [c.port2]); })));
          postMessage(a);
        } catch (x) { postMessage(String(x)); } };`;
      const make = code => new Worker(URL.createObjectURL(new Blob([code]))); window.w = make(first);
      window.kids = [0, 1, 2].map(() => make(`let port; onmessage = e => { if (e.data.port) { port = e.data.port; port.onmessage = m => run(m); } }; const run = ${kid.replace('onmessage = ', '')}`));
      for (const k of window.kids) { const c = new MessageChannel(); k.postMessage({ port: c.port1 }, [c.port1]); window.w.postMessage({ kid: c.port2 }, [c.port2]); }
      window.read = size => new Promise(done => { window.w.onmessage = e => { const a = e.data; done(typeof a === 'string' ? a : a[size - 1]); }; window.w.postMessage({ size, kind }); });
    }, kind);
    const free0 = os.freemem() / 1e9; let least = free0, n = 0, end = 'all reads done'; const t = Date.now();
    for (; n < +reads; n++) { const r = await p.evaluate(s => window.read(s), +mb * 1048576 / 12 * 12); least = Math.min(least, os.freemem() / 1e9); if (r !== 7) { end = `read ${n + 1}: ${r}`; break; } if (least < 6) { end = `stopped at read ${n + 1}: less than 6 GB left`; break; } }
    console.log(`${kind.padEnd(6)} ${n} reads of ${mb} MB (${(n * mb / 1024).toFixed(1)} GB) in ${((Date.now() - t) / 1000).toFixed(1)} s; the PC had ${free0.toFixed(1)} GB free, at least ${least.toFixed(1)}: up to ${(free0 - least).toFixed(1)} GB held. ${end}`); await b.close();
  }
})().catch(e => { console.error(String(e).slice(0, 400)); process.exit(1); });
