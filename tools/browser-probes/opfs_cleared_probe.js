// What each browser says when a page goes on using a folder of its own file system that was deleted behind its back, as "clear site data" does: the error's name decides whether OpfsModelCache opens the folder again.
//   node tools/browser-probes/opfs_cleared_probe.js [firefox|chrome]
const pw = require(process.env.PW || 'L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core'), http = require('http'), os = require('os'), fs = require('fs'), path = require('path'); const which = process.argv[2] || 'firefox';
(async () => {
  const s = http.createServer((q, r) => { r.setHeader('Content-Type', 'text/html'); r.end('<p>probe</p>'); }).listen(0, '127.0.0.1'); await new Promise(r => s.on('listening', r)); const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'opfs-'));
  const c = which === 'firefox' ? await pw.firefox.launchPersistentContext(dir, { headless: true }) : await pw.chromium.launchPersistentContext(dir, { executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless: true }), p = await c.newPage(); await p.goto(`http://127.0.0.1:${s.address().port}/`);
  for (const [k, v] of Object.entries(await p.evaluate(async () => {
    const root = await navigator.storage.getDirectory(), out = {}, say = async (k, f) => { try { const v = await f(); out[k] = 'ok' + (v === undefined ? '' : ' ' + v); } catch (e) { out[k] = `${e.name}: ${e.message}`.slice(0, 110); } };
    const fill = async () => { const d = await root.getDirectoryHandle('cache', { create: true }); const sub = await d.getDirectoryHandle('entry.parts', { create: true }), f = await sub.getFileHandle('0', { create: true }), w = await f.createWritable(); await w.write(new Uint8Array(5000)); await w.close(); return { d, sub, f }; };
    const list = async d => { let n = 0; for await (const _ of d.keys()) n++; return n + ' entries'; };
    const steps = { 'list the folder': h => list(h.d), 'get a file that was there': h => h.d.getFileHandle('meta'), 'create a file in it': h => h.d.getFileHandle('new', { create: true }), 'create a folder in it': h => h.d.getDirectoryHandle('new', { create: true }), 'remove an entry of it': h => h.d.removeEntry('entry.parts', { recursive: true }), 'read a file handle': async h => (await h.f.getFile()).size, 'write a file handle': h => h.f.createWritable() };
    for (const [k, f] of Object.entries(steps)) { const h = await fill(); await say('(delete the folder)', () => root.removeEntry('cache', { recursive: true })); await say(k, () => f(h)); await root.removeEntry('cache', { recursive: true }).catch(() => { }); }
    // with a file object of it in use, as a loaded model has it
    const h = await fill(), file = await h.f.getFile(); await say('delete the folder while a File of it is held', () => root.removeEntry('cache', { recursive: true })); await say('read that File', async () => (await file.arrayBuffer()).byteLength); await root.removeEntry('cache', { recursive: true }).catch(() => { }); return out;
  }))) console.log(`${which}  ${k.padEnd(46)} ${v}`); await c.close(); s.close(); fs.rmSync(dir, { recursive: true, force: true });
})().catch(e => { console.error(String(e).slice(0, 300)); process.exit(1); });
