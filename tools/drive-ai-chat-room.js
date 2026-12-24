// The AI Chat page in Playwright's Firefox when a large model does not fit into the 10 GB Firefox gives a site: the visitor refuses more, allows it but the disk gives too little, allows it and it is enough. Nothing is downloaded:
// what counts is what the page says and offers before a download.
//   node tools/serve-demo.mjs <published wwwroot> 5098 <models folder>;   URL=http://localhost:5098/ QUERY="here=1&repo=...&file=..." MODEL=<text of its row> node tools/drive-ai-chat-room.js
const pw = require(process.env.PW || 'L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core'), os = require('os'), fs = require('fs'), path = require('path'); let failed = 0;
const cases = [
  { name: 'the visitor says no', allow: false, want: { start: false, more: false, text: /gives no more/ } },
  { name: 'yes, but the disk gives 16 GB', allow: true, limitGB: 16, want: { start: false, more: false, text: /gives no more/ } },
  { name: 'yes, and there is room', allow: true, want: { start: true, more: false, text: null } },
  { name: 'no storage at all, as in some private windows', refuse: true, allow: false, want: { start: false, more: false, text: /no storage/ } },
];
(async () => {
  for (const k of cases.filter(k => !process.env.CASE || k.name.includes(process.env.CASE))) {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'room-')); const prefs = { 'dom.webgpu.enabled': true, 'gfx.webgpu.ignore-blocklist': true, 'dom.storageManager.prompt.testing': true, 'dom.storageManager.prompt.testing.allow': k.allow }; 
    const c = await pw.firefox.launchPersistentContext(dir, { headless: false, viewport: { width: 1280, height: 900 }, firefoxUserPrefs: prefs });
    try {
      const p = await c.newPage(); const stored = () => p.evaluate(async () => (await navigator.storage.estimate()).usage);
      if (k.refuse) await p.addInitScript(() => { StorageManager.prototype.getDirectory = () => Promise.reject(new DOMException('The operation failed for an unknown transient reason (e.g. out of memory).', 'UnknownError')); });
      // a small disk is not at hand: the browser's answer is replaced, once it may keep the data
      if (k.limitGB) await p.addInitScript(gb => { const ask = StorageManager.prototype.estimate; StorageManager.prototype.estimate = async function () { const e = await ask.call(this); return e.quota > gb * 2 ** 30 ? { quota: gb * 2 ** 30, usage: e.usage } : e; }; }, k.limitGB);
      await p.goto(new URL('ai-chat?' + (process.env.QUERY || ''), process.env.URL).href, { timeout: 180000 }); const row = p.locator('.models li', { hasText: process.env.MODEL || 'Qwen4 35B' }); await row.waitFor({ timeout: 180000 }); await row.click();
      const start = p.locator('.asking button.start'), more = p.locator('.asking button', { hasText: 'more room' }), problem = async () => (await p.locator('.asking .problem').allInnerTexts()).join(' '); await start.waitFor({ timeout: 180000 });
      console.log(`${k.name}\n  first: ${JSON.stringify(await problem())}, the download ${await start.isEnabled() ? 'can' : 'cannot'} be started`); if (k.refuse) { const ok = k.want.text.test(await problem()) && !await start.isEnabled() && !await more.count(); if (!ok) failed++; console.log(ok ? '  ok' : '  FAIL'); continue; }
      if (await start.isEnabled() || !await more.count()) { failed++; console.log('  FAIL: expected too little room and the button that asks for more'); continue; }
      await more.click(); await p.waitForTimeout(300); await p.locator('.asking button', { hasText: 'Waiting for your answer' }).waitFor({ state: 'detached', timeout: 60000 }); await p.waitForTimeout(300); const text = await problem(), can = await start.isEnabled(), again = await more.count() > 0;
      console.log(`  after asking: ${JSON.stringify(text)}, the download ${can ? 'can' : 'cannot'} be started`); const MB = await stored() / 1e6, good = can === k.want.start && again === k.want.more && (k.want.text ? k.want.text.test(text) : text === '') && MB < 100; if (!good) failed++; console.log(good ? '  ok' : `  FAIL (button still there: ${again}, stored: ${MB.toFixed(0)} MB)`);
    } catch (e) { failed++; console.log('  FAIL ' + String(e).slice(0, 400)); } finally { await c.close().catch(() => { }); fs.rmSync(dir, { recursive: true, force: true, maxRetries: 5 }); }
  }
  console.log(failed ? `${failed} FAILED` : 'ALL OK'); process.exit(failed ? 1 : 0);
})();
