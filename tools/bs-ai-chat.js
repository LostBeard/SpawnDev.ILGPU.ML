// The AI Chat page on a BrowserStack Mac as a visitor uses it: a model of the page's list, what it needs, its download from where visitors get it, the warm-up, then questions. Greedy, so that the answers can be compared with those of
// another machine (ANSWERS=<path prefix>: they are written there). In the browser's ordinary window; PRIVATE=1: in a private one, where a page may store less than 1 GB and the download has to stop with a message.
//   URL=<address of the demo> [LOCAL_ID=<BrowserStackLocal identifier>] [MODEL="Qwen4 35B"] [QUERY=greedy=1] [MOST_MIN=60] node tools/bs-ai-chat.js "question" ["question"...]
const dir = process.env.BS_DIR || 'L:/Projects/SpawnGen/tools/studio-browser-test'; const bs = require(dir + '/browserstack'), fs = require('fs');
const base = process.env.URL, name = process.env.MODEL || 'Qwen4 35B', most = +(process.env.MOST_MIN || 60), questions = process.argv.slice(2); let failed = 0;
(async () => {
  const o = { name: 'AI Chat: ' + name, build: 'ILGPU.ML Qwen4', local: !!process.env.LOCAL_ID, localIdentifier: process.env.LOCAL_ID, osVersion: process.env.BS_OS_VERSION };
  // FIREFOX=<profile folder>: Playwright's Firefox on this PC instead, in an ordinary window; WITHOUT=<file name>: a script of the page that is not loaded
  let b, c; if (process.env.FIREFOX) { c = await require(dir + '/node_modules/playwright-core').firefox.launchPersistentContext(process.env.FIREFOX, { headless: false, viewport: { width: 1280, height: 900 }, firefoxUserPrefs: { 'dom.webgpu.enabled': true, 'gfx.webgpu.ignore-blocklist': true, 'dom.storageManager.prompt.testing': true, 'dom.storageManager.prompt.testing.allow': true } }); b = c; if (process.env.WITHOUT) await c.route('**/' + process.env.WITHOUT, r => r.abort()); }
  else if (process.env.PRIVATE) c = await (b = await bs.connect(o)).newContext({ viewport: { width: 1280, height: 900 } }); else ({ browser: b, context: c } = await bs.connectOrdinary(o)); const t0 = Date.now(), s = () => ((Date.now() - t0) / 1000).toFixed(0) + ' s'; let page = null;
  const fail = why => { failed++; console.log('FAIL ' + why); };
  try {
    page = await c.newPage(); if (!process.env.PRIVATE && !process.env.FIREFOX) await page.setViewportSize({ width: 1280, height: 900 }).catch(() => { }); let warmed = false, lost = false;
    page.on('console', m => { const t = m.text(); if (/warm-up/.test(t)) warmed = true; if (/device lost/.test(t)) lost = true; if (/\[AiChat|DeviceRoom|ExpertStore|ModelDownload|HttpModelDownloader|quota|lost/i.test(t) || m.type() === 'error') console.log(`  ${s()} ${m.type()}: ${t.slice(0, 460)}`); });
    page.on('pageerror', e => fail('page error: ' + String(e).slice(0, 300))); page.on('crash', () => fail('the page crashed'));
    await page.goto(new URL('ai-chat?' + (process.env.QUERY || 'greedy=1'), base).href, { waitUntil: 'load', timeout: 180000 }); const row = page.locator('.models li', { hasText: name }); await row.waitFor({ timeout: 180000 });
    await row.click(); const start = page.locator('.asking button.start'); await start.waitFor({ timeout: 180000 }); console.log(`${s()} ${(await page.locator('.asking').innerText()).replace(/\s+/g, ' ')}`); const room = page.locator('.asking button', { hasText: 'more room' }); if (await room.count()) { await room.click(); await room.waitFor({ state: 'detached', timeout: 60000 }).catch(() => { }); console.log(`${s()} asked for more room: ${(await page.locator('.asking .problem').allInnerTexts()).join(' ') || 'nothing is in the way now'}`); }
    await start.click();
    // poll all the time: BrowserStack ends a session whose connection is silent
    let last = '', said = 0, stopped = false; const until = Date.now() + most * 60000;
    while (Date.now() < until) {
      await page.waitForTimeout(3000); if (await page.locator('.composer textarea').count()) break;
      if (await page.locator('.asking .problem').count()) { const why = (await page.locator('.asking').innerText()).replace(/\s+/g, ' '); console.log(`${s()} STOPPED: ${why}`); if (process.env.SHOT) await page.screenshot({ path: process.env.SHOT }); if (!process.env.PRIVATE) fail('the storage was full'); stopped = true; break; }
      if (await page.locator('.error').count()) throw new Error('load: ' + (await page.locator('.error').innerText()).replace(/\s+/g, ' ').slice(0, 500));
      const t = await page.locator('.loading p').first().innerText({ timeout: 2000 }).catch(() => ''); if (t !== last && (Date.now() - said > 30000 || t.slice(0, 12) !== last.slice(0, 12))) { console.log(`  ${s()} ${t}`); said = Date.now(); last = t; }
    }
    if (process.env.PRIVATE) { if (!stopped) fail('a private window took the whole model'); return; } if (stopped) return;
    if (!await page.locator('.composer textarea').count()) throw new Error(`not loaded after ${most} minutes`); console.log(`${s()} LOADED`);
    for (let i = 0; i < 400 && !warmed && !lost; i++) await page.waitForTimeout(1500);
    for (let i = 0; i < questions.length; i++) {
      const t = Date.now(); await page.locator('.composer textarea').fill(questions[i]); await page.locator('.composer button.primary').click(); await page.waitForTimeout(1500);
      for (let k = 0; k < 800 && await page.locator('.composer button.stop').count(); k++) await page.waitForTimeout(1500);
      const a = await page.locator('.transcript .msg.assistant .text').last().innerText(); console.log(`${s()} answer ${i + 1} after ${((Date.now() - t) / 1000).toFixed(1)} s: ${JSON.stringify(a.slice(0, 300))}`);
      if (process.env.ANSWERS) fs.writeFileSync(`${process.env.ANSWERS}-${i + 1}.txt`, a); if (!a.trim() || /^\[error/.test(a)) fail(`answer ${i + 1}`); if (await page.locator('.lost').count()) { fail('the device was lost'); break; }
    }
    if (process.env.SHOT) await page.screenshot({ path: process.env.SHOT });
  } catch (e) { fail(bs.mask(e.message || e).slice(0, 700)); if (page && process.env.SHOT) await page.screenshot({ path: process.env.SHOT }).catch(() => { }); }
  finally { if (page && !process.env.FIREFOX) await bs.markSession(page, !failed, failed ? 'see the log' : 'ok').catch(() => { }); await b.close().catch(() => { }); console.log(failed ? `${failed} FAILED` : 'ALL OK'); process.exit(failed ? 1 : 0); }
})().catch(e => { console.error(bs.mask(e.message || e).slice(0, 400)); process.exit(1); });
