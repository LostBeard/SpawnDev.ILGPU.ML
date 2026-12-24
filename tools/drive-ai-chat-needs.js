// The AI Chat page before a large model is there, as a visitor uses it: what it needs is said before anything is downloaded; the download shows how much is done and how long it takes; it is stopped, what is there is shown and
// goes on from there; then it is removed, and nothing is left in the browser's storage.
// MODEL=<a part of its name>: this one of the page's own list instead of the one the address names, from where a visitor gets it.
//   node tools/drive-ai-chat-needs.js <address with ?repo=...&file=...> <new profile folder> [seconds of download, default 25] [folder for pictures]
const { chromium } = require(process.env.PW || 'L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core'); const path = require('path');
const [address, profile, seconds = '25', shots] = process.argv.slice(2); let failed = 0; const ok = (is, what) => { console.log(`${is ? 'ok  ' : 'FAIL'} ${what}`); if (!is) failed++; };
(async () => {
  const ctx = await chromium.launchPersistentContext(profile, { executablePath: process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless: true, viewport: { width: 1280, height: 900 } }), page = ctx.pages()[0] ?? await ctx.newPage();
  const hosts = {}; page.on('response', r => { if (/\.gguf/.test(r.url())) { const h = `${new URL(r.url()).host} ${r.status()}`; hosts[h] = (hosts[h] ?? 0) + 1; } });
  page.on('console', m => { if (/\[AiChat\]/.test(m.text()) || m.type() === 'error') console.log(`       ${m.type()}: ${m.text().slice(0, 200)}`); });
  const shot = name => shots ? page.screenshot({ path: path.join(shots, name + '.png') }) : null, text = async s => (await page.locator(s).innerText()).replace(/\s+/g, ' ');
  // every file the page's own storage holds, in bytes
  const stored = () => page.evaluate(async () => { let sum = 0; const walk = async d => { for await (const h of d.values()) if (h.kind === 'directory') await walk(h); else if (!/\.crswap$/.test(h.name)) sum += (await h.getFile()).size; }; await walk(await navigator.storage.getDirectory()); return sum; });
  const row = () => process.env.MODEL ? page.locator('.models li', { hasText: process.env.MODEL }) : page.locator('.models li').first();
  const choose = async () => { await row().click(); await page.locator('.asking button.start').waitFor({ timeout: 120000 }); return text('.asking'); };
  try {
    await page.goto(address); await page.locator('.models li').first().waitFor({ timeout: 120000 }); const t0 = Date.now(), asked = await choose(); console.log(`       ${asked}`); await shot('1-asked');
    ok(/Download [\d.]+ GB, once/.test(asked) && /Graphics memory [\d.]+ GB/.test(asked), `the needs are there after ${((Date.now() - t0) / 1000).toFixed(1)} s`); ok(!/Remove from/.test(asked), 'nothing to remove yet'); const before = await stored(); ok(before < 5e6, `asking stored nothing of the model (${before} bytes)`);
    await page.locator('.asking button.start').click(); const lines = new Set(); for (let i = 0; i < +seconds * 4; i++) { await page.waitForTimeout(250); const t = await page.locator('.loading p').first().innerText({ timeout: 1000 }).catch(() => ''); if (t) lines.add(t); }
    const all = [...lines]; for (const l of [all[0], all[all.length >> 1], all[all.length - 1]]) console.log(`       ${l}`); await shot('2-download'); ok(all.some(l => /[\d.]+ (GB|MB) of [\d.]+ GB, about .* left/.test(l)), 'the download says how much is done and how long it takes'); ok(/stop at any time/.test(await text('.loading')), 'it says that it can be stopped');
    await page.locator('.loading button.link').click(); await page.locator('.models li').first().waitFor({ timeout: 60000 }); await page.waitForTimeout(1500); const half = await choose(); console.log(`       ${half}`); await shot('3-stopped'); const there = await stored();
    ok(/of it are here already/.test(half), 'what was downloaded is shown'); ok(there > 1e8, `${(there / 1e9).toFixed(2)} GB are stored`);
    // it goes on from there: the first percentage is not that of a new download
    await page.locator('.asking button.start').click(); let first = ''; for (let i = 0; i < 80 && !/ of .* GB/.test(first); i++) { await page.waitForTimeout(100); first = await page.locator('.loading p').first().innerText({ timeout: 1000 }).catch(() => ''); }
    const m = /([\d.]+) (GB|MB) of/.exec(first), at = m ? +m[1] * (m[2] === 'GB' ? 1e9 : 1e6) : 0; ok(at >= there * 0.8, `it goes on from there: ${first}`);
    await page.locator('.loading button.link').click(); await page.locator('.models li').first().waitFor({ timeout: 60000 }); await page.waitForTimeout(1500); await choose(); const label = await text('.asking button.remove'); ok(/Remove from this browser \([\d.]+ (GB|MB)\)/.test(label), label);
    await page.locator('.asking button.remove').click(); const sure = await text('.asking button.remove'); ok(/^Yes, remove/.test(sure), `it asks once more: ${sure}`); ok(await stored() > 1e8, 'nothing is removed by the first click'); await shot('4-sure');
    await page.locator('.asking button.remove').click(); await page.locator('.asking button.remove').waitFor({ state: 'detached', timeout: 60000 }); const after = await text('.asking'), left = await stored(); await shot('5-removed'); ok(/once/.test(after) && !/here already/.test(after), 'the page offers the whole download again'); ok(left < 5e6, `${left} bytes are left`);
  } catch (e) { ok(false, String(e.message || e).slice(0, 400)); }
  console.log(`       the model's files were asked for at: ${JSON.stringify(hosts)}`); await ctx.close().catch(() => {}); console.log(failed ? `${failed} FAILED` : 'ALL OK'); process.exit(failed ? 1 : 0);
})();
