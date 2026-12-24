// Opens every page of the demo in a browser that refuses the page its file system (navigator.storage.getDirectory() rejects, as in Playwright's WebKit and some private windows): each has to come up without the error bar. The program
// once ended at its start there, because a background service let the refusal through (2026-12-24, SpawnDev.AsyncFileSystem 2.3.0). ALLOW=1: the same with storage, to tell apart what fails anyway.
//   node tools/serve-demo.mjs <published wwwroot> 5099;   URL=http://localhost:5099/ node tools/drive-demo-no-storage.js
const { chromium } = require(process.env.PW || 'L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core');
(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless: true, args: ['--enable-unsafe-webgpu'] }), p = await (await b.newContext({ viewport: { width: 1400, height: 1000 } })).newPage(); let bad = 0, errors = [];
  if (!process.env.ALLOW) await p.addInitScript(() => { StorageManager.prototype.getDirectory = () => Promise.reject(new DOMException('The operation failed for an unknown transient reason (e.g. out of memory).', 'UnknownError')); });
  p.on('console', m => { if (m.type() === 'error') errors.push(m.text().replace(/\s+/g, ' ').slice(0, 220)); }); p.on('pageerror', e => errors.push('page error: ' + String(e).slice(0, 220)));
  const bar = () => p.locator('#blazor-error-ui').isVisible().catch(() => false), start = async at => { await p.goto(new URL(at, process.env.URL).href, { timeout: 120000 }); for (let i = 0; i < 120 && !(await p.locator('nav a, .nav-link').count()) && !(await bar()); i++) await p.waitForTimeout(500); };
  await start(''); if (await bar() || !(await p.locator('nav a, .nav-link').count())) { console.log(`FAIL the program does not start: ${errors.slice(0, 2).join(' | ')}`); await b.close(); process.exit(1); }
  const links = [...new Set(await p.locator('nav a, .nav-link').evaluateAll(a => a.map(x => x.getAttribute('href')).filter(h => h != null && !/^https?:|^#|^mailto/.test(h))))]; console.log(`${links.length} pages, file system ${process.env.ALLOW ? 'allowed' : 'refused'}`);
  for (const at of links) {
    errors = []; await start(at === '' ? './' : at.replace(/^\//, '')); await p.waitForTimeout(1500); const broken = await bar(), said = [...new Set(errors)].filter(e => !/Failed to load resource|favicon/.test(e)); if (broken) bad++;
    if (broken || said.length) console.log(`${broken ? 'FAIL' : 'ok, but said'} ${at || '/'}: ${said.slice(0, 2).join(' | ') || 'the error bar'}`);
  }
  console.log(bad ? `${bad} of ${links.length} FAILED` : `ALL ${links.length} OK`); await b.close(); process.exit(bad ? 1 : 0);
})().catch(e => { console.log('FAIL ' + String(e).slice(0, 400)); process.exit(1); });
