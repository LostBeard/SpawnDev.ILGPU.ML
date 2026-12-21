// The LIVE demo on a real BrowserStack machine: what a visitor on a Mac, or on Windows without a usable GPU, meets. Nothing runs on this PC.
//   node browserstack_live_run.cjs --os mac|win11 [--pages classify,depth,benchmark] [--url https://lostbeard.github.io/SpawnDev.ILGPU.ML] [--seconds 240] [--shots dir] [--backend Wasm]
// Each page: first load, its own sample on the backend it starts on, what it says about that backend. "benchmark": Run Benchmarks, then every row.
// Credentials come from BROWSERSTACK_USERNAME / BROWSERSTACK_ACCESS_KEY and are cut out of everything printed (Playwright puts the URL in its errors).
const path = require('path'), fs = require('fs');
const arg = (n, d) => { const i = process.argv.indexOf('--' + n); return i < 0 ? d : process.argv[i + 1]; };
// A shell started before they were set does not have them: then the user's own environment (registry), as PMT's BrowserStackRemote does.
const env = n => process.env[n] || (() => { try { return require('child_process').execFileSync('reg', ['query', 'HKCU\\Environment', '/v', n], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).split(/REG_\w+\s+/)[1].trim(); } catch { return ''; } })();
const user = env('BROWSERSTACK_USERNAME'), key = env('BROWSERSTACK_ACCESS_KEY');
if (!user || !key) { console.error('BrowserStack credentials are not set'); process.exit(2); }
const clean = s => [key, user].reduce((t, x) => t.split(x).join('***').split(encodeURIComponent(x)).join('***'), String(s)).replace(/wss:\/\/\S+/g, 'wss://***');
const say = s => console.log(clean(s));
const pkg = path.resolve(__dirname, '../../PlaywrightMultiTest/bin/Release/net10.0/.playwright/package');
const { chromium } = require(pkg), version = require(pkg + '/package.json').version;
const OS = { mac: ['OS X', 'Golden Gate'], win11: ['Windows', '11'] }[arg('os', 'win11')];
const base = arg('url', 'https://lostbeard.github.io/SpawnDev.ILGPU.ML'), limit = 1000 * +arg('seconds', 240), shots = arg('shots', ''), pick = arg('backend', '');
const pages = arg('pages', 'classify,depth,style,super-res,pose,remove-bg,detect,face,sentiment').split(',');
const sleep = ms => new Promise(r => setTimeout(r, ms));
const text = (page, sel) => page.evaluate(s => ((document.querySelector(s) || {}).textContent || '').trim(), sel);

async function demo(page, log, name) {
  const before = log.length;
  await page.goto(`${base}/${name}`, { waitUntil: 'domcontentloaded', timeout: 120000 });
  await page.waitForSelector('.bs-select', { timeout: 180000 });
  if (pick && pick !== await page.evaluate(() => document.querySelector('.bs-select').value)) {   // a backend of our choice instead of the page's
    await page.waitForSelector('.bs-select:not([disabled])', { timeout: 60000 }); await page.selectOption('.bs-select', pick); await sleep(1500);
    await page.waitForSelector('.bs-select:not([disabled])', { timeout: 180000 });
  }
  const t0 = Date.now();
  if (name === 'sentiment') { await page.click('.sample-chip', { timeout: 60000 }); await page.click('.run-btn:not([disabled])', { timeout: 60000 }); }
  else if (name === 'tts') await page.click('.tts-actions .speak-btn:not([disabled])', { timeout: 60000 });
  else if (name === 'generate') await page.click('button.gen-btn:not([disabled])', { timeout: 60000 });   // its own button; downloads the model on the first click
  else await page.click('button.sample-btn:not([disabled])', { timeout: 60000 });
  let ms = '', err = '', quiet = 0;
  while (Date.now() - t0 < limit) {
    await sleep(1000);
    err = await text(page, '.demo-backend-error, .error-banner, .tts-error'); if (err) break;
    ms = await text(page, '.timer-ms');
    const busy = await page.evaluate(() => !!document.querySelector('.bs-select:disabled'));
    if (parseFloat(ms) > 0 && !busy) break;
    if (busy) quiet = 0; else if (++quiet > 30) { err = 'the page stopped without a result or an error'; break; }
  }
  const shown = await page.evaluate(() => document.querySelector('.bs-select').value), notice = await text(page, '.demo-backend-notice');
  const made = log.slice(before).filter(l => l.startsWith('[Demo] running on ')).pop() || '';
  const ok = !err && parseFloat(ms) > 0 && made.includes(shown);
  say(`${ok ? 'ok  ' : 'FAIL'} ${name.padEnd(10)} shows ${shown}, ${made || 'no device created'}, ${((Date.now() - t0) / 1000).toFixed(0)} s in all, last run ${ms || '-'} ms${notice ? ' | notice: ' + notice : ''}${err ? ' | error: ' + err.slice(0, 300) : ''}`);
  return ok;
}

// /ai-chat: the first model, one question; the page's own [AiChat-Perf] line has the speed
async function chat(page, log) {
  const before = log.length;
  await page.goto(`${base}/ai-chat`, { waitUntil: 'domcontentloaded', timeout: 120000 });
  await page.click('li.selectable', { timeout: 180000 });
  const t0 = Date.now();
  await page.waitForSelector('.composer textarea:not([disabled])', { timeout: limit });
  const loaded = ((Date.now() - t0) / 1000).toFixed(0);
  await page.fill('.composer textarea', 'In one sentence: what is a GPU?');
  await page.click('.composer button.primary:not(.stop)', { timeout: 60000 });
  const t1 = Date.now(); let answer = '', err = '';
  while (Date.now() - t1 < limit) {
    await sleep(1000);
    err = await text(page, '.error'); if (err) break;
    const typing = await page.$('.typing');
    answer = await page.evaluate(() => (([...document.querySelectorAll('.msg.assistant .text')].pop() || {}).textContent || '').trim());
    if (answer && !typing) break;
  }
  const accel = await text(page, '.accel'), perf = log.slice(before).filter(l => l.includes('[AiChat-Perf]')).pop() || 'no perf line';
  const ok = !err && answer.length > 0;
  say(`${ok ? 'ok  ' : 'FAIL'} ai-chat    on ${accel}, model loaded in ${loaded} s, answered in ${((Date.now() - t1) / 1000).toFixed(0)} s: "${answer.slice(0, 120)}"${err ? ' | error: ' + err : ''}`);
  say('     ' + perf.replace(/^.*\[AiChat-Perf\]/, '[AiChat-Perf]'));
  return ok;
}

async function benchmark(page) {
  await page.goto(`${base}/benchmark`, { waitUntil: 'domcontentloaded', timeout: 120000 });
  await page.waitForSelector('.bench-run-btn', { timeout: 180000 });
  for (const box of await page.$$('.bench-check input')) await box.check();   // every test on every backend: the page's default is MatMul on WebGPU only
  await page.click('.bench-run-btn');
  const t0 = Date.now();
  await sleep(3000);   // results appear one by one: done = the progress bar is gone
  while (Date.now() - t0 < 4 * limit && (await page.$('.bench-progress') || !(await page.$('.bench-rerun-btn')))) await sleep(2000);
  if (await page.$('.bench-progress')) say('     benchmark  still running at: ' + await text(page, '.bench-current-test'));
  const rows = await page.evaluate(() => [...document.querySelectorAll('.result-group')].flatMap(g => [...g.querySelectorAll('.result-bar-row')].map(r =>
    ({ test: g.querySelector('.group-title').textContent.trim(), backend: r.querySelector('.result-backend').textContent.trim(), failed: r.classList.contains('failed'),
       time: ((r.querySelector('.result-time') || {}).textContent || '').trim(), error: ((r.querySelector('.result-error') || {}).textContent || '').trim() }))));
  for (const r of rows) say(`${r.failed ? 'FAIL' : 'ok  '} benchmark  ${r.test.padEnd(24)} ${r.backend.padEnd(8)} ${r.time} ${r.error}`);
  say(`     benchmark  ${rows.length} rows, GPU: ${await page.evaluate(() => [...document.querySelectorAll('.device-row')].map(d => d.textContent.trim()).filter(t => /GPU/.test(t)).join(' '))}`);
  return rows.length > 0 && !rows.some(r => r.failed);
}

(async () => {
  const caps = { browser: 'chrome', browser_version: 'latest', os: OS[0], os_version: OS[1], name: 'ML live demo', build: 'Live demo ' + new Date().toISOString().slice(0, 10),
    'browserstack.username': user, 'browserstack.accessKey': key, 'browserstack.idleTimeout': '300', 'client.playwrightVersion': version };
  const browser = await chromium.connect('wss://cdp.browserstack.com/playwright?caps=' + encodeURIComponent(JSON.stringify(caps)), { timeout: 180000 });
  let bad = 0;
  try {
    const page = await (await browser.newContext()).newPage(), log = [];
    page.on('console', m => log.push(m.text())); page.on('pageerror', e => { log.push('pageerror ' + e); say('     pageerror stack: ' + String(e && e.stack || e).slice(0, 3000).replace(/\n/g, ' <- ')); });   // where, not only what
    say(`${OS.join(' ')}, Chrome ${browser.version()}, ${base}`);
    say('     ' + await page.evaluate(() => { const g = document.createElement('canvas').getContext('webgl2'), e = g && g.getExtension('WEBGL_debug_renderer_info');
      return `WebGL: ${g ? (e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'renderer hidden') : 'none'}; ${navigator.hardwareConcurrency} CPU threads`; }));
    for (const name of pages) {
      let ok = false;
      try { ok = name === 'benchmark' ? await benchmark(page) : name === 'ai-chat' ? await chat(page, log) : await demo(page, log, name); }
      catch (e) { say(`FAIL ${name.padEnd(10)} ${clean(e).split('\n')[0].slice(0, 300)}`); }
      if (!ok) { bad++; say('     console: ' + log.slice(-6).join(' || ').slice(0, 900)); }
      if (shots) { fs.mkdirSync(shots, { recursive: true }); try { await page.screenshot({ path: path.join(shots, `${arg('os', 'win11')}-${name}.png`) }); } catch { } }
      if (name === pages[0]) say('     ' + (log.find(l => /Build: /.test(l)) || 'no build line'));
    }
  } finally { await browser.close().catch(() => { }); }
  say(`RESULT: ${bad ? 'FAIL' : 'PASS'} (${pages.length - bad} of ${pages.length} pages)`);
  process.exit(bad ? 1 : 0);
})().catch(e => { say('could not run: ' + clean(e).split('\n')[0].slice(0, 400)); process.exit(1); });
