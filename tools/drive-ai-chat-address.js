// Runs a model named in the AI Chat page's address (?repo=&file=...) once: how long it loads, what it answers and how fast, and the card's memory and the page's messages meanwhile.
//   node tools/serve-demo.mjs <published wwwroot> 5071 <models folder>
//   node tools/drive-ai-chat-address.js "http://127.0.0.1:5071/ai-chat?here=1&repo=local/qwen4-two-layers&file=qwen4-L03-mtp.gguf" <profile folder> ["question" ...]
// The profile folder keeps the model between runs (OPFS): put it on a disk with room for the whole model. PW: playwright-core's folder. TURNS_MAX_MIN (30): for each answer. Exit code 1 when anything failed.
const { chromium } = require(process.env.PW || 'L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core');
const { spawn } = require('child_process'); const fs = require('fs'), path = require('path');
const [address, profile, ...asked] = process.argv.slice(2); /* @file: the question is what the file holds, for long ones */ const questions = asked.length ? asked.map(q => q.startsWith('@') ? fs.readFileSync(q.slice(1), 'utf8') : q) : ['What is the capital of France? Answer in one sentence.', 'And of Italy?'];
if (!profile) { console.log('usage: see the top of this file'); process.exit(2); } fs.mkdirSync(profile, { recursive: true });
(async () => {
  let used = 0, peak = 0; const smi = spawn('nvidia-smi', ['--query-gpu=memory.used', '--format=csv,noheader,nounits', '-lms', '200']); smi.on('error', () => {}); smi.stdout?.on('data', d => { for (const l of String(d).split('\n')) if (+l) { used = +l; peak = Math.max(peak, used); } });
  await new Promise(r => setTimeout(r, 700)); const before = used; const t0 = Date.now(), s = () => ((Date.now() - t0) / 1000).toFixed(1) + ' s', os = require('os'), ram0 = os.freemem(); let ramLeast = ram0; const ramTimer = setInterval(() => ramLeast = Math.min(ramLeast, os.freemem()), 200); ramTimer.unref();
  // the PC's memory too: a page that keeps what it has read shows there
  const card = () => `card ${used} MB (peak ${peak}, before ${before}), the PC's memory: ${((ram0 - os.freemem()) / 1e9).toFixed(1)} GB taken, ${((ram0 - ramLeast) / 1e9).toFixed(1)} at most`;
  const ctx = await chromium.launchPersistentContext(profile, { executablePath: process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless: true, viewport: { width: 1280, height: 1000 }, args: ['--enable-unsafe-webgpu'] });
  const page = ctx.pages()[0] || await ctx.newPage(); let failed = 0; const fail = m => { failed++; console.log(`FAIL ${m}`); };
  let warmed = false; page.on('console', m => { if (/\[AiChat\] warm-up/.test(m.text())) warmed = true; });
  page.on('console', m => { const t = m.text(); if (/\[AiChat|DeviceRoom|expert|Expert|lost|Lost/.test(t) || m.type() === 'error') console.log(`  ${s()} ${m.type()}: ${t.slice(0, 420)}`); }); page.on('pageerror', e => fail('page error: ' + String(e).slice(0, 300))); page.on('crash', () => fail('the page crashed'));
  // COUNT=1: what the page asks of WebGPU for each token: dispatches, submits, uploads, waits for a buffer (each is a round trip to the card) and how long they take
  // HIDE=<feature>: the page is told that the card does not have it (HIDE=subgroups: the kernels Firefox gets, in Chrome)
  if (process.env.HIDE) await page.addInitScript(hidden => { const g = Object.getOwnPropertyDescriptor(GPUAdapter.prototype, 'features').get; Object.defineProperty(GPUAdapter.prototype, 'features', { get() { const f = new Set(g.call(this)); f.delete(hidden); return f; } }); }, process.env.HIDE);
  if (process.env.COUNT) await page.addInitScript(() => {
    const c = window.__gpu = { dispatch: 0, submit: 0, submitMs: 0, write: 0, writeMs: 0, writeMB: 0, map: 0, mapMs: 0, bind: 0, pipe: 0, buffer: 0, done: 0, doneMs: 0 };
    const count = (o, k, n, ms, more) => { const f = o[k]; o[k] = function (...a) { const t = performance.now(), r = f.apply(this, a); c[n]++; if (more) more(a); if (r && r.then) r.then(() => { c[ms] += performance.now() - t; }, () => {}); else if (ms) c[ms] += performance.now() - t; return r; }; };
    count(GPUComputePassEncoder.prototype, 'dispatchWorkgroups', 'dispatch'); count(GPUQueue.prototype, 'submit', 'submit', 'submitMs'); count(GPUQueue.prototype, 'onSubmittedWorkDone', 'done', 'doneMs'); count(GPUBuffer.prototype, 'mapAsync', 'map', 'mapMs');
    count(GPUQueue.prototype, 'writeBuffer', 'write', 'writeMs', a => { c.writeMB += (a[4] ?? a[2].byteLength ?? 0) / 1048576; }); count(GPUDevice.prototype, 'createBindGroup', 'bind'); count(GPUDevice.prototype, 'createComputePipeline', 'pipe'); count(GPUDevice.prototype, 'createBuffer', 'buffer');
  });
  // TRACE=1: what happens during one token: the last 60 ms and more of a generation as a list of events
  if (process.env.TRACE) await page.addInitScript(() => {
    const ev = window.__ev = []; const add = (n, x) => { ev.push([performance.now(), n, x]); if (ev.length > 6000) ev.splice(0, 3000); };
    const wrap = (o, k, n, say) => { const f = o[k]; o[k] = function (...a) { add(n, say ? say(a) : ''); const r = f.apply(this, a); if (r && r.then) r.then(() => add(n + ' done', ''), () => {}); return r; }; };
    wrap(GPUQueue.prototype, 'submit', 'submit'); wrap(GPUBuffer.prototype, 'mapAsync', 'map'); wrap(GPUQueue.prototype, 'onSubmittedWorkDone', 'workDone'); wrap(GPUQueue.prototype, 'writeBuffer', 'write', a => (a[4] ?? a[2].byteLength ?? 0) + ' B'); wrap(GPUDevice.prototype, 'createBuffer', 'createBuffer', a => a[0].size + ' B');
    const W = Worker.prototype.postMessage; Worker.prototype.postMessage = function (...a) { add('to worker', ''); return W.apply(this, a); }; const st = window.setTimeout; window.setTimeout = function (f, ms, ...a) { add('setTimeout', ms); return st.call(this, f, ms, ...a); };
    new PerformanceObserver(l => { for (const e of l.getEntries()) ev.push([e.startTime, 'LONG TASK', Math.round(e.duration) + ' ms']); }).observe({ entryTypes: ['longtask'] });
  });
  // with TRACE=1 also: what the parts of a stop take, medians over the last 6,000 events: a question that is followed by reading from the file (to worker) is a stop
  const stops = async () => {
    if (!process.env.TRACE) return; const ev = (await page.evaluate(() => window.__ev.slice())).filter(e => e[1] !== 'LONG TASK').sort((a, b) => a[0] - b[0]), parts = { ask: [], host: [], read: [], upload: [], submit: [], whole: [] };
    for (let i = 0; i < ev.length; i++) {
      if (ev[i][1] !== 'map') continue; const done = ev.findIndex((e, k) => k > i && e[1] === 'map done'); if (done < 0) break; if (ev[done + 1]?.[1] !== 'to worker') continue;
      const write = ev.findIndex((e, k) => k > done && e[1] === 'write'), submit = ev.findIndex((e, k) => k > done && e[1] === 'submit'), next = ev.findIndex((e, k) => k > done && e[1] === 'map'); if (write < 0 || submit < 0 || next < 0) break;
      parts.ask.push(ev[done][0] - ev[i][0]); parts.host.push(ev[done + 1][0] - ev[done][0]); parts.read.push(ev[write][0] - ev[done + 1][0]); parts.upload.push(ev[submit][0] - ev[write][0]); parts.submit.push(ev[next][0] - ev[submit][0]); parts.whole.push(ev[next][0] - ev[i][0]);
    }
    const med = (v, q) => v.sort((a, b) => a - b)[Math.floor(v.length * q)]?.toFixed(1); console.log(`    ${parts.ask.length} stops, ms, median (10 % / 90 %): ` + Object.entries(parts).map(([n, v]) => `${n} ${med(v, .5)} (${med(v, .1)} / ${med(v, .9)})`).join(', '));
  };
  const traced = async () => { if (!process.env.TRACE) return; const ev = (await page.evaluate(() => window.__ev.slice())).sort((a, b) => a[0] - b[0]); const end = ev.length - 200, t0 = ev[Math.max(0, end - 90)]?.[0] ?? 0; let last = t0; for (const [t, n, x] of ev.slice(Math.max(0, end - 90), end)) { console.log(`      ${(t - t0).toFixed(1).padStart(7)} ms (+${(t - last).toFixed(1)}) ${n} ${x}`); last = t; } };
  const counted = async () => process.env.COUNT ? page.evaluate(() => ({ at: performance.now(), ...window.__gpu })) : null; let tokens = 0; page.on('console', m => { const t = /\[AiChat-Perf\].*?\| (\d+) toks/.exec(m.text()); if (t) tokens = +t[1]; });
  try {
    await page.goto(address); await page.locator('.models li').first().waitFor({ timeout: 120000 }); const name = (await page.locator('.models li').first().innerText()).replace(/\s+/g, ' '); console.log(`${s()} choice: ${name.slice(0, 150)}`);
    if (!/named in this page/.test(name)) throw new Error('the model from the address is not offered'); const loading = Date.now(); await page.locator('.models li').first().click(); const start = page.locator('.asking button.start'), asks = page.locator('.asking'); if (await asks.waitFor({ timeout: 2000 }).then(() => true, () => false)) { await start.waitFor({ timeout: 60000 }); console.log(`${s()} ${(await asks.innerText()).replace(/\s+/g, ' ')}`); if (process.env.ASKED) await page.screenshot({ path: process.env.ASKED }); await start.click({ timeout: 5000 }); } let last = '';
    while (!(await page.locator('.composer textarea, .error').count())) { await page.waitForTimeout(500); const t = (await page.locator('.loading p').first().innerText({ timeout: 1000 }).catch(() => '')).replace(/\d+(%| MiB)/, '..'); if (t && t !== last) { console.log(`  ${s()} ${t.slice(0, 120)}  ${card()}`); last = t; } }
    if (await page.locator('.error').count()) throw new Error('load: ' + (await page.locator('.error').innerText()).slice(0, 500));
    console.log(`${s()} LOADED in ${((Date.now() - loading) / 1000).toFixed(1)} s, ${card()}; ${(await page.locator('.model-tag').innerText()).replace(/\s+/g, ' ').slice(0, 160)}`);
    if (process.env.WARM) for (let i = 0; i < 1200 && !warmed; i++) await page.waitForTimeout(250);      // WARM=1: as a visitor who types for a while; without it the question comes at once and stops the warm-up
    if (process.env.WAIT) await page.waitForTimeout(1000 * +process.env.WAIT);      // WAIT=seconds: more time between the warm-up and the first question
    for (let i = 0; i < questions.length; i++) {
      if (process.env.NEW && i > 0) { await page.locator('.bar button', { hasText: 'New conversation' }).click(); await page.waitForTimeout(300); }      // NEW=1: every question begins a conversation of its own
      if (process.env.LOSE && i === 1) {      // LOSE=1: Chrome's GPU process is crashed while the second question is answered; the page must say so, keep the text, and answer the same question after loading again
        await page.locator('.composer textarea').fill(questions[i]); await page.locator('.composer button.primary').click(); await page.waitForTimeout(8000); await (await ctx.newCDPSession(page)).send('Browser.crashGpuProcess'); const gone = Date.now();
        await page.locator('.lost button').waitFor({ timeout: 60000 }); console.log(`${s()} after ${((Date.now() - gone) / 1000).toFixed(1)} s: ${(await page.locator('.lost').innerText()).replace(/\s+/g, ' ')}`); if (process.env.ASKED) await page.screenshot({ path: process.env.ASKED.replace('.png', '-lost.png') });
        const before = await page.locator('.transcript .msg').count(); await page.locator('.lost button:not([disabled])').click({ timeout: 60000 }); await page.locator('.composer textarea:not([disabled])').waitFor({ timeout: 300000 });
        const after = await page.locator('.transcript .msg').count(), typed = await page.locator('.composer textarea').inputValue(); console.log(`${s()} loaded again, ${card()}: ${before} messages before, ${after} after, in the box: ${JSON.stringify(typed.slice(0, 80))}`); if (after < 2) fail('the conversation is gone'); continue;
      }
      const c0 = await counted(); const t = Date.now(); await page.locator('.composer textarea').fill(questions[i]); await page.locator('.composer button.primary').click(); await page.locator('.transcript .msg.assistant').nth(process.env.NEW ? 0 : i).waitFor({ timeout: 60000 });
      await page.locator('.composer button.primary:not(.stop)').waitFor({ timeout: 60000 * (+process.env.TURNS_MAX_MIN || 30) }); const a = await page.locator('.transcript .msg.assistant .text').nth(process.env.NEW ? 0 : i).innerText();
      console.log(`${s()} answer ${i + 1} after ${((Date.now() - t) / 1000).toFixed(1)} s, ${card()}: ${JSON.stringify(a.slice(0, 400))}`); if (process.env.ANSWERS) fs.writeFileSync(`${process.env.ANSWERS}-${i + 1}.txt`, a); if (!a.trim()) fail(`answer ${i + 1} is empty`); await page.waitForTimeout(500);
      await stops(); if (i === 0) await traced();
      if (c0 && tokens) { const c1 = await counted(); console.log(`    a token (of ${tokens}, prompt included): ` + Object.keys(c1).map(k => `${k} ${((c1[k] - c0[k]) / tokens).toFixed(k === 'at' ? 0 : 1)}`).join(', ')); }
    }
  } catch (e) { fail(String(e.message || e).slice(0, 700)); }
  await page.screenshot({ path: path.join(profile, 'last.png') }).catch(() => {}); await ctx.close().catch(() => {}); smi.kill(); console.log(failed ? `${failed} FAILED` : 'ALL OK'); process.exit(failed ? 1 : 0);
})();
