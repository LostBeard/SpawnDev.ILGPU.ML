// Runs a model named in the AI Chat page's address (?repo=&file=...) once: how long it loads, what it answers and how fast, and the card's memory and the page's messages meanwhile.
//   node tools/serve-demo.mjs <published wwwroot> 5071 <models folder>
//   node tools/drive-ai-chat-address.js "http://127.0.0.1:5071/ai-chat?here=1&repo=local/qwen4-two-layers&file=qwen4-L03-mtp.gguf" <profile folder> ["question" ...]
// The profile folder keeps the model between runs (OPFS): put it on a disk with room for the whole model. PW: playwright-core's folder. TURNS_MAX_MIN (30): for each answer. Exit code 1 when anything failed.
const { chromium } = require(process.env.PW || 'L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core');
const { spawn } = require('child_process'); const fs = require('fs'), path = require('path');
const [address, profile, ...asked] = process.argv.slice(2); const questions = asked.length ? asked : ['What is the capital of France? Answer in one sentence.', 'And of Italy?'];
if (!profile) { console.log('usage: see the top of this file'); process.exit(2); } fs.mkdirSync(profile, { recursive: true });
(async () => {
  let used = 0, peak = 0; const smi = spawn('nvidia-smi', ['--query-gpu=memory.used', '--format=csv,noheader,nounits', '-lms', '200']); smi.on('error', () => {}); smi.stdout?.on('data', d => { for (const l of String(d).split('\n')) if (+l) { used = +l; peak = Math.max(peak, used); } });
  await new Promise(r => setTimeout(r, 700)); const before = used; const t0 = Date.now(), s = () => ((Date.now() - t0) / 1000).toFixed(1) + ' s', card = () => `card ${used} MB (peak ${peak}, before ${before})`;
  const ctx = await chromium.launchPersistentContext(profile, { executablePath: process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe', headless: true, viewport: { width: 1280, height: 1000 }, args: ['--enable-unsafe-webgpu'] });
  const page = ctx.pages()[0] || await ctx.newPage(); let failed = 0; const fail = m => { failed++; console.log(`FAIL ${m}`); };
  page.on('console', m => { const t = m.text(); if (/\[AiChat|expert|Expert|lost|Lost/.test(t) || m.type() === 'error') console.log(`  ${s()} ${m.type()}: ${t.slice(0, 420)}`); }); page.on('pageerror', e => fail('page error: ' + String(e).slice(0, 300))); page.on('crash', () => fail('the page crashed'));
  // COUNT=1: what the page asks of WebGPU for each token: dispatches, submits, uploads, waits for a buffer (each is a round trip to the card) and how long they take
  if (process.env.COUNT) await page.addInitScript(() => {
    const c = window.__gpu = { dispatch: 0, submit: 0, submitMs: 0, write: 0, writeMs: 0, writeMB: 0, map: 0, mapMs: 0, bind: 0, pipe: 0, buffer: 0, done: 0, doneMs: 0 };
    const count = (o, k, n, ms, more) => { const f = o[k]; o[k] = function (...a) { const t = performance.now(), r = f.apply(this, a); c[n]++; if (more) more(a); if (r && r.then) r.then(() => { c[ms] += performance.now() - t; }, () => {}); else if (ms) c[ms] += performance.now() - t; return r; }; };
    count(GPUComputePassEncoder.prototype, 'dispatchWorkgroups', 'dispatch'); count(GPUQueue.prototype, 'submit', 'submit', 'submitMs'); count(GPUQueue.prototype, 'onSubmittedWorkDone', 'done', 'doneMs'); count(GPUBuffer.prototype, 'mapAsync', 'map', 'mapMs');
    count(GPUQueue.prototype, 'writeBuffer', 'write', 'writeMs', a => { c.writeMB += (a[4] ?? a[2].byteLength ?? 0) / 1048576; }); count(GPUDevice.prototype, 'createBindGroup', 'bind'); count(GPUDevice.prototype, 'createComputePipeline', 'pipe'); count(GPUDevice.prototype, 'createBuffer', 'buffer');
  });
  const counted = async () => process.env.COUNT ? page.evaluate(() => ({ at: performance.now(), ...window.__gpu })) : null; let tokens = 0; page.on('console', m => { const t = /\[AiChat-Perf\].*?\| (\d+) toks/.exec(m.text()); if (t) tokens = +t[1]; });
  try {
    await page.goto(address); await page.locator('.models li').first().waitFor({ timeout: 120000 }); const name = (await page.locator('.models li').first().innerText()).replace(/\s+/g, ' '); console.log(`${s()} choice: ${name.slice(0, 150)}`);
    if (!/named in this page/.test(name)) throw new Error('the model from the address is not offered'); const loading = Date.now(); await page.locator('.models li').first().click(); let last = '';
    while (!(await page.locator('.composer textarea, .error').count())) { await page.waitForTimeout(500); const t = (await page.locator('.loading p').first().innerText({ timeout: 1000 }).catch(() => '')).replace(/\d+(%| MiB)/, '..'); if (t && t !== last) { console.log(`  ${s()} ${t.slice(0, 120)}  ${card()}`); last = t; } }
    if (await page.locator('.error').count()) throw new Error('load: ' + (await page.locator('.error').innerText()).slice(0, 500));
    console.log(`${s()} LOADED in ${((Date.now() - loading) / 1000).toFixed(1)} s, ${card()}; ${(await page.locator('.model-tag').innerText()).replace(/\s+/g, ' ').slice(0, 160)}`);
    for (let i = 0; i < questions.length; i++) {
      const c0 = await counted(); const t = Date.now(); await page.locator('.composer textarea').fill(questions[i]); await page.locator('.composer button.primary').click(); await page.locator('.transcript .msg.assistant').nth(i).waitFor({ timeout: 60000 });
      await page.locator('.composer button.primary:not(.stop)').waitFor({ timeout: 60000 * (+process.env.TURNS_MAX_MIN || 30) }); const a = await page.locator('.transcript .msg.assistant .text').nth(i).innerText();
      console.log(`${s()} answer ${i + 1} after ${((Date.now() - t) / 1000).toFixed(1)} s, ${card()}: ${JSON.stringify(a.slice(0, 400))}`); if (!a.trim()) fail(`answer ${i + 1} is empty`); await page.waitForTimeout(500);
      if (c0 && tokens) { const c1 = await counted(); console.log(`    a token (of ${tokens}, prompt included): ` + Object.keys(c1).map(k => `${k} ${((c1[k] - c0[k]) / tokens).toFixed(k === 'at' ? 0 : 1)}`).join(', ')); }
    }
  } catch (e) { fail(String(e.message || e).slice(0, 700)); }
  await page.screenshot({ path: path.join(profile, 'last.png') }).catch(() => {}); await ctx.close().catch(() => {}); smi.kill(); console.log(failed ? `${failed} FAILED` : 'ALL OK'); process.exit(failed ? 1 : 0);
})();
