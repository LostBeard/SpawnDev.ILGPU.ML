// A chat on the AI Chat page in the real Safari on BrowserStack (Mac, iPhone, iPad), over WebDriver: choose a model, ask, read the answer, go to the Model Cache page, remove the model.
//   [PAGE=<address of the demo>] [ONLY=Mac,iPhone,iPad] [MODEL="Gemma 3 270M"] [LOAD_MIN=7] node tools/bs-safari-chat.js
const user = process.env.BROWSERSTACK_USERNAME, key = process.env.BROWSERSTACK_ACCESS_KEY, hub = 'https://hub-cloud.browserstack.com/wd/hub', page = process.env.PAGE || 'https://lostbeard.github.io/SpawnDev.ILGPU.ML/', model = process.env.MODEL || 'Gemma 3 270M';
const mask = t => String(t).split(key).join('***').split(user).join('***'), auth = 'Basic ' + Buffer.from(`${user}:${key}`).toString('base64');
const call = async (method, at, body) => { const r = await fetch(hub + at, { method, headers: { authorization: auth, 'content-type': 'application/json' }, body: body ? JSON.stringify(body) : undefined, signal: AbortSignal.timeout(240000) }), j = await r.json().catch(() => ({})); if (j.value?.error) throw new Error(`${j.value.error}: ${j.value.message}`.slice(0, 400)); return j.value; };
const machines = [
  { name: 'Mac', caps: { browserName: 'Safari', browserVersion: 'latest', 'bstack:options': { os: 'OS X', osVersion: process.env.BS_OS_VERSION || 'Golden Gate', buildName: 'ILGPU.ML Qwen4' } } },
  { name: 'iPhone', caps: { browserName: 'safari', 'bstack:options': { deviceName: process.env.BS_IPHONE || 'iPhone 17', realMobile: 'true', buildName: 'ILGPU.ML Qwen4' } } },
  { name: 'iPad', caps: { browserName: 'safari', 'bstack:options': { deviceName: process.env.BS_IPAD || 'iPad Pro 13 2025', realMobile: 'true', buildName: 'ILGPU.ML Qwen4' } } },
].filter(m => !process.env.ONLY || process.env.ONLY.split(',').includes(m.name));
const sleep = ms => new Promise(r => setTimeout(r, ms));
Promise.all(machines.map(async m => {
  let id = null, failed = 0; const say = t => console.log(`${m.name}: ${t}`), check = (what, ok, more = '') => { if (!ok) failed++; say(`${ok ? 'ok  ' : 'FAIL'} ${what} ${String(more).slice(0, 400)}`) };
  try {
    m.caps['bstack:options'].sessionName = 'AI Chat in Safari, ' + m.name; const s = await call('POST', '/session', { capabilities: { alwaysMatch: m.caps } }); id = s.sessionId; await call('POST', `/session/${id}/timeouts`, { script: 60000, pageLoad: 180000 });
    const js = (script, ...args) => call('POST', `/session/${id}/execute/sync`, { script, args }), until = async (script, seconds, ...args) => { const t = Date.now(); let v; while (!(v = await js(script, ...args))) { if (Date.now() - t > seconds * 1000) return null; await sleep(700) } return v };
    const click = (sel, text) => js(`const e = [...document.querySelectorAll(arguments[0])].find(e => e.textContent.includes(arguments[1])); if (!e) return false; e.click(); return true`, sel, text);
    await call('POST', `/session/${id}/url`, { url: new URL('ai-chat', page).href }); check('the list is there', await until(`return [...document.querySelectorAll('.models li')].some(e => e.textContent.includes(arguments[0]))`, 90, model), `Safari ${s.capabilities.browserVersion || ''} ${s.capabilities.platformVersion || ''}`);
    check('not wider than the screen', await js(`return document.documentElement.scrollWidth <= innerWidth + 1`), await js(`return document.documentElement.scrollWidth + ' in ' + innerWidth`));
    await js(`self.said = []; new MutationObserver(() => { const s = document.querySelector('.ai-chat')?.innerText.match(/Downloading [^\\n]*|Opening [^\\n]*|Could not[^]*/); if (s && self.said.at(-1) !== s[0]) self.said.push(s[0]) }).observe(document.body, { subtree: true, childList: true, characterData: true })`);
    let t = Date.now(); await click('.models li', model); if (await until(`return !!document.querySelector('.asking button.primary')`, 8)) { say('it says first: ' + (await js(`return document.querySelector('.asking').innerText.replace(/\\s+/g, ' ')`)).slice(0, 1500)); t = Date.now(); await click('.asking button.primary', '') } const there = await until(`return document.querySelector('.composer textarea') ? 'chat' : document.querySelector('.ai-chat .error') ? 'error: ' + document.querySelector('.ai-chat').innerText.slice(0, 600) : ''`, 60 * (+process.env.LOAD_MIN || 7));
    check('the model is loaded', there === 'chat', `after ${((Date.now() - t) / 1000).toFixed(0)} s; ${there === 'chat' ? await js(`return document.querySelector('.chat .bar').innerText.replace(/\\s+/g, ' ')`) : there + ' said: ' + JSON.stringify((await js('return self.said')).slice(-3))}`);
    if (there === 'chat') {
      t = Date.now(); await js(`const a = document.querySelector('.composer textarea'); a.value = 'Name three colours.'; a.dispatchEvent(new Event('input', { bubbles: true }))`); await sleep(500); await click('.composer button.primary', 'Send');
      const a = await until(`return !document.querySelector('.typing') && [...document.querySelectorAll('.msg.assistant .text')].map(e => e.innerText).pop() || ''`, 180); check('an answer', a && a.trim().length > 5, `after ${((Date.now() - t) / 1000).toFixed(1)} s: ${JSON.stringify(a)}`);
      await click('.chat .bar button', 'Switch model'); await until(`return !!document.querySelector('.ai-chat .optin a')`, 30); await js(`document.querySelector('.ai-chat .optin a').click()`); check('the Model Cache page lists it', await until(`return location.pathname.endsWith('/cache') && /gemma|qwen|smol/i.test(document.querySelector('article, main').innerText)`, 30), await js('return location.href'));
      await js(`[...document.querySelectorAll('button')].find(b => /^\\s*(remove|delete)/i.test(b.textContent)).click()`); check('removed with one click', await until(`return /No models cached yet/.test(document.body.innerText)`, 30));
    }
  } catch (e) { failed++; say('FAIL ' + mask(e.message || e).slice(0, 400)); } finally { say(failed ? failed + ' FAILED' : 'ALL OK'); if (id) await call('DELETE', `/session/${id}`).catch(() => { }); }
})).then(() => process.exit(0));
