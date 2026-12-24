// Unit tests of the demo's /tests page in the real Safari on BrowserStack (Mac, iPhone, iPad), over WebDriver: Playwright only drives a WebKit of its own. Prints each test's result, and what the browser offers.
// The page is a public one with a certificate of its own. One from this PC through BrowserStack Local does not work: WebGPU and storage want https, and Safari stops at a self-made certificate, whose warning cannot be scripted
// (tried 2026-12-24, Safari 27: acceptInsecureCerts is ignored).
// BEFORE=<file>: a script that runs in the page before the tests, to try a change in the browser's functions.
//   [PAGE=<address of the demo>] [ONLY=Mac,iPhone,iPad] node tools/bs-safari-tests.js WebGPUTests.<test> [...]
const user = process.env.BROWSERSTACK_USERNAME, key = process.env.BROWSERSTACK_ACCESS_KEY, hub = 'https://hub-cloud.browserstack.com/wd/hub', page = process.env.PAGE || 'https://lostbeard.github.io/SpawnDev.ILGPU.ML/', tests = process.argv.slice(2);
const mask = t => String(t).split(key).join('***').split(user).join('***'), auth = 'Basic ' + Buffer.from(`${user}:${key}`).toString('base64');
const call = async (method, at, body) => { const r = await fetch(hub + at, { method, headers: { authorization: auth, 'content-type': 'application/json' }, body: body ? JSON.stringify(body) : undefined, signal: AbortSignal.timeout(240000) }), j = await r.json().catch(() => ({})); if (j.value?.error) throw new Error(`${j.value.error}: ${j.value.message}`.slice(0, 400)); return j.value; };
const machines = [
  { name: 'Mac', caps: { browserName: 'Safari', browserVersion: 'latest', 'bstack:options': { os: 'OS X', osVersion: process.env.BS_OS_VERSION || 'Golden Gate', buildName: 'ILGPU.ML Qwen4' } } },
  { name: 'iPhone', caps: { browserName: 'safari', 'bstack:options': { deviceName: process.env.BS_IPHONE || 'iPhone 17', realMobile: 'true', buildName: 'ILGPU.ML Qwen4' } } },
  { name: 'iPad', caps: { browserName: 'safari', 'bstack:options': { deviceName: process.env.BS_IPAD || 'iPad Pro 13 2025', realMobile: 'true', buildName: 'ILGPU.ML Qwen4' } } },
].filter(m => !process.env.ONLY || process.env.ONLY.split(',').includes(m.name));
const offers = `const done = arguments[arguments.length - 1]; (async () => { const o = { secure: self.isSecureContext, isolated: self.crossOriginIsolated }; try { const a = await navigator.gpu?.requestAdapter(); o.gpu = a ? a.info?.vendor + ', buffers a stage ' + a.limits.maxStorageBuffersPerShaderStage + ', subgroups ' + a.features.has('subgroups') : 'none'; } catch (e) { o.gpu = String(e); }
  try { await navigator.storage.getDirectory(); o.files = 'yes'; } catch (e) { o.files = String(e).slice(0, 100); } o.ready = !!document.querySelector('table.unit-test-ready'); o.title = document.title; done(JSON.stringify(o)); })();`;
const press = `const [type, method] = arguments[0].split('.'); const r = [...document.querySelectorAll('table.unit-test-view tbody tr')].find(r => r.className.includes(type) && r.className.split(/[\\s.\\-]+/).includes(method)); if (!r) return 'none'; window.__row = r; const b = [...r.querySelectorAll('button')].find(b => b.textContent.trim() === 'Run'); if (!b || b.disabled) return 'not ready'; b.click(); return 'ok';`;
const state = `const r = window.__row, b = [...r.querySelectorAll('button')].find(b => b.textContent.trim() === 'Run'); return JSON.stringify({ busy: !b || b.disabled, cls: r.className, text: (r.querySelector('.test-state')?.textContent || '').replace(/\\s+/g, ' ').slice(0, 300) });`;
Promise.all(machines.map(async m => {
  let id = null, failed = 0, passed = 0, skipped = 0; const say = t => console.log(`${m.name}: ${t}`); try {
    m.caps['bstack:options'].sessionName = 'Qwen4 tests in Safari, ' + m.name; const s = await call('POST', '/session', { capabilities: { alwaysMatch: m.caps } }); id = s.sessionId; await call('POST', `/session/${id}/timeouts`, { script: 60000, pageLoad: 180000 });
    await call('POST', `/session/${id}/url`, { url: new URL('tests', page).href }); let o = null; const t0 = Date.now(); do { await new Promise(r => setTimeout(r, 4000)); o = JSON.parse(await call('POST', `/session/${id}/execute/async`, { script: offers, args: [] })); } while (!o.ready && Date.now() - t0 < 150000);
    say(`Safari ${s.capabilities.browserVersion || ''} ${s.capabilities.platformVersion || ''} ${JSON.stringify(o)}`); if (!o.ready) throw new Error('the test page did not come up');
    if (process.env.BEFORE) say('before the tests: ' + await call('POST', `/session/${id}/execute/sync`, { script: require('fs').readFileSync(process.env.BEFORE, 'utf8'), args: [] }));
    for (const t of tests) {
      const t1 = Date.now(), how = await call('POST', `/session/${id}/execute/sync`, { script: press, args: [t] }); if (how !== 'ok') { failed++; say(`FAIL ${t}: ${how}`); continue; } let r; do { await new Promise(r => setTimeout(r, 1000)); r = JSON.parse(await call('POST', `/session/${id}/execute/sync`, { script: state, args: [] })); } while (r.busy && Date.now() - t1 < 300000);
      const good = /test-success/.test(r.cls), none = /test-unsupported/.test(r.cls); good ? passed++ : none ? skipped++ : failed++; say(`${good ? 'ok  ' : none ? 'skip' : 'FAIL'} ${t} ${((Date.now() - t1) / 1000).toFixed(0)} s${good ? '' : ' ' + (r.busy ? 'no end after 300 s' : r.text)}`); if (r.busy) break;
    }
    if (process.env.BEFORE) say('after them: ' + await call('POST', `/session/${id}/execute/sync`, { script: 'return JSON.stringify({ ...document.documentElement.dataset });', args: [] }));
  } catch (e) { failed++; say('FAIL ' + mask(e.message || e).slice(0, 400)); } finally { say(`${passed} passed, ${failed} failed, ${skipped} skipped`); if (id) await call('DELETE', `/session/${id}`).catch(() => { }); }
})).then(() => process.exit(0));
