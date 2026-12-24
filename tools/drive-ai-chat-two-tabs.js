// Two tabs of the AI Chat page load the same model at once: the second one waits, says so, downloads none of it, and both answer. node tools/drive-ai-chat-two-tabs.js <address with / at the end> [model's name on the page]
const { chromium } = require('L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core'), base = process.argv[2], model = process.argv[3] || 'Gemma 3 270M'
let failed = 0; const check = (what, ok, more = '') => { if (!ok) failed++; console.log(`${ok ? 'ok   ' : 'FAIL '} ${what} ${more}`) }
;(async () => {
  const b = await chromium.launch({ channel: 'chrome', headless: false, args: ['--window-position=-2400,0'] }), c = await b.newContext({ viewport: { width: 1280, height: 900 } }), t0 = Date.now(), at = () => ((Date.now() - t0) / 1000).toFixed(1) + ' s'
  const tab = async name => {
    const p = await c.newPage(), t = { name, p, ranges: 0, bytes: 0, errors: [] }
    p.on('request', r => { const m = /bytes=(\d+)-(\d+)/.exec(r.headers().range || ''); if (m && /\.gguf/.test(r.url()) && +m[2] - +m[1] > 1e6) { t.ranges++; t.bytes += +m[2] - +m[1] + 1 } })
    p.on('console', m => { if (m.type() === 'error') t.errors.push(m.text().slice(0, 200)) }); p.on('pageerror', e => t.errors.push(String(e).slice(0, 200)))
    await p.goto(base + 'ai-chat'); await p.getByText(model).first().waitFor({ timeout: 60000 }); await p.evaluate(() => { self.said = []; new MutationObserver(() => { const s = document.querySelector('.ai-chat')?.innerText.match(/Another tab is downloading[^\n]*|Downloading [^\n]*|Opening [^\n]*/); if (s && self.said.at(-1) !== s[0]) self.said.push(s[0]) }).observe(document.body, { subtree: true, childList: true, characterData: true }) }); return t
  }
  const answer = async t => {
    const box = t.p.locator('.composer textarea'); await box.waitFor({ timeout: 90000 }); console.log(`      ${t.name}: chat there at ${at()}`); await box.fill('Name three colours.'); await box.press('Enter')
    await t.p.waitForFunction(() => !document.querySelector('.typing') && [...document.querySelectorAll('.msg.assistant .text')].some(e => e.textContent.trim().length > 5), null, { timeout: 60000 }); return (await t.p.locator('.msg.assistant .text').last().innerText()).replace(/\s+/g, ' ')
  }
  try {
    const one = await tab('first tab'), two = await tab('second tab'); await one.p.getByText(model).first().click(); await one.p.waitForFunction(() => self.said.some(s => /[1-9]\d?\s?%/.test(s)), null, { timeout: 60000 }).catch(() => {}); console.log('      second tab starts at', at(), 'the first says:', await one.p.evaluate(() => self.said.at(-1))); await two.p.getByText(model).first().click()
    const [a, d] = [await answer(one), await answer(two)], said = await two.p.evaluate(() => self.said)
    check('the first tab answers', a.length > 5, a.slice(0, 80)); check('the second tab answers', d.length > 5, d.slice(0, 80)); check('the second tab said that it waits', said.some(s => s.startsWith('Another tab')), JSON.stringify(said.slice(0, 6)))
    check('the first tab downloaded', one.bytes > 5e7, `${one.ranges} ranges, ${(one.bytes / 1e6).toFixed(0)} MB asked for`); check('the second tab downloaded none of it', two.bytes === 0, `${two.ranges} ranges, ${(two.bytes / 1e6).toFixed(0)} MB asked for`); for (const t of [one, two]) check(`no errors in the ${t.name}`, !t.errors.length, [...new Set(t.errors)].join(' | '))
  } catch (e) { failed++; console.log('STOPPED', at(), String(e).slice(0, 400)) }
  await b.close(); console.log(failed ? failed + ' FAILED' : 'ALL OK'); process.exit(failed ? 1 : 0)
})()
