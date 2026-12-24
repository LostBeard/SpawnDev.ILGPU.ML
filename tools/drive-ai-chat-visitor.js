// The AI Chat page as a visitor goes through it: choose a model, chat, find the Model Cache page, remove the model. node tools/drive-ai-chat-visitor.js <address with / at the end> [folder for pictures/]
const { chromium } = require('L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core'), base = process.argv[2], S = process.argv[3]
let failed = 0; const check = (what, ok, more = '') => { if (!ok) failed++; console.log(`${ok ? 'ok   ' : 'FAIL '} ${what} ${more}`) }
;(async () => {
  const b = await chromium.launch({ channel: 'chrome', headless: false, args: ['--window-position=-2400,0'] }), c = await b.newContext({ viewport: { width: 1280, height: 900 } }), p = await c.newPage(), bad = [], picture = async name => { if (S) await p.screenshot({ path: S + name }) }
  p.on('console', m => { if (m.type() === 'error') bad.push(m.text().slice(0, 200)) }); p.on('pageerror', e => bad.push('page: ' + String(e).slice(0, 200)))
  try {
    await p.goto(base + 'ai-chat'); await p.getByText('Gemma 3 270M').first().waitFor({ timeout: 60000 }); await p.waitForTimeout(500); await picture('v3-list.png')
    const side = await p.evaluate(() => { const n = document.querySelector('.nav-scrollable'); return [n.scrollWidth, n.clientWidth] }); check('the menu is not wider than its place', side[0] <= side[1], side.join(' in '))
    const text = await p.evaluate(() => document.querySelector('.ai-chat').innerText); check('no developer words', !/PMT|RoPE|GGUF language|hundreds of MB|⚠/.test(text))
    const t = Date.now(); await p.getByText('Gemma 3 270M').first().click(); const box = p.locator('.composer textarea'); await box.waitFor({ timeout: 90000 }); console.log('      chat there after', ((Date.now() - t) / 1000).toFixed(1), 's')
    await box.fill('Write a bullet list of three colours in bold, then a python hello world in a code block.'); await box.press('Enter'); await p.locator('.msg.assistant .typing').waitFor({ timeout: 20000 }).catch(() => {}); await p.locator('.composer button.primary:not(.stop)').waitFor({ timeout: 60000 }); await p.waitForTimeout(500)
    const a = await p.locator('.msg.assistant .text').last().evaluate(e => ({ text: e.innerText, strong: e.querySelectorAll('strong').length, pre: e.querySelectorAll('pre').length })); await picture('v3-answer.png'); check('an answer', a.text.trim().length > 10, JSON.stringify(a).slice(0, 420)); check('no raw marks', !/\*\*\w|```/.test(a.text))
    await p.getByRole('button', { name: 'Switch model' }).click(); await p.getByRole('link', { name: 'Model Cache' }).first().waitFor({ timeout: 20000 }); await p.locator('.ai-chat').getByRole('link', { name: 'Model Cache' }).click(); await p.waitForTimeout(3000); check('the link leads to the cache page', p.url().startsWith(base) && p.url().endsWith('/cache'), p.url())
    await picture('v3-cache.png'); const main = () => p.evaluate(() => (document.querySelector('article, main') ?? document.body).innerText); check('the model is listed there', /gemma/i.test(await main())); 
    await p.getByRole('button', { name: /remove|delete/i }).first().click(); await p.waitForTimeout(3000); await picture('v3-removed.png'); const after = await main(); check('removed with one click', /Removed/.test(after), after.replace(/\s+/g, ' ').slice(0, 500))
  } catch (e) { failed++; console.log('STOPPED', String(e).slice(0, 400)); await picture('v3-stopped.png') }
  check('no errors in the console', !bad.length, [...new Set(bad)].join(' | ')); await b.close(); console.log(failed ? failed + ' FAILED' : 'ALL OK'); process.exit(failed ? 1 : 0)
})()
