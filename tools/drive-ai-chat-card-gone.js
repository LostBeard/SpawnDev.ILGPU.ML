// AI Chat when the browser takes the graphics card away without a word, as Safari does when its graphics process is ended: calls fail and there is no adapter any more. Played in Chrome. Does the page say so, and does the conversation go on after a reload?
//   node tools/drive-ai-chat-card-gone.js <address with / at the end>
const { chromium } = require('L:/Projects/SpawnGen/tools/studio-browser-test/node_modules/playwright-core'), base = process.argv[2], wait = ms => new Promise(r => setTimeout(r, ms))
let failed = 0; const check = (what, ok, more = '') => { if (!ok) failed++; console.log(`${ok ? 'ok   ' : 'FAIL '} ${what} ${String(more).slice(0, 260)}`) }
;(async () => {
  const b = await chromium.launch({ channel: 'chrome', headless: false, args: ['--window-position=-2400,0'] }), p = await b.newPage(); let loads = 0; p.on('load', () => loads++)
  const box = p.locator('.composer textarea'), text = () => p.evaluate(() => document.querySelector('.ai-chat').innerText.replace(/\s+/g, ' ')), answers = n => p.waitForFunction(n => !document.querySelector('.typing') && document.querySelectorAll('.msg.assistant .text').length >= n, n, { timeout: 60000 })
  const take = () => p.evaluate(() => { GPU.prototype.requestAdapter = async () => null; GPUBuffer.prototype.mapAsync = async () => { throw new DOMException('map async was not successful', 'OperationError') } })
  await p.goto(base + 'ai-chat'); await p.getByText('Qwen2.5 0.5B').first().click(); await box.waitFor({ timeout: 90000 }); await wait(3000); await box.fill('Name three colours.'); await box.press('Enter'); await answers(1)
  await take(); await box.fill('And one more?'); await box.press('Enter'); await p.locator('.lost').waitFor({ timeout: 15000 }).catch(() => {}); let t = await text()
  check('it says that the card is gone', /took the graphics card away/.test(t) && /Your conversation is still here/.test(t), t.slice(-200)); check('nothing is being written', !await p.locator('.typing').count()); const before = loads
  await p.locator('.lost button').click(); await wait(1500); await box.waitFor({ timeout: 90000 }); await wait(1500); t = await text(); check('the page was loaded anew', loads > before); check('the conversation is there', /Name three colours/.test(t)); const typed = await box.inputValue(); check('the question without an answer is in the box', typed === 'And one more?', typed)
  await box.press('Enter'); await answers(2); check('it answers', true, (await text()).slice(-150)); check('nothing is kept for the next visit', await p.evaluate(() => sessionStorage.getItem('ai-chat-again')) === null); await b.close(); console.log(failed ? failed + ' FAILED' : 'ALL OK'); process.exit(failed ? 1 : 0)
})().catch(e => { console.log('STOPPED', String(e).slice(0, 400)); process.exit(1) })
