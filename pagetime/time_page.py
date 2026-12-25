"""time_page.py PUBLISHED_WWWROOT NAME : /text-gen on Wasm, two generations of 100 tokens in one visit; prints the page's own time and when the text grew"""
import asyncio, functools, http.server, os, sys, threading, time
from playwright.async_api import async_playwright
root, name = os.path.abspath(sys.argv[1]), sys.argv[2]
class H(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.wasm': 'application/wasm', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.dat': 'application/octet-stream'}
    def end_headers(self):
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin'); self.send_header('Cross-Origin-Embedder-Policy', 'credentialless'); super().end_headers()
    def do_GET(self):
        p = self.translate_path(self.path)
        if not os.path.exists(p) and '.' not in os.path.basename(p): self.path = '/index.html'
        super().do_GET()
    def log_message(self, *a): pass
threading.Thread(target=http.server.ThreadingHTTPServer(('127.0.0.1', 8123), functools.partial(H, directory=root)).serve_forever, daemon=True).start()
async def main():
    async with async_playwright() as p:
        c = await p.chromium.launch_persistent_context('prof', channel='chrome', headless=False, args=['--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows'])
        page = c.pages[0]; page.on('console', lambda m: print('   console', m.text[:200]) if m.type == 'error' else None)
        await page.goto('http://localhost:8123/text-gen'); await page.wait_for_selector('.textgen-textarea', timeout=180000)
        print(name, 'isolated', await page.evaluate('crossOriginIsolated'), 'threads', await page.evaluate('navigator.hardwareConcurrency'), 'backends', await page.evaluate("[...document.querySelectorAll('.bs-select option')].map(o => o.value + (o.disabled ? ' (off)' : ''))"), flush=True)
        await page.select_option('.bs-select', 'Wasm'); await asyncio.sleep(1)
        print(name, 'backend', await page.evaluate("document.querySelector('.bs-select').value"), flush=True)
        for run in (1, 2):
            await page.evaluate("() => { const e=document.querySelector('.textgen-textarea'); e.value='Once upon a time'; e.dispatchEvent(new Event('change',{bubbles:true})) }")
            await page.wait_for_function("() => { const b=document.querySelector('button.run-btn'); return b && !b.disabled }", timeout=120000)
            before = await page.evaluate("(document.querySelector('.output-stats')||{}).innerText||''")
            await page.click('button.run-btn'); t0 = time.time(); grew = []; last = -1
            while time.time() - t0 < 1500:
                await asyncio.sleep(0.5)
                n, s, e, busy = await page.evaluate("() => [((document.querySelector('.output-generated')||{}).textContent||'').length, (document.querySelector('.output-stats')||{}).innerText||'', (document.querySelector('.model-needed')||{}).textContent||'', document.querySelector('button.run-btn').disabled]")
                if n != last: grew.append((round(time.time() - t0, 1), n)); last = n
                if e: print('ERROR', e[:300]); break
                if s and not busy and time.time() - t0 > 3 and s != before: break
            print(f'RESULT {name} run {run}: {s} | text grew {len(grew)} times: {grew[:4]} ... {grew[-3:]}', flush=True)
            print('   ', (await page.evaluate("(document.querySelector('.output-text')||{}).innerText||''"))[:160].replace('\n', ' '), flush=True)
        await c.close()
asyncio.run(main())
