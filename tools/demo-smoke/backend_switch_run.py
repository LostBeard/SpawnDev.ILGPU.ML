"""Every demo page with a Backend dropdown, as a visitor without (and with) WebGPU meets it.

2026-12-16 (TJ, Windows 11 without a GPU): pages stopped at "No WebGPU device available", and on 14 pages the dropdown changed its label while the model kept
running on the old backend. This drives each page: run its sample on the starting backend, then pick every other backend and run again. A step passes when the
page shows a result, shows no error, and the device the page CREATED ("[Demo] running on X" in the console) is the one the dropdown says.

    python backend_switch_run.py --url http://localhost:8099 --profile F:/_ml_backend_profile [--no-webgpu] [--pages depth,pose] [--backends WebGL,Wasm]

--no-webgpu makes navigator.gpu.requestAdapter() answer null, what Chrome does on a machine without a usable GPU. The page must then start on WebGL and say so.
"""
import argparse, asyncio, json, os, subprocess, sys, time, urllib.request
import websockets
from demo_page_run import CHROME, Cdp

NO_GPU = "if (navigator.gpu) GPU.prototype.requestAdapter = async () => null;"
SAMPLE = "button.sample-btn:not([disabled])"
# per page: how to run it
PAGES = {"classify": "sample", "depth": "sample", "detect": "sample", "pose": "sample", "remove-bg": "sample", "super-res": "sample", "style": "sample", "face": "sample",
         "clip": "sample", "sentiment": "text", "embeddings": "text", "snake": "snake", "whisper": "audio", "tts": "speak", "train": "train",
         "text-gen": "gen", "depth-voxel": "webcam", "detect:cam": "webcam", "face:cam": "webcam", "pose:cam": "webcam", "style:cam": "webcam"}
INFER = "((document.querySelector('.timer-ms') || {}).textContent || '').trim()"   # the toolbar's time of the last run

DRAW = r"""(async () => {
  const sleep = ms => new Promise(r => setTimeout(r, ms)), n = document.querySelectorAll('.class-select-btn').length;
  for (let c = 0; c < n; c++) {
    document.querySelectorAll('.class-select-btn')[c].click(); await sleep(150);
    for (let k = 0; k < 6; k++) {
      const cv = document.querySelector('canvas.draw-surface'), r = cv.getBoundingClientRect();
      const at = t => c % 2 ? [60 + 25 * k + t * 20, 50 + t * 180] : [140 + 70 * Math.cos(t * 6.28 + k), 140 + 70 * Math.sin(t * 6.28 + k)];
      const ev = (type, p) => { for (const E of [PointerEvent, MouseEvent]) cv.dispatchEvent(new E((E === PointerEvent ? 'pointer' : 'mouse') + type,
        { bubbles: true, clientX: r.left + p[0], clientY: r.top + p[1], button: 0, buttons: 1, pointerId: 1 })); };
      ev('down', at(0)); for (let i = 1; i <= 20; i++) ev('move', at(i / 20)); ev('up', at(1)); await sleep(60);
      const b = [...document.querySelectorAll('.canvas-btn')].find(b => !b.classList.contains('canvas-btn-clear')); if (b && !b.disabled) b.click(); await sleep(120);
    }
  }
  return n;
})()"""

async def wait(cdp, expr, seconds):
    end = time.time() + seconds
    while time.time() < end:
        if await cdp.eval(expr): return True
        await asyncio.sleep(0.5)
    return False

def created(cdp):
    hits = [c for c in cdp.console if c.startswith("[Demo] running on ")]
    return hits[-1].split("running on ")[1].split(" ")[0] if hits else None

async def run_once(cdp, kind, limit):
    """Runs the page's own action once. Returns (ok, what the page shows). Done = the toolbar shows a NEW time (the last run's may still be there)."""
    before = await cdp.eval(INFER)
    if kind == "sample":
        clear = "(() => { const b = [...document.querySelectorAll('button')].find(b => /try another|clear|reset|new image/i.test(b.textContent)); if (b) b.click(); return 1; })()"
        if not await cdp.eval(f"!!document.querySelector({json.dumps(SAMPLE)})"): await cdp.eval(clear)
        if not await wait(cdp, f"!!document.querySelector({json.dumps(SAMPLE)})", 15): return False, "no sample button"
        await cdp.eval(f"(document.querySelector({json.dumps(SAMPLE)}).click(), 1)")
    elif kind == "text":       # an example text first (it fills the box), then the page's own run button
        await cdp.eval("(() => { const b = document.querySelector('.sample-chip'); if (b) b.click(); "
                       "[...document.querySelectorAll('.sim-input')].forEach((e, i) => { e.value = ['The cat sat on the mat', 'A kitten was sitting on a rug'][i]; "
                       "e.dispatchEvent(new Event('change', { bubbles: true })); }); return 1; })()")
        await asyncio.sleep(0.7)
        if not await wait(cdp, "!!document.querySelector('.run-btn:not([disabled])')", 10): return False, "its run button is disabled"
        await cdp.eval("(document.querySelector('.run-btn:not([disabled])').click(), 1)")
    elif kind == "gen":        # a dozen tokens of the page's own prompt
        await cdp.eval("(() => { const t = document.querySelector('.textgen-textarea'); t.value = 'The capital of France is'; t.dispatchEvent(new Event('change', { bubbles: true })); const n = document.querySelector('.setting-input'); n.value = 12; n.dispatchEvent(new Event('change', { bubbles: true })); return 1; })()")
        await asyncio.sleep(0.3)
        if not await wait(cdp, "!!document.querySelector('.run-btn:not([disabled])')", 10): return False, "Generate is disabled"
        await cdp.eval("(document.querySelector('.run-btn:not([disabled])').click(), 1)")
    elif kind == "webcam":     # Chrome's fake camera (the launch flags): start it once, then one frame by hand
        if not await cdp.eval("!!document.querySelector('.webcam-container')"):    # the page opens on its picture mode
            await cdp.eval("(() => { const b = [...document.querySelectorAll('button')].find(b => /webcam|camera|live/i.test(b.textContent)); if (b) b.click(); return 1; })()"); await asyncio.sleep(0.7)
        if await cdp.eval("!!document.querySelector('.webcam-start-btn')"): await cdp.eval("(document.querySelector('.webcam-start-btn').click(), 1)")
        await wait(cdp, "!!document.querySelector('.webcam-capture-btn') || !!document.querySelector('.webcam-stop-btn')", 20); await asyncio.sleep(1.5)
        if not await cdp.eval("!!(document.querySelector('.webcam-video') || {}).videoWidth"): return False, "no picture from the camera: " + (await cdp.eval("((document.querySelector('.webcam-error') || {}).textContent || '')"))
        await cdp.eval("((document.querySelector('.webcam-capture-btn') || { click() {} }).click(), 1)")
    elif kind == "audio":      # the site's own test clip, as /whisper's upload
        await cdp.eval("(async () => { const r = await fetch('test-audio/librispeech-1089_1089-134686-0003.wav'); const f = new File([await r.blob()], 'clip.wav', { type: 'audio/wav' }); "
                       "const dt = new DataTransfer(); dt.items.add(f); const i = document.querySelector('input.file-input'); i.files = dt.files; i.dispatchEvent(new Event('change', { bubbles: true })); return 1; })()")
    elif kind == "speak":
        if not await wait(cdp, "!!document.querySelector('.tts-actions .speak-btn:not([disabled])')", 10): return False, "Speak is disabled"
        await cdp.eval("(document.querySelector('.tts-actions .speak-btn:not([disabled])').click(), 1)")
    elif kind == "train":      # a few strokes per class, different ones, then Train
        await cdp.eval(DRAW)
        if not await wait(cdp, "!!document.querySelector('.train-actions .run-btn:not([disabled])')", 20): return False, "Train is disabled after the drawings"
        await cdp.eval("(document.querySelector('.train-actions .run-btn').click(), 1)")
    elif kind == "snake":
        unavailable = "((document.querySelector('.demo-backend-error') || {}).textContent || '').trim()"
        await asyncio.sleep(1.5)
        if await cdp.eval(unavailable): return False, "page error: " + await cdp.eval(unavailable)
        if not await wait(cdp, "/ready|cached/i.test((document.querySelector('.snake-status') || {}).textContent || '')", 60): return False, "not ready"
        await cdp.eval("(() => { const b = [...document.querySelectorAll('.ctrl-row button')].find(b => /train/i.test(b.textContent)); if (b) b.click(); return 1; })()")
    err = "((document.querySelector('.demo-backend-error, .error-banner, .tts-error, .train-error') || {}).textContent || '').trim()"
    busy = "!!document.querySelector('.bs-select:disabled')"
    if kind == "train": done = "!!document.querySelector('.train-stats') && !document.querySelector('.bs-select:disabled')"
    elif kind == "snake": done = "/Head ready/.test((document.querySelector('.snake-status') || {}).textContent || '')"
    else: done = f"!{busy} && parseFloat({INFER}) > 0 && {INFER} !== {json.dumps(before)}"
    await asyncio.sleep(1.5)
    end = time.time() + limit
    while time.time() < end:
        e = await cdp.eval(err)
        if e: return False, "page error: " + e[:260]
        if await cdp.eval(done): return True, (await cdp.eval(INFER)) + " ms"
        await asyncio.sleep(0.5)
    return False, f"nothing after {limit} s: " + (await cdp.eval("(document.querySelector('.demo-content') || document.body).innerText.slice(0, 160)")).replace("\n", " | ")

async def main(a):
    rows, bad = [], 0
    try: urllib.request.urlopen(a.url, timeout=10).read(1)
    except Exception as ex: sys.exit(f"{a.url} does not answer ({ex}): no browser opened")
    chrome = subprocess.Popen([CHROME, f"--user-data-dir={a.profile}", f"--remote-debugging-port={a.port}", "--remote-allow-origins=*", "--no-first-run", "--no-default-browser-check",
        "--window-size=1300,1100", "--disable-background-timer-throttling", "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", *(["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] if a.software_webgl else []), "about:blank"])
    print("chrome pid", chrome.pid, flush=True)
    try:
        for _ in range(60):
            try: target = next(t for t in json.load(urllib.request.urlopen(f"http://127.0.0.1:{a.port}/json", timeout=2)) if t["type"] == "page"); break
            except Exception: await asyncio.sleep(0.5)
        async with websockets.connect(target["webSocketDebuggerUrl"], max_size=None) as ws:
            cdp = Cdp(ws); await cdp.call("Runtime.enable"); await cdp.call("Page.enable")
            if a.no_webgpu: await cdp.call("Page.addScriptToEvaluateOnNewDocument", source=NO_GPU)
            for page in (a.pages.split(",") if a.pages else PAGES):
                kind = PAGES[page]
                cdp.console.clear()
                await cdp.call("Page.navigate", url=f"{a.url}/{page.split(':')[0]}")
                if not await wait(cdp, "!!document.querySelector('.bs-select')", 90): rows.append((page, "-", "FAIL", "page did not load")); bad += 1; continue
                await asyncio.sleep(2)
                options = await cdp.eval("[...document.querySelectorAll('.bs-select option')].map(o => o.value)")
                start = await cdp.eval("document.querySelector('.bs-select').value")
                plan = [None] + [b for b in (a.backends.split(",") if a.backends else options) if b in options]
                for pick in plan:
                    if pick is not None:
                        now = await cdp.eval("document.querySelector('.bs-select').value")
                        if pick == now: continue
                        await wait(cdp, "!document.querySelector('.bs-select').disabled", 60)
                        await cdp.eval(f"(() => {{ const s = document.querySelector('.bs-select'); s.value = {json.dumps(pick)}; s.dispatchEvent(new Event('change', {{ bubbles: true }})); return 1; }})()")
                        await asyncio.sleep(1)
                        await wait(cdp, "!document.querySelector('.bs-select').disabled", a.seconds)
                    t0 = time.time(); ok, info = await run_once(cdp, kind, a.seconds)
                    shown = await cdp.eval("document.querySelector('.bs-select').value"); made = created(cdp)
                    notice = await cdp.eval("((document.querySelector('.demo-backend-notice') || {}).textContent || '').trim()")
                    gone = a.no_webgpu and pick == "WebGPU"
                    if gone: good = not ok and "isn't available" in info            # picking what is not there must say so
                    else:
                        good = ok and shown == made and (pick is None or shown == pick)
                        if pick is None and a.no_webgpu: good = good and shown != "WebGPU" and "isn't available" in notice
                    bad += not good
                    rows.append((page, pick or f"start ({start})", "ok" if good else "FAIL", f"shows {shown}, created {made}, {time.time() - t0:.0f} s, {info}" + (f" | notice: {notice}" if notice else "")))
                    print(f"{rows[-1][2]:4}  {page:11} {rows[-1][1]:16} {rows[-1][3]}", flush=True)
                    if a.shots and (not good or pick is None or kind == "webcam"):
                        shot = await cdp.call("Page.captureScreenshot", format="png")
                        import base64; open(os.path.join(a.shots, f"{page.replace(':', '-')}-{pick or 'start'}.png"), "wb").write(base64.b64decode(shot["data"]))
            try: await cdp.call("Browser.close")
            except Exception: pass
    finally:
        try: chrome.wait(timeout=15)
        except Exception: chrome.kill()
    print(f"{len(rows)} steps, {bad} failed"); print("RESULT:", "PASS" if not bad else "FAIL")
    return 1 if bad else 0

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(); p.add_argument("--url", required=True); p.add_argument("--profile", required=True); p.add_argument("--port", type=int, default=9391)
    p.add_argument("--no-webgpu", action="store_true"); p.add_argument("--software-webgl", action="store_true", help="Chrome emulates WebGL on the CPU, as on a machine without a usable GPU"); p.add_argument("--pages", default=""); p.add_argument("--backends", default=""); p.add_argument("--seconds", type=float, default=90); p.add_argument("--shots", default="")
    sys.exit(asyncio.run(main(p.parse_args())))
