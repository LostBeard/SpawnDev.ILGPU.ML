"""Drive a deployed demo page exactly as a visitor does (its defaults, its own buttons) in a separate Chrome profile and record what it costs.

Why this exists (2026-11-27): the live /video demo was released without being driven. TJ ran it with the defaults: it showed no download progress,
and every interrupted attempt downloaded its multi-GB file again from byte 0 while the earlier attempt's bytes stayed on disk, until his OS drive was
nearly full. No unit test runs a demo page's own default path. ML CLAUDE.md: every page with a default action of its own needs a driver before its
deploy is done; PAGES below is that list (video, generate, image-to-3d, text-gen, ai-chat, whisper, depth, snake).
After a Pages deploy run verify_pages_assets.py FIRST: Pages once served a third of _framework as 0 bytes (12-13) and a profile holding the
previous build passes regardless.

    python demo_page_run.py --profile F:/_ml_demo_profile --url https://lostbeard.github.io/SpawnDev.ILGPU.ML/generate --log run.jsonl --kill-after-gb 1

--page picks the profile (default: the URL's last path segment). The profile goes on a drive with room, NEVER the OS drive (Chrome's own profile
lives there). The script does not delete the profile folder; it empties the site's storage through the page before the run (unless --reuse) and after
it (unless --keep).

Every --interval seconds it records: the page's progress text and bar, the download bar's text, bytes requested per model file and how often a file was
started from byte 0, the storage entries, and the profile folder's real size on disk. A page's steps (click Generate; on /ai-chat pick a model, type,
send; on /image-to-3d pick the first drawn picture) run in order, each as soon as the page is ready for it.

--kill-after-gb N ends Chrome the hard way (as a crash or a closed browser does) once N GB were requested, starts it again on the same profile and
runs the page's steps again.

--stop-after-gb N and --stop-when JS use the page's own Stop button, once that much was requested and once the expression holds (q = querySelector; on
/generate "q('.gen-progress')" is: while it draws). The page must say it stopped, nothing more may be requested, and the steps, taken again, must lead
to the result.

Checks, all must hold for exit code 0:
  - the page's result is shown (a video, a picture, a 3D model, generated text, an answer);
  - with --shot, on a page with a fixed seed (/video): its first frame looks like reference/<page>.png. When the defaults change on purpose, LOOK at the
    new <shot>-result.png and store it there (208 x 120 is enough);
  - download progress was visible while bytes were arriving (the #active-downloads bar), and the page's own line said it was loading then;
  - no file is started from byte 0 twice within a session (one-byte ranges are size probes and do not count; a range may ask past the end of
    the file, so a file's requested bytes can exceed its size by up to one segment);
  - across the kill, each file's requested bytes stay within its size plus --slack-mb (the interrupted attempt's bytes are continued, not fetched again);
  - the profile never grows by more than the models' total size plus --slack-mb (plus 0.3 GB for the browser's own files).
"""
import argparse, asyncio, base64, json, os, re, shutil, subprocess, sys, time, urllib.request

import websockets

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

# Per page: the steps a visitor takes ((ready, act) JavaScript, run in order, each once its ready expression is true) and what the page shows.
# text/bar/error/info are expressions for its progress line, its bar's width, an error, a one-line summary; running = work in progress;
# done = the result is on screen; loading = the page's OWN line says a model is loading (checked while bytes arrive).
def _set_value(sel, value, event):
    return (f"(() => {{ const e = document.querySelector({json.dumps(sel)}); e.value = {json.dumps(value)}; "
            f"e.dispatchEvent(new Event({json.dumps(event)}, {{ bubbles: true }})); return 1; }})()")

def _enabled(sel):
    return f"!!document.querySelector({json.dumps(sel)}) && !document.querySelector({json.dumps(sel)}).disabled"

def _click(sel):
    return f"(document.querySelector({json.dumps(sel)}).click(), 1)"

MODEL_LOADING = "!!q('.model-progress.loading')"
PAGES = {
    "video": {
        "steps": [(_enabled("button.vid-btn"), _click("button.vid-btn"))],
        "text": "(q('.vid-progress-text') || {}).textContent || ''",
        "bar": "q('.vid-progress-fill') ? q('.vid-progress-fill').style.width : null",
        "error": "(q('.vid-error') || {}).textContent || null",
        "running": "!!q('.vid-progress')",
        "done": "!!(q('.vid-result') && q('.vid-result').style.display !== 'none' && q('#vid-player') && q('#vid-player').naturalWidth > 0)",
        "info": "(q('.vid-info-item') || {}).textContent || ''",
        "loading": "/loading/i.test((q('.vid-progress-text') || {}).textContent || '')",
        "result": "video shown",
        # frame 0 as a data URL (play() puts it in the <img>; the clip loops, so a screenshot shows any frame), and the seed of reference/video.png
        "picture": "(videoPlayer.play('vid-player', 24), q('#vid-player').src)",
        "seed": _set_value("input.vid-input[placeholder=random]", "1290412040", "change"),
    },
    "generate": {
        "steps": [(_enabled("button.gen-btn"), _click("button.gen-btn"))],
        "text": "((q('.model-progress') || {}).innerText || '') + ' | ' + ((q('.gen-progress-text') || {}).textContent || '')",
        "bar": "q('.gen-progress-fill') ? q('.gen-progress-fill').style.width : (q('.mp-fill') ? q('.mp-fill').style.width : null)",
        "error": "(q('.error-banner') || q('.demo-backend-error') || {}).textContent || null",
        "running": MODEL_LOADING + " || !!q('.gen-progress')",
        "done": "[...document.querySelectorAll('.gen-result img, img.gen-result-img')].some(i => i.naturalWidth > 0)",
        "info": "'backend ' + ((q('.bs-select') || {}).value || '?') + ', model ' + ((q('.gen-setting-select') || {}).value || '?') + ' | ' + ((q('.demo-backend-notice') || {}).textContent || 'no notice') + ' | ' + [...document.querySelectorAll('.gen-info-item')].map(e => e.textContent).join(' / ')",
        "loading": MODEL_LOADING,
        "result": "picture shown",
        "stop": _click("button.gen-stop"),
        "stopped": "/^\\s*Stopped/.test((document.querySelector('.gen-note') || {}).textContent || '') && !document.querySelector('button.gen-stop')",
    },
    # one page, two routes (Image3DPage): /text-to-3d draws pictures from the prompt first, /image-to-3d builds from a picture (the first sample)
    "text-to-3d": {
        "steps": [
            (_enabled("button.t3d-btn:not(.small)"), _click("button.t3d-btn:not(.small)")),
            # several pictures drawn (the page's default): build the first; with one picture the page goes on by itself and this step never fires
            (_enabled(".t3d-pick-item button.t3d-btn"), _click(".t3d-pick-item button.t3d-btn")),
        ],
        "optional_last_step": True,
        "text": "((q('.model-progress') || {}).innerText || '') + ' | ' + ((q('.t3d-stage.running') || {}).innerText || '')",
        "bar": "q('.mp-fill') ? q('.mp-fill').style.width : null",
        "error": "(q('.error-banner') || {}).textContent || null",
        "running": MODEL_LOADING + " || !!q('.t3d-stage.running')",
        "done": "!!(q('.t3d-result') && q('.t3d-result').style.display === 'block')",
        "info": "(q('.t3d-result-info') || {}).textContent || ''",
        "loading": MODEL_LOADING + " || /loading|download/i.test((q('.t3d-stage.running') || {}).innerText || '')",
        "result": "3D model shown",
    },
    "image-to-3d": None,      # filled below from text-to-3d: the same page, only the steps differ
    "text-gen": {
        "steps": [("!!document.querySelector('.textgen-textarea')", _set_value(".textgen-textarea", "Once upon a time, in a land far away,", "change")),
                  (_enabled("button.run-btn"), _click("button.run-btn"))],
        "text": "(q('.model-progress') || {}).innerText || ''",
        "bar": "q('.mp-fill') ? q('.mp-fill').style.width : null",
        "error": "(q('.model-needed') || {}).textContent || null",
        "running": MODEL_LOADING + " || (q('button.run-btn') ? q('button.run-btn').disabled : false)",
        "done": "((q('.output-generated') || {}).textContent || '').trim().length > 0 && !!q('button.run-btn') && !q('button.run-btn').disabled",
        "info": "(q('.output-stats') || {}).textContent || ''",
        "loading": MODEL_LOADING,
        "result": "text generated",
    },
    "ai-chat": {
        "steps": [("!!document.querySelector('li.selectable.ok, li.selectable')", "((document.querySelector('li.selectable.ok') || document.querySelector('li.selectable')).click(), 1)"),
                  ("!!document.querySelector('.composer textarea') && !document.querySelector('.composer textarea').disabled",
                   _set_value(".composer textarea", "In one sentence: what is a GPU?", "input")),
                  (_enabled(".composer button.primary:not(.stop)"), _click(".composer button.primary:not(.stop)"))],
        "text": "((q('.loading') || {}).innerText || '') + ' | ' + ((q('.model-tag') || {}).innerText || '')",
        "bar": "null",
        "error": "(q('.error') || {}).textContent || null",
        "running": "!!q('.loading') || !!q('.typing')",
        "done": "!q('.typing') && [...document.querySelectorAll('.msg.assistant .text')].some(e => e.textContent.trim().length > 0)",
        "info": "(([...document.querySelectorAll('.msg.assistant .text')].pop() || {}).textContent || '').slice(0, 160)",
        "loading": "!!q('.loading')",
        "result": "answer shown",
    },
    # Speech to text: the page's default is "Upload Audio". The deployed LibriSpeech clip is handed to the InputFile as a File (DataTransfer),
    # which loads the model on first use and transcribes. Done = the transcript names "Bertie" (the clip's speaker addresses him), so a garbled
    # transcript is a failure, not a pass. The page reports a failure as "Error: ..." in the transcript box.
    "whisper": {
        "steps": [("!!document.querySelector('input.file-input')",
                   "(async () => { const r = await fetch('test-audio/librispeech-1089_1089-134686-0003.wav'); const f = new File([await r.blob()], "
                   "'librispeech-0003.wav', { type: 'audio/wav' }); const dt = new DataTransfer(); dt.items.add(f); const i = document.querySelector("
                   "'input.file-input'); i.files = dt.files; i.dispatchEvent(new Event('change', { bubbles: true })); return 1; })()")],
        "text": "((q('.model-progress') || {}).innerText || '') + ' | ' + ((q('.transcribing-text') || {}).textContent || '')",
        "bar": "q('.mp-fill') ? q('.mp-fill').style.width : null",
        "error": "q('.demo-backend-error') ? q('.demo-backend-error').textContent : /^\\s*Error:/.test((q('.transcription-text') || {}).textContent || '') ? q('.transcription-text').textContent : null",
        "running": MODEL_LOADING + " || !!q('.transcribing')",
        "done": "!q('.transcribing') && /bertie/i.test((q('.transcription-text') || {}).textContent || '')",
        "info": "((q('.transcription-text') || {}).textContent || '').trim() + ' / ' + [...document.querySelectorAll('.transcription-stats .stat')].map(e => e.textContent).join(' ')",
        "loading": MODEL_LOADING,
        "result": "transcript shown",
    },
}

# The same clip as other recorders write it. 48 kHz, stereo, 24 bits: the page took every file for 16 kHz and 16 bits, and what it heard was noise or slow speech. And WebM (Opus): no WAV, so the browser decodes it.
WHISPER_CLIP = "const c = new OfflineAudioContext(1, 1, 48000); const s = await c.decodeAudioData(await (await fetch('test-audio/librispeech-1089_1089-134686-0003.wav')).arrayBuffer()); "
WHISPER_GIVE = "const dt = new DataTransfer(); dt.items.add(f); const i = document.querySelector('input.file-input'); i.files = dt.files; i.dispatchEvent(new Event('change', { bubbles: true })); return 1; })()"
PAGES["whisper-48k"] = dict(PAGES["whisper"], steps=[("!!document.querySelector('input.file-input')", "(async () => { " + WHISPER_CLIP +
    "const x = s.getChannelData(0), n = x.length, v = new DataView(new ArrayBuffer(44 + n * 6)); [...'RIFF    WAVEfmt '].forEach((ch, k) => v.setUint8(k, ch.charCodeAt(0))); [...'data'].forEach((ch, k) => v.setUint8(36 + k, ch.charCodeAt(0))); "
    "v.setUint32(4, 36 + n * 6, true); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 2, true); v.setUint32(24, 48000, true); v.setUint32(28, 288000, true); v.setUint16(32, 6, true); v.setUint16(34, 24, true); v.setUint32(40, n * 6, true); "
    "for (let k = 0; k < n; k++) for (let c2 = 0; c2 < 2; c2++) { const q = Math.round(x[k] * 8388607), at = 44 + k * 6 + c2 * 3; v.setUint8(at, q & 255); v.setUint8(at + 1, q >> 8 & 255); v.setUint8(at + 2, q >> 16 & 255); } "
    "const f = new File([v], 'clip-48k-24.wav', { type: 'audio/wav' }); " + WHISPER_GIVE)])
PAGES["whisper-webm"] = dict(PAGES["whisper"], steps=[("!!document.querySelector('input.file-input')", "(async () => { " + WHISPER_CLIP +
    "const live = new AudioContext({ sampleRate: 48000 }); await live.resume(); const src = live.createBufferSource(); src.buffer = s; const out = live.createMediaStreamDestination(); src.connect(out); const rec = new MediaRecorder(out.stream); const parts = []; "
    "rec.ondataavailable = e => parts.push(e.data); const over = new Promise(r => rec.onstop = r); src.onended = () => rec.stop(); rec.start(); src.start(); await over; const f = new File(parts, 'clip.webm', { type: 'audio/webm' }); " + WHISPER_GIVE)])

# /depth (12-16: TJ's DAv3 Mac bug showed on a page like it): the first sample picture, then the page's own button. Done = a depth map with a real spread
# (a broken one came out flat or NaN). Whether it LOOKS right is for a picture: --shot.
PAGES["depth"] = {
    "steps": [(_enabled("button.sample-btn"), _click("button.sample-btn")), (_enabled(".run-btn"), _click(".run-btn"))],
    "optional_last_step": True,
    "text": "((q('.model-progress') || {}).innerText || '') + ' | ' + ((q('.status-message') || {}).textContent || '')",
    "bar": "q('.mp-fill') ? q('.mp-fill').style.width : null",
    "error": "q('.demo-backend-error') ? q('.demo-backend-error').textContent : /error|failed/i.test((q('.status-message') || {}).textContent || '') ? q('.status-message').textContent : null",
    "running": MODEL_LOADING,
    "done": "parseFloat(((q('.depth-stat:nth-child(3)') || {}).textContent || '').replace(/[^0-9.]/g, '')) > 0.1",
    "info": "[...document.querySelectorAll('.depth-stat')].map(e => e.textContent).join(' / ')",
    "loading": MODEL_LOADING,
    "result": "depth map shown",
}
# /snake: train the head, which ends with an evaluation; done = the page's own "Head ready" line with a mean score above 5 (a broken policy dies at once)
PAGES["snake"] = {
    "steps": [(_enabled(".ctrl-row .run-btn:last-of-type") + " && /train/i.test(document.querySelector('.ctrl-row').textContent) && /ready|cached/i.test((document.querySelector('.snake-status') || {}).textContent || '')",
               "([...document.querySelectorAll('.ctrl-row .run-btn')].find(b => /train/i.test(b.textContent)).click(), 1)")],
    "text": "(q('.snake-status') || {}).textContent || ''",
    "bar": "null",
    "error": "q('.demo-backend-error') ? q('.demo-backend-error').textContent : /failed|no .* device/i.test((q('.snake-status') || {}).textContent || '') ? q('.snake-status').textContent : null",
    "running": "/training/i.test((q('.snake-status') || {}).textContent || '')",
    "done": "parseFloat((/Eval mean score ([0-9.]+)/.exec((q('.snake-status') || {}).textContent || '') || [0, 0])[1]) > 5",
    "info": "(q('.snake-status') || {}).textContent || ''",
    "loading": "true",
    "result": "head trained",
}

PAGES["image-to-3d"] = dict(PAGES["text-to-3d"], optional_last_step=False, steps=[
    (_enabled("button.sample-btn"), _click("button.sample-btn")),                     # the first sample picture (the crown)
    (_enabled("button.t3d-btn:not(.small)"), _click("button.t3d-btn:not(.small)")),
])

FETCH_HOOK = r"""
(() => {
  if (window.__fx) return;
  window.__fx = { t0: Date.now(), byUrl: {}, log: [] };
  const orig = window.fetch.bind(window);
  window.fetch = async function (input, init) {
    const url = typeof input === 'string' ? input : input.url;
    let range = null;
    try { const h = init && init.headers; range = h ? (h instanceof Headers ? h.get('Range') : (h.Range || h.range)) : null; } catch (e) {}
    let host = ''; try { host = new URL(url, location.href).host; } catch (e) {}
    // the folder too: SD-Turbo's text encoder, UNet and VAE are all "model.onnx", and by name alone three downloads read as one file fetched three
    // times from byte 0 (2026-12-21, /generate on Wasm: a false FAIL)
    let name = url.split('?')[0].split('/').slice(-1)[0];
    try { name = new URL(url, location.href).pathname.split('/').filter(Boolean).slice(-2).join('/'); } catch (e) {}
    const big = /\.(safetensors|onnx|gguf|bin|json)$/.test(name) && host !== location.host;
    const rec = big ? (window.__fx.byUrl[name] || (window.__fx.byUrl[name] = { n: 0, bytes: 0, starts: [], fails: 0 })) : null;
    if (rec) {
      rec.n++;
      const m = range && /bytes=(\d+)-(\d*)/.exec(range);
      if (m) {
        const s = +m[1], e = m[2] ? +m[2] : -1;
        if (e === s) return orig(input, init);                 // a one-byte range is a size probe, not a download
        if (e >= 0) rec.bytes += e - s + 1;
        if (s === 0) rec.starts.push(Math.round((Date.now() - window.__fx.t0) / 1000));
      }
    }
    try {
      const r = await orig(input, init);
      if (rec && !r.ok) { rec.fails++; window.__fx.log.push([Math.round((Date.now() - window.__fx.t0) / 1000), name, r.status, range]); }
      return r;
    } catch (e) {
      if (rec) { rec.fails++; window.__fx.log.push([Math.round((Date.now() - window.__fx.t0) / 1000), name, String(e), range]); }
      throw e;
    }
  };
})();
"""


REFERENCES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference")
SAME_PICTURE = 0.65


def likeness(picture, reference):
    """How alike two pictures are as a whole: the correlation of their colours at 26 x 15. MEASURED on /video's fox (2026-12-24, RTX 4070): 0.81 to 0.93 for other frames of the same
    clip from two runs, 0.73 to 0.81 for one seed on two versions of ILGPU, 0.55 for another seed, 0.32 to 0.38 for the clip that came out posterised (640x352) and passed as "video shown"."""
    from PIL import Image
    def small(path):
        with Image.open(path) as im: v = [float(c) for px in im.convert("RGB").resize((26, 15), Image.BOX).getdata() for c in px]
        for ch in range(3):
            mean = sum(v[ch::3]) / len(v[ch::3]); v[ch::3] = [c - mean for c in v[ch::3]]
        return v
    a, b = small(picture), small(reference)
    norm = (sum(x * x for x in a) * sum(y * y for y in b)) ** 0.5
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


def status_js(page):
    return r"""
(async () => {
  const files = [];
  async function walk(dir, path, depth) {
    for await (const [name, h] of dir.entries()) {
      if (h.kind === 'directory') { if (depth < 3) await walk(h, path + name + '/', depth + 1); continue; }
      try {
        const f = await h.getFile();
        if (name.endsWith('.meta')) {
          const t = await f.text(); const g = k => (new RegExp('^' + k + '=(.*)$', 'm').exec(t) || [])[1];
          files.push({ name: path + name, total: +g('total'), received: +g('received'), complete: g('complete') === '1' });
        } else files.push({ name: path + name, size: f.size });
      } catch (e) { files.push({ name: path + name, error: String(e) }); }
    }
  }
  try { await walk(await navigator.storage.getDirectory(), '', 0); } catch (e) { files.push({ error: String(e) }); }
  const q = s => document.querySelector(s);
  return JSON.stringify({
    fx: window.__fx ? window.__fx.byUrl : null, fxlog: window.__fx ? window.__fx.log.slice(-10) : null,
    text: %(text)s, bar: %(bar)s,
    downloads: (q('#active-downloads') || {}).innerText || '',
    building: (q('#gpu-build') || {}).innerText || '',
    error: %(error)s, running: %(running)s, done: %(done)s, loading: %(loading)s, info: %(info)s, files });
})()
""" % page


CLEAR = r"""
(async () => {
  const root = await navigator.storage.getDirectory();
  const names = []; for await (const n of root.keys()) names.push(n);
  let failed = 0;
  for (const n of names) { try { await root.removeEntry(n, { recursive: true }); } catch (e) { failed++; } }
  return names.length + ' entries removed, ' + failed + ' failed';
})()
"""


def folder_bytes(path):
    total = 0
    for root, _, names in os.walk(path):
        for n in names:
            try: total += os.path.getsize(os.path.join(root, n))
            except OSError: pass
    return total


class Cdp:
    def __init__(self, ws): self.ws, self.id, self.console = ws, 0, []

    async def call(self, method, **params):
        self.id += 1; mid = self.id
        await self.ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == mid:
                if "error" in msg: raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})
            if msg.get("method") == "Runtime.consoleAPICalled":
                self.console.append(" ".join(str(a.get("value", a.get("description", ""))) for a in msg["params"]["args"])[:600])
            elif msg.get("method") == "Runtime.exceptionThrown":
                self.console.append("EXCEPTION " + json.dumps(msg["params"]["exceptionDetails"])[:800])

    async def eval(self, expr):
        r = await self.call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True, userGesture=True)   # as a real click: without it a page that plays audio waits forever (12-16, /tts)
        if "exceptionDetails" in r: raise RuntimeError(json.dumps(r["exceptionDetails"])[:500])
        return r["result"].get("value")


REQUESTED = "Object.values(window.__fx.byUrl).reduce((a, v) => a + v.bytes, 0)"


async def stop_page(cdp, page, what, state):
    """Click the page's Stop as a visitor would. The page has to say so, and nothing more may be requested."""
    t = time.time(); await cdp.eval(page["stop"])
    while not await cdp.eval(page["stopped"]):
        if time.time() - t > 60: state["problems"].add(f"stopped at {what}: the page did not say so within 60 s"); return
        await asyncio.sleep(0.1)
    took = time.time() - t; asked = await cdp.eval(REQUESTED); await asyncio.sleep(10); more = await cdp.eval(REQUESTED) - asked
    print(f"stopped at {what}: the page said so after {took:.1f} s, {more / 1e6:.0f} MB requested in the 10 s after it", flush=True)
    if more: state["problems"].add(f"stopped at {what}: {more / 1e6:.0f} MB were requested after the page said it had stopped")


async def session(args, page, log, state, clear_first, kill_after_gb):
    """One browser session: open the page, take its steps, sample until its result, an error, the kill point or the time limit. Returns the verdict."""
    # The throttling flags: with the window covered or the display off (TJ's desk at night), Chrome holds a page's timers to one wake-up a second, then
    # one a minute; /text-gen yields per token, so it fell from 13-29 to 0.9 tokens/s and then to one token a minute (2026-11-28, 01:00). The run must
    # measure the page, not the state of the desktop.
    chrome = subprocess.Popen([CHROME, f"--user-data-dir={args.profile}", f"--remote-debugging-port={args.port}", "--remote-allow-origins=*",
                               "--no-first-run", "--no-default-browser-check", "--window-size=1300,1000",
                               "--disable-background-timer-throttling", "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows",
                               *args.chrome_arg, "about:blank"])
    print(f"session {state['session']}: chrome pid {chrome.pid}", flush=True)
    verdict, killed = "timeout", False
    steps = page["steps"]; first_ready = steps[0][0]; status = status_js(page)
    try:
        target = None
        for _ in range(60):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{args.port}/json", timeout=2))
                target = next(t for t in tabs if t["type"] == "page"); break
            except Exception: await asyncio.sleep(0.5)
        if target is None: return "Chrome's debugging port did not answer"
        async with websockets.connect(target["webSocketDebuggerUrl"], max_size=None) as ws:
            cdp = Cdp(ws)
            await cdp.call("Runtime.enable"); await cdp.call("Page.enable")
            await cdp.call("Page.addScriptToEvaluateOnNewDocument", source=FETCH_HOOK)
            if args.inject:
                with open(args.inject, encoding="utf-8") as f: await cdp.call("Page.addScriptToEvaluateOnNewDocument", source=f.read())
            await cdp.call("Page.navigate", url=args.url)
            for _ in range(240):
                await asyncio.sleep(0.5)
                if await cdp.eval(first_ready): break
            else: return "the page never became ready for its first step"
            if clear_first:
                print("storage before the run:", await cdp.eval(CLEAR), flush=True)
                await cdp.call("Page.navigate", url=args.url)
                for _ in range(240):
                    await asyncio.sleep(0.5)
                    if await cdp.eval(first_ready): break
            print("gpu:", await cdp.eval("navigator.gpu ? navigator.gpu.requestAdapter().then(a => a && a.info ? a.info.vendor + ' ' + a.info.architecture : String(a)) : 'no navigator.gpu'"), flush=True)
            if page.get("seed"): await cdp.eval(page["seed"])
            if args.setup: await cdp.eval(args.setup)
            if state["base_disk"] is None: state["base_disk"] = folder_bytes(args.profile)       # what the profile held before this run's first step
            await cdp.eval("window.__fx.t0 = Date.now(); 1")
            next_step = 0
            # the first step runs now (the page is ready for it); later ones as soon as their ready expression holds, checked every second
            await cdp.eval(steps[0][1]); next_step = 1; print("step 1 taken", flush=True)
            t0 = time.time(); last_down = 0; next_sample = t0 + args.interval
            stops = [(f"{args.stop_after_gb} GB requested", f"{REQUESTED} >= {args.stop_after_gb * 1e9}")] if args.stop_after_gb else []
            if args.stop_when: stops.append((args.stop_when, "(() => { const q = s => document.querySelector(s); return !!(" + args.stop_when + "); })()"))
            while time.time() - t0 < args.minutes * 60:
                await asyncio.sleep(1)
                if next_step < len(steps) and await cdp.eval(steps[next_step][0]):
                    await cdp.eval(steps[next_step][1]); next_step += 1; print(f"step {next_step} taken at {time.time() - t0:.0f} s", flush=True)
                if stops and next_step and await cdp.eval(stops[0][1]):
                    await stop_page(cdp, page, stops.pop(0)[0], state); next_step = 0; continue      # and the steps again
                if time.time() < next_sample: continue
                next_sample += args.interval
                st = json.loads(await cdp.eval(status))
                disk = folder_bytes(args.profile); state["peak_disk"] = max(state["peak_disk"], disk)
                st["session"] = state["session"]; st["sec"] = round(time.time() - t0); st["diskGB"] = round(disk / 1e9, 2); st["console"] = cdp.console[-8:]; cdp.console.clear()
                st["step"] = next_step
                log.write(json.dumps(st) + "\n"); log.flush()
                fx = st["fx"] or {}
                down = sum(v["bytes"] for v in fx.values())
                for k, v in fx.items():
                    state["requested"].setdefault(k, {})[state["session"]] = v["bytes"]
                    if len(v["starts"]) > 1: state["problems"].add(f"session {state['session']}: {k} was started from byte 0 {len(v['starts'])} times (at {v['starts']} s)")
                for f in st["files"]:
                    if f.get("total", 0) > 0 and f["name"].endswith(".meta"): state["totals"][f["name"].split("/")[-1][:-5]] = f["total"]
                # a sample counts when bytes arrived since the last one AND a download is still unfinished now (an incomplete cache entry): a sample
                # taken just after a download ended saw bytes arrive but rightly no bar (2026-11-27, /text-gen's 330 MB model: 2 of 6 such samples)
                in_progress = any(f["name"].endswith(".meta") and f.get("total", 0) > 0 and not f.get("complete") for f in st["files"])
                arriving = down - last_down > 4e6 and in_progress; last_down = down
                if arriving:
                    state["samples_downloading"] += 1
                    # progress is visible through the shared download bar, or through the page's own line when it carries a measured figure
                    # (/ai-chat's GGUF loader does not go through HubModelSource, so the bar stays empty; its line says "Downloading ... 92%")
                    if st["downloads"].strip() or (st["loading"] and re.search(r"\d+(\.\d+)?\s*%|\d+(\.\d+)?\s*[MG]B", st["text"] or "")): state["samples_with_bar"] += 1
                    # the page's own line must say it is loading while a file downloads (5.8.36 /video said "encoding the prompt" through the 6.4 GB
                    # umT5 download and "decoding the video" through the VAE's: opening a file waits for its whole download)
                    if st["loading"]: state["samples_saying_loading"] += 1
                print(f"{st['sec']:5d}s disk {st['diskGB']:6.2f} GB requested {down / 1e9:6.2f} GB | page: {st['bar']} '{(st['text'] or '').strip()[:60]}' | downloads: '{' / '.join(st['downloads'].split(chr(10)))[:110]}'"
                      + (f" | {st['building'].split(chr(10))[0]}" if st["building"] else ""), flush=True)
                if st["building"]: state["building"].append(st["sec"])
                if st["error"] and st["error"].strip(): verdict = "page error: " + st["error"].strip(); break
                steps_done = next_step == len(steps) or (page.get("optional_last_step") and next_step == len(steps) - 1)
                if st["done"] and not st["running"] and steps_done: verdict = f"{page['result']}: {st['info']}"; break
                if kill_after_gb and down >= kill_after_gb * 1e9:
                    chrome.kill(); killed = True; verdict = f"killed at {down / 1e9:.2f} GB requested"; break
            for what, _ in stops: state["problems"].add(f"the stop at {what} never came: the run was over before")
            if not killed:
                if args.report:
                    expr, path = args.report
                    with open(path, "w", encoding="utf-8") as f: f.write(str(await cdp.eval(expr)))
                    print("report:", path, flush=True)
                if args.shot:
                    shot = await cdp.call("Page.captureScreenshot", format="png", captureBeyondViewport=True)
                    with open(args.shot, "wb") as f: f.write(base64.b64decode(shot["data"]))
                    print("screenshot:", args.shot, flush=True)
                    if page.get("picture") and verdict.startswith(page["result"]):
                        url = await cdp.eval("(() => { const q = s => document.querySelector(s); return " + page["picture"] + "; })()")
                        state["picture"] = os.path.splitext(args.shot)[0] + "-result.png"
                        with open(state["picture"], "wb") as f: f.write(base64.b64decode(url.split(",", 1)[1]))
                        print("result picture:", state["picture"], flush=True)
                if not args.keep: print("storage after the run:", await cdp.eval(CLEAR), flush=True)
                try: await cdp.call("Browser.close")
                except Exception: pass
    except (websockets.ConnectionClosed, ConnectionError) as ex:
        if not killed: verdict = f"the browser went away: {ex}"
    finally:
        try: chrome.wait(timeout=20)
        except Exception: chrome.kill()
    return verdict


async def run(args):
    name = args.page or args.url.rstrip("/").split("/")[-1]
    if name not in PAGES: sys.exit(f"no profile for page '{name}': one of {', '.join(PAGES)} (--page)")
    page = PAGES[name]
    if (args.stop_after_gb or args.stop_when) and not page.get("stop"): sys.exit(f"the profile of '{name}' knows no Stop button")
    drive = os.path.splitdrive(os.path.abspath(args.profile))[0].upper()
    if drive == os.environ.get("SystemDrive", "C:").upper(): sys.exit("the profile must not be on the OS drive")
    free = shutil.disk_usage(drive + "\\").free
    if free < args.need_gb * 1e9: sys.exit(f"{drive} has {free / 1e9:.1f} GB free, the run needs {args.need_gb} GB")
    os.makedirs(args.profile, exist_ok=True)
    print(f"page: {name}", flush=True)
    state = {"session": 1, "base_disk": None, "peak_disk": 0, "requested": {}, "totals": {}, "problems": set(), "samples_downloading": 0, "samples_with_bar": 0,
             "samples_saying_loading": 0, "building": []}
    with open(args.log, "w", encoding="utf-8") as log:
        verdict = await session(args, page, log, state, clear_first=not args.reuse, kill_after_gb=args.kill_after_gb)
        print("SESSION 1:", verdict, flush=True)
        if verdict.startswith("killed"):
            await asyncio.sleep(5)
            state["session"] = 2
            verdict = await session(args, page, log, state, clear_first=False, kill_after_gb=0)
            print("SESSION 2:", verdict, flush=True)
    slack = args.slack_mb * 1e6
    models = sum(state["totals"].values())
    print("\nfile: size, bytes requested per session")
    for fname, per in sorted(state["requested"].items()):
        total = next((v for k, v in state["totals"].items() if k.endswith(fname.replace("/", "_"))), None)   # the cache joins the path with _
        asked = sum(per.values())
        print(f"  {fname}: {total} bytes; requested {per} = {asked}")
        if total and asked > total + slack: state["problems"].add(f"{fname}: {asked / 1e9:.2f} GB requested for a {total / 1e9:.2f} GB file (allowed: its size + {args.slack_mb} MB)")
    grew = state["peak_disk"] - (state["base_disk"] or 0)
    print(f"models: {models / 1e9:.2f} GB; the profile grew by at most {grew / 1e9:.2f} GB during the run (it held {(state['base_disk'] or 0) / 1e9:.2f} GB before)")
    if models and grew > models + slack + 0.3e9: state["problems"].add(f"the profile grew by {grew / 1e9:.2f} GB for {models / 1e9:.2f} GB of models")
    print(f"samples with bytes arriving: {state['samples_downloading']}, of which the page showed the download bar: {state['samples_with_bar']}")
    if state["samples_downloading"] and state["samples_with_bar"] < 0.8 * state["samples_downloading"]:
        state["problems"].add(f"download progress was visible in {state['samples_with_bar']} of {state['samples_downloading']} samples taken while bytes were arriving")
    print(f"samples with bytes arriving: {state['samples_downloading']}, of which the page's own line said it was loading: {state['samples_saying_loading']}")
    if state["samples_downloading"] and state["samples_saying_loading"] < 0.8 * state["samples_downloading"]:
        state["problems"].add(f"the page's line said it was loading in {state['samples_saying_loading']} of {state['samples_downloading']} samples taken while bytes were arriving")
    if state["building"]: print(f"samples in which the page said that GPU programs are being built: {len(state['building'])}, from {state['building'][0]} to {state['building'][-1]} s")
    reference = os.path.join(REFERENCES, name + ".png")
    if state.get("picture") and args.setup: print("result picture: not compared, --setup changed what the page draws")
    elif state.get("picture") and not os.path.exists(reference): print(f"result picture: LOOK at it, there is no {reference} to compare it with")
    elif state.get("picture"):
        same = likeness(state["picture"], reference)
        print(f"result picture: {same:.2f} like the reference (at least {SAME_PICTURE})")
        if same < SAME_PICTURE: state["problems"].add(f"the picture does not look like the reference ({same:.2f}, at least {SAME_PICTURE}): LOOK at {state['picture']} beside {reference}")
    print("VERDICT:", verdict)
    for p in sorted(state["problems"]): print("PROBLEM:", p)
    ok = verdict.startswith(page["result"]) and not state["problems"]
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(default_page=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # the page text has characters a Windows console code page cannot encode
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True); ap.add_argument("--url", required=True); ap.add_argument("--log", required=True)
    ap.add_argument("--page", default=default_page, help=f"the page profile: {', '.join(PAGES)} (default: the URL's last path segment)")
    ap.add_argument("--port", type=int, default=9377); ap.add_argument("--minutes", type=float, default=45); ap.add_argument("--interval", type=float, default=10)
    ap.add_argument("--need-gb", type=float, default=40, help="free space the profile's drive must have")
    ap.add_argument("--slack-mb", type=float, default=400, help="bytes allowed beyond a file's size: one part (128 MiB) plus the segments in flight, twice")
    ap.add_argument("--kill-after-gb", type=float, default=0, help="end Chrome the hard way once this many GB were requested, then run again on the same profile")
    ap.add_argument("--stop-after-gb", type=float, default=0, help="click the page's Stop once this many GB were requested, then take the steps again")
    ap.add_argument("--stop-when", default="", help="click the page's Stop once this JavaScript holds, then take the steps again")
    ap.add_argument("--shot", default="", help="write a PNG of the page at the end of the run (is the result RIGHT, not just there)")
    ap.add_argument("--inject", default="", help="a JavaScript file that runs in the page before its own scripts (a probe)")
    ap.add_argument("--report", nargs=2, metavar=("JS", "FILE"), help="write this expression's value to a file at the end of the run (what a probe found)")
    ap.add_argument("--setup", default="", help="JavaScript run before the first step (select a model, a size)")
    ap.add_argument("--chrome-arg", action="append", default=[], help="an extra Chrome flag, repeatable: --chrome-arg=--disable-gpu is a machine without a GPU "
                    "(no WebGPU, software WebGL), where a page must fall back on its own (2026-12-21, /generate)")
    ap.add_argument("--keep", action="store_true", help="leave the site's storage as the run left it"); ap.add_argument("--reuse", action="store_true", help="start from the storage as it is")
    sys.exit(asyncio.run(run(ap.parse_args())))


if __name__ == "__main__":
    main()
