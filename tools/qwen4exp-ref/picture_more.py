"""More pictures and questions for test-models/qwen35-pictures.expected.json, with llama.cpp's own answers (llama-server, CPU) from the weights written out as float. Chosen on 2027-01-01 before any of our numbers were known; all of them stay.
Usage: python picture_more.py --gguf <F32 model> --mmproj <mmproj-F16> --server <llama-server.exe> --expected <expected.json> --out <new expected.json> [--n 24]
"""
import argparse, base64, io, json, math, os, re, subprocess, time, urllib.request, zlib
from PIL import Image, ImageDraw, ImageFont
ap = argparse.ArgumentParser(); [ap.add_argument(x, required=True) for x in ('--gguf', '--mmproj', '--server', '--expected', '--out')]; ap.add_argument('--n', type=int, default=24); ap.add_argument('--port', type=int, default=8097); a = ap.parse_args()
font = lambda s: ImageFont.load_default(size=s)
def new(w, h, c): p = Image.new('RGB', (w, h), c); return p, ImageDraw.Draw(p)
def clock():
    p, d = new(256, 256, (235, 240, 245)); d.ellipse((24, 24, 232, 232), (255, 255, 255), (20, 20, 20), 6)
    for i in range(1, 13): t = i * math.pi / 6; x, y = 128 + 82 * math.sin(t), 128 - 82 * math.cos(t); d.text((x, y), str(i), (0, 0, 0), font(20), anchor='mm')
    d.line((128, 128, 128, 66), (0, 0, 0), 5); d.line((128, 128, 176, 128), (0, 0, 0), 9); return p
def sign():
    p, d = new(320, 256, (150, 195, 235)); o = [(160 + 108 * math.cos(math.pi / 8 + i * math.pi / 4), 128 + 108 * math.sin(math.pi / 8 + i * math.pi / 4)) for i in range(8)]; d.polygon(o, (200, 20, 30)); d.text((160, 128), 'STOP', (255, 255, 255), font(64), anchor='mm'); return p
def table():
    p, d = new(384, 256, (255, 255, 255))
    for i, (n, c) in enumerate((('Item', 'Price'), ('Bread', '3.20'), ('Milk', '1.15'), ('Apples', '4.80'))):
        y = 20 + 54 * i; d.rectangle((20, y, 364, y + 54), (225, 232, 245) if i == 0 else None, (60, 60, 60), 2); d.text((36, y + 10), n, (0, 0, 0), font(28)); d.text((230, y + 10), c, (0, 0, 0), font(28))
    d.line((210, 20, 210, 236), (60, 60, 60), 2); return p
def smile():
    p, d = new(256, 256, (245, 245, 250)); d.ellipse((28, 28, 228, 228), (255, 215, 60), (90, 70, 0), 4); d.ellipse((84, 88, 108, 118), (40, 30, 0)); d.ellipse((148, 88, 172, 118), (40, 30, 0)); d.arc((74, 84, 182, 192), 20, 160, (90, 30, 0), 7); return p
def board():
    p, d = new(256, 256, (240, 217, 181)); [d.rectangle((32 * x, 32 * y, 32 * x + 31, 32 * y + 31), (120, 75, 45)) for x in range(8) for y in range(8) if (x + y) % 2]; return p
def house():
    p, d = new(320, 256, (165, 210, 245)); d.rectangle((0, 200, 320, 256), (95, 170, 80)); d.rectangle((90, 120, 220, 215), (235, 205, 160)); d.polygon([(75, 122), (155, 60), (235, 122)], (165, 55, 45)); d.rectangle((140, 160, 170, 215), (100, 60, 30)); d.rectangle((102, 140, 128, 166), (200, 230, 250), (60, 60, 60), 2); d.rectangle((182, 140, 208, 166), (200, 230, 250), (60, 60, 60), 2); d.ellipse((258, 18, 302, 62), (255, 225, 70)); return p
def total():
    p, d = new(320, 224, (30, 70, 50)); d.text((160, 112), '12 + 7 = ?', (245, 245, 235), font(52), anchor='mm'); return p
def dots():
    p, d = new(288, 256, (255, 255, 255)); [d.ellipse((x - 20, y - 20, x + 20, y + 20), (40, 160, 70)) for x, y in ((60, 60), (150, 50), (230, 90), (90, 160), (190, 170))]; return p
more = {'clock': clock(), 'sign': sign(), 'table': table(), 'smile': smile(), 'board': board(), 'house': house(), 'sum': total(), 'dots': dots()}        # sides in multiples of 32 and at least 65,536 pixels: nobody resizes them (smaller ones are enlarged by the original and by us, not by llama.cpp)
assert all(p.width % 32 == p.height % 32 == 0 and p.width * p.height >= 65536 for p in more.values())
cases = [('clock', ['clock'], 'What time does the clock show?'), ('clock use', ['clock'], 'What is this object used for? Answer in one sentence.'), ('sign', ['sign'], 'What word is on the sign?'), ('sign look', ['sign'], 'What color is the sign, and what shape does it have?'),
         ('table', ['table'], 'How much does the milk cost?'), ('table all', ['table'], 'List all the items in the table with their prices.'), ('smile', ['smile'], 'How does the face in this picture look, happy or sad?'), ('board', ['board'], 'What game could this board be for?'),
         ('house', ['house'], 'Describe this picture for a child in one sentence.'), ('sun', ['house'], 'Where in the picture is the sun?'), ('sum', ['sum'], 'What is the answer to the sum in the picture?'), ('dots', ['dots'], 'How many dots are there, and what color are they?'),
         ('three', ['sign', 'dots', 'smile'], 'Describe each of the three pictures in a few words.'), ('neighbour', ['note'], 'Turn this shopping list into a friendly message to a neighbour.')]
e = json.load(open(a.expected, encoding='utf-8')); png = {}
for n, p in e['pictures'].items(): b = io.BytesIO(); Image.frombytes('RGB', (p['width'], p['height']), zlib.decompress(base64.b64decode(p['rgb']))).save(b, 'PNG'); png[n] = base64.b64encode(b.getvalue()).decode()
for n, p in more.items(): assert n not in png; b = io.BytesIO(); p.save(b, 'PNG'); png[n] = base64.b64encode(b.getvalue()).decode(); e['pictures'][n] = {'width': p.width, 'height': p.height, 'rgb': base64.b64encode(zlib.compress(p.tobytes(), 9)).decode()}; p.save(os.path.join(os.path.dirname(a.out), n + '.png'))
log = open(a.out + '.server.log', 'w'); p = subprocess.Popen([a.server, '-m', a.gguf, '--mmproj', a.mmproj, '--port', str(a.port), '--device', 'none', '-ngl', '0', '--no-mmproj-offload', '-c', '2048', '-np', '1', '-t', '4', '--spec-type', 'none', '--no-warmup', '--jinja'], stdout=subprocess.DEVNULL, stderr=log)
def post(path, body): return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{a.port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=900))
try:
    while True:
        if p.poll() is not None: raise SystemExit('llama-server exited, see its log')
        try: urllib.request.urlopen(f'http://127.0.0.1:{a.port}/health', timeout=2); break
        except OSError: time.sleep(1)
    marker = json.load(urllib.request.urlopen(f'http://127.0.0.1:{a.port}/props', timeout=9))['media_marker']; old = {c['name']: c for c in e['cases']}
    for name, shown, question in [(c['name'], c['pictures'], c['question']) for c in old.values()] + cases:        # the old ones again: a check that this machine gives the same reference
        content = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + png[n]}} for n in shown] + [{'type': 'text', 'text': question}]
        prompt = post('/apply-template', {'messages': [{'role': 'user', 'content': content}], 'chat_template_kwargs': {'enable_thinking': False}})['prompt']; prompt = re.sub(r'<__media_\w+__>', marker, prompt); assert prompt.count(marker) == len(shown), prompt; t = time.time()
        r = post('/completion', {'prompt': {'prompt_string': prompt, 'multimodal_data': [png[n] for n in shown]} if shown else prompt, 'n_predict': a.n, 'temperature': 0, 'n_probs': 100, 'cache_prompt': False, 'return_tokens': True}); pr = r['completion_probabilities']
        first = {str(y['id']): round(y['logprob'], 5) for y in pr[0]['top_logprobs']}
        if name in old:
            w = old[name]['first']; k = [i for i in w if i in first]; n = min(len(r['tokens']), len(old[name]['tokens'])); print(f"{name}: {math.sqrt(sum((w[i] - first[i]) ** 2 for i in k) / len(k)):.5f} rms from the reference there is, over {len(k)}; the same tokens: {r['tokens'][:n] == old[name]['tokens'][:n]}", flush=True); continue
        e['cases'].append({'name': name, 'pictures': shown, 'question': question, 'prompt_tokens': r['tokens_evaluated'], 'tokens': r['tokens'], 'lead': [round(x['top_logprobs'][0]['logprob'] - x['top_logprobs'][1]['logprob'], 3) for x in pr], 'text': r['content'], 'first': first})
        print(f"{name}: {r['tokens_evaluated']} + {len(r['tokens'])} tokens in {time.time() - t:.0f} s: {r['content']!r}", flush=True)
    json.dump(e, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False)
finally: p.kill(); p.wait()
