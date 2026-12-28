"""llama.cpp's greedy answers about drawn pictures (llama-server on the CPU), what GGUFPICTURE compares with. Draws the pictures, asks, writes <out>/pictures.json and one .ppm a picture.
Usage: python picture_llama.py --gguf <model> --mmproj <mmproj> --server <llama-server.exe> --out <folder> [--n 48]
"""
import argparse, base64, io, json, os, re, subprocess, time, urllib.request
from PIL import Image, ImageDraw, ImageFont
from qwen4_vision_ref import test_picture
ap = argparse.ArgumentParser(); [ap.add_argument(x, required=True) for x in ('--gguf', '--mmproj', '--server', '--out')]; ap.add_argument('--n', type=int, default=48); ap.add_argument('--canvas'); ap.add_argument('--port', type=int, default=8096); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); font = lambda s: ImageFont.load_default(size=s)
def note():
    p = Image.new('RGB', (384, 192), (252, 250, 240)); d = ImageDraw.Draw(p); d.text((20, 14), 'Shopping list', (20, 20, 90), font(34)); d.text((28, 66), '- 6 eggs', (0, 0, 0), font(28)); d.text((28, 104), '- 2 lemons', (0, 0, 0), font(28)); return p
def bars():
    p = Image.new('RGB', (288, 256), 'white'); d = ImageDraw.Draw(p)
    for i, (n, h, c) in enumerate((('A', 60, (200, 60, 50)), ('B', 170, (60, 130, 200)), ('C', 110, (240, 170, 40)))): d.rectangle((35 + 85 * i, 220 - h, 90 + 85 * i, 220), c); d.text((54 + 85 * i, 224), n, (0, 0, 0), font(24))
    d.line((20, 220, 290, 220), (0, 0, 0), 3); return p
pictures = {'shapes': Image.fromarray(test_picture(320, 256)), 'note': note(), 'bars': bars()}         # sides that are multiples of 32 and enough pixels for both: nobody resizes them
if a.canvas:         # a size that no program changes: each picture twice as large in the middle of it
    W, Hh = map(int, a.canvas.split('x'))
    def on(p): c = Image.new('RGB', (W, Hh), p.getpixel((p.width - 1, 0))); q = p.resize((2 * p.width, 2 * p.height), Image.NEAREST); c.paste(q, ((W - q.width) // 2, (Hh - q.height) // 2)); return c
    pictures = {n: on(p) for n, p in pictures.items()}
cases = [('shapes', ['shapes'], 'Describe the shapes in this picture and their colors in one sentence.'), ('note', ['note'], 'What does the note say? Answer with its text only.'),
         ('bars', ['bars'], 'Which bar is the tallest, and which is the shortest?'), ('two', ['bars', 'shapes'], 'What is in the first picture, and what is in the second? One short sentence each.'),
         ('no picture', [], 'A red circle is on the left of a white picture and a blue square is on the right. Below both there is a long green bar. Someone who cannot see the picture asks you what is in it, and they would like to know the shapes and '
          'their colors. They also ask which of the shapes is the largest, but nothing is known about their sizes. Answer them in one sentence.')]        # as long as the others: how far two programs are apart without any picture
for n, p in pictures.items(): p.save(os.path.join(a.out, n + '.ppm'))
png = {}
for n, p in pictures.items(): b = io.BytesIO(); p.save(b, 'PNG'); png[n] = base64.b64encode(b.getvalue()).decode()
log = open(os.path.join(a.out, 'server.log'), 'w')
p = subprocess.Popen([a.server, '-m', a.gguf, '--mmproj', a.mmproj, '--port', str(a.port), '--device', 'none', '-ngl', '0', '--no-mmproj-offload', '-c', '4096', '-np', '1', '-t', '4', '--spec-type', 'none', '--no-warmup', '--jinja'], stdout=subprocess.DEVNULL, stderr=log)
def post(path, body): return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{a.port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=900))
try:
    t0 = time.time()
    while True:
        if p.poll() is not None: raise SystemExit('llama-server exited, see server.log')
        try: urllib.request.urlopen(f'http://127.0.0.1:{a.port}/health', timeout=2); break
        except OSError: time.sleep(1)
    # a rendered template has a marker made for that request, /completion takes the server's own
    marker = json.load(urllib.request.urlopen(f'http://127.0.0.1:{a.port}/props', timeout=9))['media_marker']; print(f'loaded in {time.time() - t0:.0f} s', flush=True); out = []
    for name, shown, question in cases:
        content = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + png[n]}} for n in shown] + [{'type': 'text', 'text': question}]
        prompt = post('/apply-template', {'messages': [{'role': 'user', 'content': content}], 'chat_template_kwargs': {'enable_thinking': False}})['prompt']; prompt = re.sub(r'<__media_\w+__>', marker, prompt); assert prompt.count(marker) == len(shown), prompt; t = time.time()
        r = post('/completion', {'prompt': {'prompt_string': prompt, 'multimodal_data': [png[n] for n in shown]} if shown else prompt, 'n_predict': a.n, 'temperature': 0, 'n_probs': 100, 'cache_prompt': False, 'return_tokens': True}); pr = r['completion_probabilities']
        lead = [round(x['top_logprobs'][0]['logprob'] - x['top_logprobs'][1]['logprob'], 3) for x in pr]
        out.append({'name': name, 'pictures': shown, 'question': question, 'template': prompt, 'prompt_tokens': r['tokens_evaluated'], 'tokens': r['tokens'], 'ids': [x['id'] for x in pr], 'lead': lead, 'first': {y['id']: round(y['logprob'], 5) for y in pr[0]['top_logprobs']}, 'text': r['content']}); json.dump(out, open(os.path.join(a.out, 'pictures.json'), 'w'), indent=1)
        print(f"{name}: {r['tokens_evaluated']} + {len(r['tokens'])} tokens in {time.time() - t:.0f} s, smallest lead {min(lead)}: {r['content']!r}", flush=True)
finally: p.kill(); p.wait()
