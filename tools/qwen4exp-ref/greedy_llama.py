"""Greedy continuations from llama.cpp with each token's log-probability and its lead over the runner-up: what a full-model run
is compared with (teacher-forced: feed these tokens, compare the top token wherever the lead is clear; llama.cpp quantizes
activations, so a small lead may flip).  python greedy_llama.py --gguf <model.gguf> --server <llama-server.exe> --out greedy.json [--n 50]
"""
import argparse, json, subprocess, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('--gguf', required=True); ap.add_argument('--server', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--n', type=int, default=50); ap.add_argument('--port', type=int, default=8095); ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--text', help='a text file: its first --text-tokens tokens are one more case, "long"'); ap.add_argument('--text-tokens', type=int, default=2500)
a = ap.parse_args()
CASES = [
    ('plain', {'raw': 'The capital of France is'}),
    ('code', {'raw': 'def is_prime(n):\n    """Return True if n is a prime number."""\n'}),
    ('chat, no thinking', {'messages': [{'role': 'user', 'content': 'Name the planets of the solar system in order, one per line.'}], 'chat_template_kwargs': {'enable_thinking': False}}),
    ('chat, thinking', {'messages': [{'role': 'user', 'content': '¿Cuánto es 17 por 23?'}]}),
]
if a.text: CASES.append(('long', {'raw': open(a.text, encoding='utf-8').read(), 'cut': a.text_tokens}))
log = open(a.out + '.server.log', 'w')
p = subprocess.Popen([a.server, '-m', a.gguf, '--port', str(a.port), '--device', 'none', '-ngl', '0', '-c', str(1024 + (a.text_tokens if a.text else 0)), '-np', '1', '-t', str(a.threads), '--flash-attn', 'off',
                      '--spec-type', 'none', '--no-mmproj-auto', '--no-warmup', '--jinja'], stdout=subprocess.DEVNULL, stderr=log)
def post(path, body, timeout=900):
    q = urllib.request.Request(f'http://127.0.0.1:{a.port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(q, timeout=timeout))
try:
    t0 = time.time()
    while True:
        if p.poll() is not None: raise SystemExit('llama-server exited, see ' + a.out + '.server.log')
        try: urllib.request.urlopen(f'http://127.0.0.1:{a.port}/health', timeout=2); break
        except OSError: time.sleep(1)
    print(f'loaded in {time.time() - t0:.0f} s', flush=True)
    out = []
    for name, c in CASES:
        prompt = c.get('raw') or post('/apply-template', c)['prompt']
        ids = post('/tokenize', {'content': prompt, 'add_special': False, 'parse_special': True})['tokens'][:c.get('cut')]
        t = time.time()
        r = post('/completion', {'prompt': ids, 'n_predict': a.n, 'temperature': 0, 'n_probs': 5, 'cache_prompt': False, 'return_tokens': True})
        pr = r['completion_probabilities']
        # The server drops the probabilities of some tokens (a piece that is not valid UTF-8 by itself): match by id, and cut at the first token without.
        n = 0
        while n < min(len(pr), len(r['tokens'])) and pr[n]['id'] == r['tokens'][n]: n += 1
        if n < len(r['tokens']): print(f'{name}: probabilities end or skip at token {n} of {len(r["tokens"])}, cut there', flush=True)
        pr, r['tokens'] = pr[:n], r['tokens'][:n]
        out.append({'name': name, 'prompt': ids, 'tokens': r['tokens'], 'logprob': [round(x['logprob'], 5) for x in pr],
                    'top5': [[[y['id'], round(y['logprob'], 5)] for y in x['top_logprobs']] for x in pr], 'text': r['content']})
        json.dump(out, open(a.out, 'w'))
        lead = [x['top_logprobs'][0]['logprob'] - x['top_logprobs'][1]['logprob'] for x in pr]
        print(f'{name}: {len(ids)} + {len(r["tokens"])} tokens in {time.time() - t:.0f} s, smallest lead {min(lead):.2f}, {sum(l < 0.5 for l in lead)} below 0.5: {r["content"][:160]!r}', flush=True)
finally:
    p.kill(); p.wait()
