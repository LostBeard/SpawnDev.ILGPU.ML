"""BrainSpawn's desktop app against Unsloth's llama-server: the same file, the same questions, both over their local address, both timed here.

    py -3.13 -X utf8 tools/llm-bench/app_against_the_bar.py <model.gguf> --app <BrainSpawn.exe> --data <folder for its data> [--read 40 256 4000] [--write 128] [--context 8192] [--rounds 6] [--warm 2] [--out results.jsonl] [--set NAME=value ...]

By turns: app, bar, bar, app, each a fresh process, never two at a time. Every question begins with its own words, so nothing of an earlier one is reused. Greedy, no thinking, no tools, no system prompt.
Timed from outside, the same way for both: until the first piece of text, and the pieces after it. Both sides' own numbers are kept beside it. Text, not token ids: each side applies the model's chat template itself, and the script says when they count
different numbers of tokens (the app counts those of the whole prompt). The two may write different answers; the speed is per token. A side that stops before half of --write is an error, not a number.
The app gets a data folder of its own and the model's folder as the user's own models, and is asked to end by itself (--quit). Only processes started here are ended. The card must be free: look at the board first.
"""
import argparse, http.client, json, os, random, re, statistics, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from against_the_bar import SERVER, ask, bar_version, free_port, with_cuda

WORDS = 'river mill village stone winter garden letter harbour bridge lantern orchard forest captain market window silver morning road teacher music cloud engine copper island painter summer valley horse paper kitchen'.split()


def question(read, rng):
    """About `read` tokens with the template: common words are a token each in every vocabulary here."""
    head, tail = f'{rng.choice(WORDS).capitalize()} {rng.choice(WORDS)} {rng.choice(WORDS)}:', 'Write a long story with these words.'
    return ' '.join([head] + [rng.choice(WORDS) for _ in range(max(0, read - 24))]) + '. ' + tail


def stream(port, path, body):
    """The pieces of text with their times, the last message, and when the request went out."""
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=300); pieces, last = [], {}
    data = json.dumps(body).encode(); start = time.perf_counter(); c.request('POST', path, data, {'Content-Type': 'application/json'}); answer = c.getresponse()
    if answer.status != 200: raise SystemExit(f'{path}: {answer.status} {answer.read()[:600]}')
    for line in answer:
        now = time.perf_counter() - start; line = line.strip().removeprefix(b'data: ')
        if not line or line == b'[DONE]': continue
        m = json.loads(line)
        if 'error' in m: raise SystemExit(f'{path}: {m["error"]}')
        said = (m.get('message') or {}).get('content') or ''.join((x.get('delta') or {}).get('content') or (x.get('delta') or {}).get('reasoning_content') or '' for x in m.get('choices') or [])
        if said: pieces.append((now, said))
        if m.get('done') or m.get('timings'): last = m
    c.close()
    return pieces, last


def row(pieces, last, a):
    if 'timings' in last: t = last['timings']; n, read, own = t['predicted_n'], t['prompt_n'] + t.get('cache_n', 0), (t['prompt_per_second'], t['predicted_per_second'])
    else: n, read, own = last['eval_count'], last['prompt_eval_count'], (last['prompt_eval_count'] / max(1, last['prompt_eval_duration']) * 1e9, last['eval_count'] / max(1, last['eval_duration']) * 1e9)
    if n < a.write // 2 or len(pieces) < 4: raise SystemExit(f'only {n} tokens in {len(pieces)} pieces: too few to measure')
    return {'first_ms': pieces[0][0] * 1000, 'writes': (n - 1) / (pieces[-1][0] - pieces[0][0]), 'read': read, 'wrote': n, 'pieces': len(pieces), 'own_reads': own[0], 'own_writes': own[1]}


def wait(ready, process, what, limit=120):
    until = time.time() + limit
    while time.time() < until:
        if process.poll() is not None: raise SystemExit(f'{what} ended with {process.returncode}')
        try:
            if (got := ready()): return got
        except OSError: pass
        time.sleep(0.3)
    raise SystemExit(f'{what} is not ready after {limit} s')


def rounds(a, read, seed, one):
    rng = random.Random(seed * 7919 + read)
    return [one(question(read, rng)) for _ in range(a.warm + a.rounds)][a.warm:]


def bar(a, seed):
    port = free_port(); log = open(a.out + f'.server-{seed}.log', 'w', encoding='utf-8')
    command = [a.server, '-m', a.model, '-ngl', '99', '-c', str(a.context), '-np', '1', '--spec-type', 'none', '--jinja', '--host', '127.0.0.1', '--port', str(port)]
    p = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    try:
        wait(lambda: ask(port, '/health', timeout=2).get('status') == 'ok', p, 'llama-server')
        def one(text): return row(*stream(port, '/v1/chat/completions', {'messages': [{'role': 'user', 'content': text}], 'stream': True, 'temperature': 0, 'max_tokens': a.write, 'timings_per_token': False, 'chat_template_kwargs': {'enable_thinking': False}}), a)
        return {read: rounds(a, read, seed, one) for read in a.read}
    finally: p.terminate(); p.wait(30); log.close()


def app(a, seed):
    port = free_port(); os.makedirs(a.data, exist_ok=True); settings = os.path.join(a.data, 'settings.json')
    with open(settings, 'w', encoding='utf-8') as f: json.dump({'api': True, 'apiPort': port, 'longestChat': a.context, 'ownFolder': os.path.dirname(os.path.abspath(a.model)), 'otherModels': False, 'autoUpdate': False, 'closeToTray': True}, f)
    env = dict(os.environ, BRAINSPAWN_DATA=os.path.abspath(a.data), BRAINSPAWN_DEVICE='cuda', **dict(s.split('=', 1) for s in a.set))
    p = subprocess.Popen([a.app, '--tray'], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        stem = re.sub(r'[^a-z0-9]', '', os.path.splitext(os.path.basename(a.model))[0].lower())
        def models(): return [m['name'] for m in ask(port, '/api/tags', timeout=5).get('models', [])]
        names = wait(models, p, 'the app'); found = [n for n in names if stem in re.sub(r'[^a-z0-9]', '', n.lower())] or (names if len(names) == 1 else [])
        if len(found) != 1: raise SystemExit(f'which one is {os.path.basename(a.model)}? the app has {names}')
        def one(text): return row(*stream(port, '/api/chat', {'model': found[0], 'messages': [{'role': 'user', 'content': text}], 'stream': True, 'think': False, 'options': {'temperature': 0, 'num_predict': a.write}}), a)
        return {read: rounds(a, read, seed, one) for read in a.read}
    finally:
        subprocess.run([a.app, '--quit'], env=env, timeout=60)
        try: p.wait(30)
        except subprocess.TimeoutExpired: print('the app did not end by itself; ending the process started here', flush=True); p.terminate(); p.wait(30)


def main():
    p = argparse.ArgumentParser(); p.add_argument('model'); p.add_argument('--app', required=True); p.add_argument('--data', required=True); p.add_argument('--server', default=SERVER); p.add_argument('--read', type=int, nargs='+', default=[40, 256, 4000])
    p.add_argument('--write', type=int, default=128); p.add_argument('--context', type=int, default=8192); p.add_argument('--rounds', type=int, default=6); p.add_argument('--warm', type=int, default=2)
    p.add_argument('--out', default='_scratch/app_against_the_bar.jsonl'); p.add_argument('--set', nargs='*', default=[]); a = p.parse_args()
    for path in (a.model, a.app, a.server):
        if not os.path.isfile(path): raise SystemExit(f'not there: {path}')
    a.out = os.path.abspath(a.out); os.makedirs(os.path.dirname(a.out), exist_ok=True); print('the bar computes on ' + with_cuda(a.server), flush=True)
    turns = {'app': [], 'bar': []}
    for seed, (name, side) in enumerate([('app', app), ('bar', bar), ('bar', bar), ('app', app)], 1): turns[name].append(side(a, seed)); print(f'{name} done', flush=True)
    name = os.path.basename(os.path.dirname(os.path.abspath(a.model))) + '/' + os.path.basename(a.model)
    for read in a.read:
        M = lambda side, key, rows=None: statistics.median(r[key] for t in turns[side] for r in t[read]); E = lambda side, key: [round(statistics.median(r[key] for r in t[read]), 1) for t in turns[side]]
        print(f"{name}, {M('app', 'read'):.0f} / {M('bar', 'read'):.0f} tokens read, {M('app', 'wrote'):.0f} / {M('bar', 'wrote'):.0f} written, app / bar:\n"
              f"   first word {M('app', 'first_ms'):.1f} / {M('bar', 'first_ms'):.1f} ms ({100 * M('bar', 'first_ms') / M('app', 'first_ms'):.0f} % of its speed; turns {E('app', 'first_ms')} / {E('bar', 'first_ms')})\n"
              f"   writing {M('app', 'writes'):.1f} / {M('bar', 'writes'):.1f} tokens/s ({100 * M('app', 'writes') / M('bar', 'writes'):.0f} %; turns {E('app', 'writes')} / {E('bar', 'writes')})\n"
              f"   by their own count: reading {M('app', 'own_reads'):,.0f} / {M('bar', 'own_reads'):,.0f}, writing {M('app', 'own_writes'):.1f} / {M('bar', 'own_writes'):.1f}", flush=True)
        with open(a.out, 'a', encoding='utf-8') as f: f.write(json.dumps({'time': time.strftime('%Y-%m-%d %H:%M'), 'model': name, 'app': a.app, 'bar': bar_version(a.server), 'asked': read, 'write': a.write, 'context': a.context, 'set': a.set, 'rows': {s: [t[read] for t in turns[s]] for s in turns}}) + '\n')


if __name__ == '__main__': main()
