"""Ours against the bar (Unsloth's llama-server), one model, one session, the same settings on both sides.

    py -3.13 -X utf8 tools/llm-bench/against_the_bar.py <model.gguf> --ours <DemoConsole.exe> [--read 256 4000] [--write 128] [--context 8192] [--rounds 8] [--warm 3] [--out results.jsonl]

By turns for each length: ours, the bar, the bar, ours, each a fresh process, never two at a time. Prompts are made-up tokens (ids 1,000 to 20,000, new ones every round, nothing reused), greedy, the end of the text ignored, no drafts, 16-bit K/V.
A side's number is the median of its rounds after the warm-up rounds, over both of its turns; the spread between the two turns is printed, because a difference smaller than that says nothing.
What each side calls reading: ours, prompt / time to the first token; llama-server, its own prompt_per_second (without its HTTP part, so in its favour, by less than 1 ms).
The card must be free: look at the board first. The script stops only the processes it started.
"""
import argparse, json, os, random, re, socket, statistics, subprocess, sys, time, urllib.request

SERVER = os.path.expanduser('~/.unsloth/llama.cpp/build/bin/Release/llama-server.exe')


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def ask(port, path, body=None, timeout=120):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data, {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        return json.load(answer)


def with_cuda(server):
    """The CUDA runtime that Unsloth's app gives its server (torch's), on the PATH; and no measurement without a card: llama-server says nothing when it does not find the runtime and computes on the processor (RTX 2060, 2026-12-30: 39 tokens a second read)."""
    runtime = os.path.expanduser('~/.unsloth/studio/unsloth_studio/Lib/site-packages/torch/lib')
    if os.path.isdir(runtime): os.environ['PATH'] = runtime + os.pathsep + os.environ['PATH']
    said = subprocess.run([server, '--list-devices'], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=120); devices = re.findall(r'(?m)^\s+((?:CUDA|Vulkan)\d+:.*)$', said.stdout + said.stderr)
    if not devices: raise SystemExit('the bar finds no graphics card here:\n' + (said.stdout + said.stderr)[-600:])
    return devices[0].strip()


def bar_version(server):
    said = subprocess.run([server, '--version'], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60); found = re.search(r'version: *([^\n]+)', said.stdout + said.stderr)
    if not found: raise SystemExit('the bar does not say its version')      # a number without it cannot be compared later
    return found[1].strip()


def the_bar(a, read, seed):
    port = free_port()
    command = [a.server, '-m', a.model, '-ngl', '99', '-c', str(a.context), '-np', '1', '-ctk', 'f16', '-ctv', 'f16', '--spec-type', 'none', '--host', '127.0.0.1', '--port', str(port)]
    if a.dry:
        print('  ' + ' '.join(command)); return [], ''
    log_path = a.out + f'.server-{read}-{seed}.log'
    with open(log_path, 'w', encoding='utf-8') as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            until = time.time() + 120
            while True:
                if server.poll() is not None: raise SystemExit(f'llama-server ended with {server.returncode}: see {log_path}')
                try:
                    if ask(port, '/health', timeout=2).get('status') == 'ok': break
                except OSError: pass
                if time.time() > until: raise SystemExit(f'llama-server is not ready after 120 s: see {log_path}')
                time.sleep(0.3)
            rng = random.Random(seed); rows = []
            for i in range(a.warm + a.rounds):
                # never 'ignore_eos': llama.cpp then takes each token about 0.15 ms slower (Qwen3.5 0.8B: 504 instead of 545 tokens a second, 2027-01-02), and until that day the writing in these tables flattered us by it. An answer that ends early is asked again with other tokens
                for attempt in range(30):
                    ids = [rng.randrange(1000, 20000) for _ in range(read + i * 7 % a.vary)]
                    t = ask(port, '/completion', {'prompt': ids, 'n_predict': a.write, 'temperature': 0, 'cache_prompt': False})['timings']
                    if t['prompt_n'] < len(ids): raise SystemExit(f'not what was asked for: {t}')
                    if t['predicted_n'] == a.write: break
                else: raise SystemExit(f'30 answers in a row ended before {a.write} tokens: {t}')
                rows.append((t['prompt_per_second'], t['predicted_per_second']))
        finally:
            server.terminate(); server.wait(30)
    text = open(log_path, encoding='utf-8', errors='replace').read()
    layers = re.search(r'offloaded (\d+)/(\d+) layers', text)
    if layers and layers[1] != layers[2]: raise SystemExit(f'only {layers[0]}: not a comparison, see {log_path}')
    return rows[a.warm:], bar_version(a.server)


def ours(a, read, seed):
    command = [a.ours, 'GGUFSPEED', a.model, 'CUDA', f'prompt={read}', f'new={a.write}', f'rounds={a.warm + a.rounds}', f'context={a.context}', f'seed={seed * 1000}', f'vary={a.vary}'] + a.extra
    if a.dry:
        print('  ' + ' '.join(command)); return [], ''
    run = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=600)
    rows = [(float(r), float(w)) for r, w in re.findall(r'^round \d+: reads ([\d.]+) tok/s, writes ([\d.]+) tok/s', run.stdout, re.M)]
    if run.returncode or len(rows) != a.warm + a.rounds: raise SystemExit(f'ours ended with {run.returncode}, {len(rows)} rounds:\n{run.stdout[-1500:]}\n{run.stderr[-1500:]}')
    return rows[a.warm:], next((line for line in run.stdout.splitlines() if line.startswith('#')), '')


def main():
    p = argparse.ArgumentParser(); p.add_argument('model'); p.add_argument('--ours', required=True); p.add_argument('--server', default=SERVER); p.add_argument('--read', type=int, nargs='+', default=[256, 4000])
    p.add_argument('--write', type=int, default=128); p.add_argument('--context', type=int, default=8192); p.add_argument('--rounds', type=int, default=8); p.add_argument('--warm', type=int, default=3)
    p.add_argument('--vary', type=int, default=1, help='another length each round, as in a chat: this many, from --read on (the same for both); 1: always the same')
    p.add_argument('--out', default='_scratch/against_the_bar.jsonl'); p.add_argument('--extra', nargs='*', default=[]); p.add_argument('--dry', action='store_true', help='print the commands, start nothing'); a = p.parse_args()
    for path in (a.model, a.ours, a.server):
        if not os.path.isfile(path): raise SystemExit(f'not there: {path}')
    if not a.dry: print('the bar computes on ' + with_cuda(a.server), flush=True); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for read in a.read:
        if read + a.vary + a.write + 8 > a.context: raise SystemExit(f'{read} + {a.write} tokens do not fit into {a.context}')
        turns = {'ours': [], 'bar': []}; about = {}
        for seed, (name, side) in enumerate([('ours', ours), ('bar', the_bar), ('bar', the_bar), ('ours', ours)], 1):
            rows, about[name] = side(a, read, seed); turns[name].append(rows)
        if a.dry: continue
        result = {'time': time.strftime('%Y-%m-%d %H:%M'), 'model': os.path.basename(os.path.dirname(a.model)) + '/' + os.path.basename(a.model), 'exe': a.ours, 'read': read, 'vary': a.vary, 'write': a.write, 'context': a.context, 'about': about}
        for i, what in enumerate(('reading', 'writing')):
            each = {name: [statistics.median(r[i] for r in rows) for rows in t] for name, t in turns.items()}
            both = {name: statistics.median(r[i] for rows in t for r in rows) for name, t in turns.items()}
            result[what] = {'ours': both['ours'], 'bar': both['bar'], 'share': both['ours'] / both['bar'], 'turns': each}
            print(f"{result['model']} {read} / {a.write}, {what}: {both['ours']:,.1f} / {both['bar']:,.1f} = {100 * both['ours'] / both['bar']:.0f} %   (turns: ours {each['ours'][0]:,.1f}, {each['ours'][1]:,.1f}; bar {each['bar'][0]:,.1f}, {each['bar'][1]:,.1f})", flush=True)
        with open(a.out, 'a', encoding='utf-8') as f: f.write(json.dumps(result) + '\n')
    if not a.dry: print('ours: ' + about['ours'] + '\nbar: ' + about['bar'])


if __name__ == '__main__':
    main()
