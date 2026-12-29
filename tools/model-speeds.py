"""How fast the popular models are on this PC, recorded for every release (AGENTS.md Rule 12; TJ, 2026-12-28: "that is how we know when we are making things worse or better").

    py -3.13 tools/model-speeds.py <SpawnDev.ILGPU.ML.DemoConsole.exe> [--only qwen35] [--device CUDA] [--commit <sha>] [--dry]

Runs the console program's GGUFSPEED for each model of the set below whose file is here, one after the other and nothing beside them, and appends one record a model: tokens a second read and written, seconds of the load, seconds to the
first word behind a prompt of 512 tokens. Each is printed beside the last record of the same model and device; exit code 1 when one is over 10 % worse. A model of the set whose file is missing is named, never left out in silence.
"""
import argparse, datetime, json, os, re, subprocess, sys

LOG = 'D:/users/tj/Projects/_TestStats/SpawnDev.ILGPU.ML.jsonl'; SMALL = 'D:/users/tj/Projects/_models/'
SET = [      # name, file, devices
    ('qwen35-9b', 'F:/_tuvok_popular/qwen35-9b/model.gguf', ['CUDA']),
    ('mistral-7b-v0.3-q4km', 'F:/_tuvok_popular/mistral-7b/model.gguf', ['CUDA']),
    ('gemma3-4b', 'F:/_tuvok_popular/gemma3-4b/model.gguf', ['CUDA', 'OPENCL']),
    ('gemma4-e2b', 'F:/_gemma4e/E2B/E2B.gguf', ['CUDA', 'OPENCL', 'VELOCITY']),
    ('gemma4-12b-ud-q4kxl', 'F:/_gemma4_12b/gemma-4-12b-it-UD-Q4_K_XL.gguf', ['CUDA']),
    ('dory2-4b-q4km', 'F:/_tuvok_dory/Dory2.0-4B-Q4_K_M.gguf', ['CUDA', 'VELOCITY']),
    ('inkling2-mini-ud-q2kxl', 'F:/_tuvok_inkling/Inkling-2-Mini-UD-Q2_K_XL.gguf', ['CUDA']),
    ('qwen25-05b-q4km', SMALL + 'qwen2.5-0.5b-instruct-q4_K_M.gguf', ['CUDA', 'OPENCL', 'VELOCITY']),
    ('qwen25-05b-q8', SMALL + 'qwen2.5-0.5b-instruct-q8_0.gguf', ['VELOCITY']),
]
a = argparse.ArgumentParser(); a.add_argument('exe'); a.add_argument('--only'); a.add_argument('--device'); a.add_argument('--commit'); a.add_argument('--dry', action='store_true'); o = a.parse_args()
old = {}
for line in open(LOG, encoding='utf-8'):
    try: r = json.loads(line)
    except ValueError: continue
    if str(r.get('config', '')).startswith('model-speed '): old[r['config']] = r
commit = o.commit or subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip(); worse = 0
for name, path, devices in SET:
    if o.only and o.only not in name: continue
    if not os.path.exists(path): print(f'MISSING {name}: {path}'); worse += 1; continue
    for device in devices:
        if o.device and o.device.upper() != device: continue
        prompt, new = (128, 24) if device == 'VELOCITY' else (512, 128); config = f'model-speed {name} {device} prompt={prompt} new={new}'
        p = subprocess.run([o.exe, 'GGUFSPEED', path, device, f'prompt={prompt}', f'new={new}', 'rounds=4'], capture_output=True, text=True, encoding='utf-8', errors='replace')
        speeds, load = re.search(r'MEDIAN reads ([\d.]+) tok/s, writes ([\d.]+) tok/s', p.stdout), re.search(r'loaded in ([\d.]+) s', p.stdout)
        if p.returncode or not speeds or not load: print(f'FAILED {config}: exit {p.returncode}\n{(p.stdout + p.stderr)[-600:]}'); worse += 1; continue
        reads, writes, loads = float(speeds[1]), float(speeds[2]), float(load[1]); engine = re.search(r'\), (\w+), loaded', p.stdout)
        r = {'kind': 'bench', 'when': datetime.datetime.now().isoformat(timespec='seconds'), 'repo': 'SpawnDev.ILGPU.ML', 'config': config, 'commit': commit, 'machine': 'Yoda, Ryzen 5 7500F' + ('' if device == 'VELOCITY' else ', RTX 4070'), 'name': 'tokens written a second (median of 3)', 'value': writes,
             'unit': 'tok/s', 'reads_tok_s': reads, 'load_s': loads, 'first_word_s': round(prompt / reads, 3), 'engine': engine[1] if engine else ''}
        if not o.dry:
            with open(LOG, 'a', encoding='utf-8', newline='\n') as f: f.write(json.dumps(r) + '\n')
        text = f'{config}: writes {writes:.1f}, reads {reads:.0f} tok/s, load {loads:.1f} s'
        if b := old.get(config):
            w, q = writes / b['value'] - 1, reads / b['reads_tok_s'] - 1; slow = min(w, q) < -.10; worse += slow
            text += f"  | {b['commit']} of {b['when'][:10]}: {100 * w:+.0f} % writing, {100 * q:+.0f} % reading, load {b['load_s']} s" + ('  <== SLOWER' if slow else '')
        print(text, flush=True)
sys.exit(1 if worse else 0)
