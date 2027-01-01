"""Record a finished PlaywrightMultiTest run and compare the time of every test with the last run that had it (AGENTS.md Rule 12).

    py -3.13 tools/log-test-run.py <gate log> --config "<what ran>" [--note "..."] [--commit <sha>] [--dry]

Reads the run's settings from the log of tools/run-scoped-gate.cmd or run-full-gate.cmd and its tests from _mldump/playwright-<start>.json. Appends one record to
_TestStats/SpawnDev.ILGPU.ML.jsonl through log_run.py: totals, seconds a lane, failed tests, the 15 slowest. Then prints, for each lane, how the tests that an earlier
run had too compare with it, and every test that got at least 2x and 3 s slower. --dry: compares only. Exit code 1 when such a test exists or a lane is over 25 % slower.
"""
import argparse, collections, datetime, glob, json, os, re, subprocess, sys

STATS = 'D:/users/tj/Projects/_TestStats'
a = argparse.ArgumentParser(); a.add_argument('log'); a.add_argument('--config', default=''); a.add_argument('--note', default=''); a.add_argument('--commit'); a.add_argument('--dry', action='store_true'); o = a.parse_args()
if not o.dry and not o.config: sys.exit('--config is needed: records are compared with the last one of the same config')
text = open(o.log, encoding='utf-8', errors='replace').read()


def when(which):
    m = re.search(rf'(?:gate|sweep) {which} \w+ (\d+)/(\d+)/(\d+) +(\d+):(\d+):(\d+)', text)
    if not m: sys.exit(f'{o.log}: no "gate {which}" line; the run is not finished or this is no gate log')
    mo, d, y, h, mi, s = map(int, m.groups()); return datetime.datetime(y, mo, d, h, mi, s)


def tests(path): return json.load(open(path, encoding='utf-8'))['tests']        # the builds count as tests
def lane(name): return 'builds' if name.startswith('Build ') else name.split('.')[0].removesuffix('Tests')


start, end = when('start'), when('end'); files = {}
for f in glob.glob('_mldump/playwright-20*.json'): files[datetime.datetime.strptime(os.path.basename(f)[11:30], '%Y-%m-%d_%H-%M-%S')] = f
mine = [t for t in sorted(files) if start <= t <= end]
if len(mine) != 1: sys.exit(f'{len(mine)} test files between {start} and {end}: which one belongs to the run is not clear')
run = tests(files[mine[0]]); result = collections.Counter(t['result'] for t in run); lanes = collections.Counter()
for t in run: lanes[lane(t['name'])] += t['durationMs'] / 1000
said = re.search(r'Failed: +(\d+), Passed: +(\d+), Skipped: +(\d+), Total: +(\d+)', text)
if not said or int(said[4]) != len(run): sys.exit(f'the log says {said[4] if said else "nothing"} tests, the file has {len(run)}')
if not o.dry:
    git = lambda *x: subprocess.run(['git', *x], capture_output=True, text=True).stdout.strip()
    setting = lambda n: (re.search(rf'^{n}=\[(.*?)\] *$', text, re.M) or [None, ''])[1]; ilgpu = re.search(r'Include="SpawnDev\.ILGPU" Version="([^"]+)"', open('SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj', encoding='utf-8').read())
    record = {'kind': 'test', 'when': end.isoformat(), 'commit': o.commit or git('rev-parse', '--short', 'HEAD'), 'dirty': bool(git('status', '--porcelain', '-uno')), 'command': os.path.basename(o.log), 'config': o.config,
              'env': {'PMT_FILTER': setting('PMT_FILTER')[:2000], 'PMT_EXCLUDE_CATEGORIES': setting('PMT_EXCLUDE_CATEGORIES'), 'ILGPU': ilgpu[1] if ilgpu else ''}, 'machine': 'Yoda RTX 4070', 'total_seconds': int((end - start).total_seconds()),
              'phases': {'tests': int(sum(lanes.values())), **{k: int(v) for k, v in lanes.items()}}, 'passed': int(said[2]), 'failed': int(said[1]), 'skipped': int(said[3]), 'total': int(said[4]), 'failed_tests': [t['name'] for t in run if t['result'] not in ('Pass', 'Skip')],
              'slowest': [{'name': t['name'], 'seconds': round(t['durationMs'] / 1000, 1)} for t in sorted(run, key=lambda t: -t['durationMs'])[:15]], 'note': o.note}
    print(subprocess.run([sys.executable, '-X', 'utf8', f'{STATS}/log_run.py', 'SpawnDev.ILGPU.ML', '-'], input=json.dumps(record), capture_output=True, text=True, encoding='utf-8').stdout)

before = {}
for t in sorted(files):
    if t >= mine[0]: break
    try:
        for x in tests(files[t]):
            if x['result'] == 'Pass': before[x['name']] = (x['durationMs'] / 1000, t)
    except (ValueError, KeyError): pass
now, then, slower, more = collections.Counter(), collections.Counter(), [], []
for t in run:
    if t['result'] != 'Pass' or t['name'] not in before: continue
    s, (b, at) = t['durationMs'] / 1000, before[t['name']]; now[lane(t['name'])] += s; then[lane(t['name'])] += b; more.append((s - b, t['name'], b, s))
    if s > 2 * b and s - b > 3: slower.append((s - b, f"{t['name']}: {b:.1f} -> {s:.1f} s (last run {at:%m-%d %H:%M})"))
print(f'{len(run)} tests, {dict(result)}; each compared with the last earlier run it passed in:'); bad = False
for k in now: r = now[k] / max(then[k], .001); bad |= r > 1.25 and now[k] - then[k] > 10; print(f'  {k:<9} {then[k]:8.0f} -> {now[k]:8.0f} s  {100 * r - 100:+.0f} %')
if bad: print('  the most seconds more: ' + ', '.join(f'{n} {b:.1f} -> {x:.1f}' for _, n, b, x in sorted(more, reverse=True)[:12]))
print(f'{len(slower)} tests at least 2x and 3 s slower' + (':' if slower else '')); [print('  ' + x) for _, x in sorted(slower, reverse=True)[:25]]
sys.exit(1 if bad or slower else 0)
