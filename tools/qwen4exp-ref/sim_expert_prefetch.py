"""Can the experts of the NEXT block be loaded while this block computes? (Plans/qwen4exp-expert-residency-2026-12-21.md, step 4)

usage: py -3.13 sim_expert_prefetch.py TRACE.npy [TRACE2.npy ..] [--next NEXT.npy] [--only KIND:MOST:LEAST ..] [--slots 2925] [--warm 1000] [--us 230] [--block-us 850] [--moe-us 110]
The defaults for an upload and a block's experts are what expert_miss_bench.cs gives on an RTX 2060 (2026-12-22: 173 us a block with its router, 403 with one expert missing).
TRACE.npy: int array [T, L, k], as for sim_expert_cache.py; several run one after the other, and the last one is scored. The cache is the engine's: one pool, decayed frequency with a half-life of 32 tokens.

When block l's routing is known, a predictor scores the experts of block l + 1; the best ones that are not on the device (at most N) are uploaded on a second stream while
the device computes. What it knows are earlier tokens only (counts are updated after each token):
  across    how often an expert of block l + 1 ran together with the ones block l just picked
  before    how often it ran one token after the ones block l + 1 picked at the token before
  both      the sum of the two log ratios
  oracle    the experts block l + 1 will pick (the bound)
  router    (--next, for the last trace) router l + 1 applied to block l's input, [T, L - 1, E] logits: the best D experts by it, the ones not on the device in that order
Printed for each: misses a token that still wait for their upload, uploads that were not used, the part of the predicted ones that were right, and the device's idle time a token:
  serial    every miss stops the device for its upload (today)
  overlap   the experts that are there run first, the missing ones are uploaded meanwhile: only what is longer than their work is idle
  parts     as overlap, but the down matrices of all experts still run in one launch (the sum over the experts keeps its order, so its bits): gate and up of the experts
            that are there, then of the missing ones once those two matrices have arrived, then down once the last one has (--gate-up: their share of bytes and work)
A prefetch that does not fit in the time between two routings (--block-us) delays the block that needs it by the rest.
"""
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('trace', nargs='+'); ap.add_argument('--next'); ap.add_argument('--slots', type=int, default=2925); ap.add_argument('--warm', type=int, default=None)
ap.add_argument('--us', type=float, default=230.0, help='one upload'); ap.add_argument('--block-us', type=float, default=850.0, help='from one routing to the next')
ap.add_argument('--moe-us', type=float, default=110.0, help='the MoE of a block, all experts'); ap.add_argument('--half', type=float, default=32.0)
ap.add_argument('--gate-up', type=float, default=2 / 3)
ap.add_argument('--quick', action='store_true', help='only the run without a predictor')
ap.add_argument('--only', nargs='+', metavar='KIND:MOST:LEAST', help='only these runs, for example router:3:12 none:0:0 (several processes side by side)')
a = ap.parse_args()
files = [np.load(f).astype(np.int64) for f in a.trace]; trace = np.concatenate(files); T, L, k = trace.shape; E = int(trace.max()) + 1
warm = a.warm if a.warm is not None else T // 2 if len(files) == 1 else T - len(files[-1])
ahead = np.load(a.next).astype(np.float32) if a.next else None
print(f'{T} tokens, {L} blocks, top {k} of {E}; {a.slots} slots; scored on the last {T - warm} tokens; an upload {a.us:.0f} us, {a.block_us:.0f} us between routings')


def run(kind, most, least):
    prio = np.full(L * E, -np.inf); there = np.zeros(L * E, bool); held = 0
    across = np.zeros((L, E, E), np.float32); before = np.zeros((L, E, E), np.float32); seen = np.zeros((L, E), np.float32)
    waits = wasted = right = asked = 0; serial = overlap = parts = 0.0; fetched = {}; blocks = np.zeros(k + 1, int)
    def touch(ids, t):
        x = t / a.half; old = prio[ids]
        prio[ids] = np.where(np.isinf(old), x, np.maximum(old, x) + np.log2(1 + 2.0 ** -np.abs(np.where(np.isinf(old), x, old) - x)))
    def admit(ids, keep):
        nonlocal held
        for i in ids:
            if held >= a.slots:
                p = np.where(there, prio, np.inf); p[keep] = np.inf
                there[int(p.argmin())] = False; held -= 1
            there[i] = True; held += 1
    for t in range(T):
        score = t >= warm; busy = 0.0
        for l in range(L):
            ids = l * E + trace[t, l]
            late = fetched.pop(l, None)                                            # what was loaded ahead for this block
            spill = 0.0
            if late is not None:
                hit = np.isin(late, ids)
                if score: asked += len(late); right += int(hit.sum()); wasted += int((~hit).sum())
                spill = max(0.0, busy + len(late) * a.us - a.block_us)             # the block before uploaded its own misses first
            missing = ids[~there[ids]]; busy = len(missing) * a.us
            if score:
                waits += len(missing); up = len(missing) * a.us + spill
                serial += up; overlap += max(0.0, up - a.moe_us * (k - len(missing)) / k)
                m = len(missing); g = a.gate_up; blocks[m] += 1
                at = max(a.moe_us * g * (k - m) / k, spill + m * a.us * g) + a.moe_us * g * m / k          # gate + up done, of all experts
                parts += max(at, up) - a.moe_us * g
            touch(ids, t); admit(missing, ids)
            if most and l + 1 < L:
                n = l + 1; base = n * E
                if kind == 'oracle': want = trace[t, n]; want = want[~there[base + want]][:most]
                elif kind == 'router': want = np.argsort(-ahead[t - warm, l])[:int(least)] if score else trace[t, n][:0]; want = want[~there[base + want]][:most]
                else:
                    f = (seen[n] + 0.5) / (t + 1.0); s = np.zeros(E)
                    if kind in ('across', 'both'): s += np.log((across[l][trace[t, l]] + 4 * f) / (seen[l][trace[t, l]][:, None] + 4) / f).mean(0)
                    if kind in ('before', 'both') and t: s += np.log((before[n][trace[t - 1, n]] + 4 * f) / (seen[n][trace[t - 1, n]][:, None] + 4) / f).mean(0)
                    p = np.log(f) + s * (k / 2.0); p[there[base:base + E]] = -np.inf   # the picks are not independent: half their number as weight
                    want = np.argsort(-p)[:most]; want = want[p[want] > np.log(least)]
                if len(want):
                    fetched[n] = base + want
                    keep = np.concatenate([ids, base + want]); prio[base + want] = np.maximum(prio[base + want], t / a.half - 1.0); admit(base + want, keep)
        for l in range(L):
            seen[l][trace[t, l]] += 1
            if l + 1 < L: across[l][np.ix_(trace[t, l], trace[t, l + 1])] += 1
            if t: before[l][np.ix_(trace[t - 1, l], trace[t, l])] += 1
    n = T - warm
    print(f'{kind:>7} {most} from {least:4.2f}: {waits / n:5.1f} misses wait, {wasted / n:5.1f} uploads unused, {100.0 * right / max(1, asked):3.0f} % right; idle a token: serial {serial / n / 1000:5.2f} ms, overlap {overlap / n / 1000:5.2f} ms, parts {parts / n / 1000:5.2f} ms')
    if kind == 'none': print('         blocks a token by their number of misses: ' + ', '.join(f'{m}: {c / n:.1f}' for m, c in enumerate(blocks) if c))


if a.only:
    for x in a.only: kind, most, least = x.split(':'); run(kind, int(most), float(least))
    raise SystemExit
run('none', 0, 0.0)
if a.quick: raise SystemExit
for kind in ('across', 'before', 'both'):
    for most, least in ((2, 0.3), (3, 0.15), (3, 0.05)): run(kind, most, least)
for most in (1, 2, 3, 4): run('oracle', most, 0.0)
if ahead is not None:
    for most, depth in ((1, 8), (2, 8), (3, 8), (2, 12), (3, 12), (3, 16), (4, 16)): run('router', most, depth)
