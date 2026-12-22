"""Can the experts of the NEXT block be loaded while this block computes? (Plans/qwen4exp-expert-residency-2026-12-21.md, step 4)

usage: py -3.13 sim_expert_prefetch.py TRACE.npy [--slots 2925] [--warm 1000] [--us 267] [--block-us 850] [--moe-us 280]
TRACE.npy: int array [T, L, k], as for sim_expert_cache.py. The cache is the engine's: one pool, decayed frequency with a half-life of 32 tokens.

When block l's routing is known, a predictor scores the experts of block l + 1; the best ones that are not on the device (at most N) are uploaded on a second stream while
the device computes. What it knows are earlier tokens only (counts are updated after each token):
  across    how often an expert of block l + 1 ran together with the ones block l just picked
  before    how often it ran one token after the ones block l + 1 picked at the token before
  both      the sum of the two log ratios
  oracle    the experts block l + 1 will pick (the bound)
Printed for each: misses a token that still wait for their upload, uploads that were not used, the part of the predicted ones that were right, and the device's idle time a token:
  serial    every miss stops the device for its upload (today)
  overlap   the experts that are there run first, the missing ones are uploaded meanwhile: only what is longer than their work is idle
A prefetch that does not fit in the time between two routings (--block-us) delays the block that needs it by the rest.
"""
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('trace'); ap.add_argument('--slots', type=int, default=2925); ap.add_argument('--warm', type=int, default=1000)
ap.add_argument('--us', type=float, default=267.0, help='one upload'); ap.add_argument('--block-us', type=float, default=850.0, help='from one routing to the next')
ap.add_argument('--moe-us', type=float, default=280.0, help='the MoE of a block, all experts'); ap.add_argument('--half', type=float, default=32.0)
a = ap.parse_args()
trace = np.load(a.trace).astype(np.int64); T, L, k = trace.shape; E = int(trace.max()) + 1
warm = min(a.warm, T // 2)
print(f'{T} tokens, {L} blocks, top {k} of {E}; {a.slots} slots; scored on the last {T - warm} tokens; an upload {a.us:.0f} us, {a.block_us:.0f} us between routings')


def run(kind, most, least):
    prio = np.full(L * E, -np.inf); there = np.zeros(L * E, bool); held = 0
    across = np.zeros((L, E, E), np.float32); before = np.zeros((L, E, E), np.float32); seen = np.zeros((L, E), np.float32)
    waits = wasted = right = asked = 0; serial = overlap = 0.0; fetched = {}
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
        score = t >= warm
        for l in range(L):
            ids = l * E + trace[t, l]
            late = fetched.pop(l, None)                                            # what was loaded ahead for this block
            spill = 0.0
            if late is not None:
                hit = np.isin(late, ids)
                if score: asked += len(late); right += int(hit.sum()); wasted += int((~hit).sum())
                spill = max(0.0, len(late) * a.us - a.block_us)
            missing = ids[~there[ids]]
            if score:
                waits += len(missing); up = len(missing) * a.us + spill
                serial += up; overlap += max(0.0, up - a.moe_us * (k - len(missing)) / k)
            touch(ids, t); admit(missing, ids)
            if most and l + 1 < L:
                n = l + 1; base = n * E
                if kind == 'oracle': want = trace[t, n]; want = want[~there[base + want]][:most]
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
    print(f'{kind:>7} {most} from {least:4.2f}: {waits / n:5.1f} misses wait, {wasted / n:5.1f} uploads unused, {100.0 * right / max(1, asked):3.0f} % right; idle a token: serial {serial / n / 1000:5.2f} ms, overlap {overlap / n / 1000:5.2f} ms')


run('none', 0, 0.0)
for kind in ('across', 'before', 'both'):
    for most, least in ((2, 0.3), (3, 0.15), (3, 0.05)): run(kind, most, least)
run('oracle', 3, 0.0)
