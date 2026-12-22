"""Which experts should lie in page-locked host memory when not all of them can? (Plans/qwen4exp-expert-residency-2026-12-21.md)

usage: py -3.13 sim_expert_pagelock.py TRACE.npy [TRACE2.npy ..] [--slots 2925] [--locked 0.7] [--warm 1000] [--us 267] [--pageable-us 494]
TRACE.npy: int array [T, L, k]; several run one after the other, and the last one is scored. The device cache is the engine's: one pool, decayed frequency with a half-life of 32 tokens.
Windows lets a GPU lock about half of the RAM; an upload from the rest takes almost twice as long. --locked: the part of the experts that is page-locked.

Printed: the uploads a token that come from pageable memory, and what all uploads of a token cost, for
  blocks    the first blocks of the file are locked (today)
  spread    the same part of every block
  first     the experts with the most misses in the first --warm tokens are locked, fixed from then on
  moving    starts like blocks; an expert that misses from pageable memory changes places with a locked one that is missed less often. A change copies two experts on the
            host; at most --moves a token, only when the gain in the decayed miss counts is at least --gain
  best      the experts with the most misses in the scored tokens are locked (the bound of a fixed choice)
"""
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('trace', nargs='+'); ap.add_argument('--slots', type=int, default=2925); ap.add_argument('--locked', type=float, default=0.7); ap.add_argument('--warm', type=int, default=None)
ap.add_argument('--us', type=float, default=267.0); ap.add_argument('--pageable-us', type=float, default=494.0); ap.add_argument('--half', type=float, default=32.0)
a = ap.parse_args()
parts = [np.load(f).astype(np.int64) for f in a.trace]; trace = np.concatenate(parts); T, L, k = trace.shape; E = int(trace.max()) + 1; N = L * E
warm = a.warm if a.warm is not None else T // 2 if len(parts) == 1 else T - len(parts[-1])

# every miss of the run, in order: (token, expert)
prio = np.full(N, -np.inf); there = np.zeros(N, bool); held = 0; misses = []
for t in range(T):
    x = t / a.half
    for l in range(L):
        ids = l * E + trace[t, l]; old = prio[ids]; fresh = np.isinf(old)
        prio[ids] = np.where(fresh, x, np.maximum(old, x) + np.log2(1 + 2.0 ** -np.abs(np.where(fresh, x, old) - x)))
        for i in ids[~there[ids]]:
            if held >= a.slots:
                p = np.where(there, prio, np.inf); p[ids] = np.inf; there[int(p.argmin())] = False; held -= 1
            there[i] = True; held += 1; misses.append((t, int(i)))
tok = np.array([m[0] for m in misses]); key = np.array([m[1] for m in misses]); scored = tok >= warm; n = T - warm
room = int(a.locked * N); per = scored.sum() / n
print(f'{T} tokens, {N} experts, {a.slots} slots, {room} experts page-locked; scored on the last {n} tokens: {per:.1f} misses a token')
early = np.bincount(key[~scored], minlength=N); late = np.bincount(key[scored], minlength=N)
print(f'experts never missed in the scored tokens: {(late == 0).sum()}; the most missed 10 % of all experts have {np.sort(late)[::-1][:N // 10].sum() / late.sum():.0%} of the misses')


def show(name, slow, extra=''):
    print(f'{name:>22}: {slow:5.1f} from pageable memory, {((per - slow) * a.us + slow * a.pageable_us) / 1000:5.2f} ms a token{extra}')


def fixed(order): ok = np.zeros(N, bool); ok[order[:room]] = True; return late[~ok].sum() / n


show('all locked', 0.0)
show('blocks', fixed(np.arange(N)))
show('spread', fixed(np.argsort(np.arange(N) % E, kind='stable')))
show('first', fixed(np.argsort(-early, kind='stable')))
for moves, gain in ((1, 0.5), (4, 0.5), (4, 1.0), (16, 0.5), (16, 1.0)):
    ok = np.zeros(N, bool); ok[:room] = True; life = 256.0; rate = np.zeros(N); at = np.zeros(N)
    slow = done = 0; left = moves; now = -1
    for t, e in misses:
        if t != now: now = t; left = moves; cur = None
        rate[e] = rate[e] * 2.0 ** ((at[e] - t) / life) + 1; at[e] = t
        if ok[e]: continue
        if t >= warm: slow += 1
        if left:
            if cur is None: cur = np.where(ok, rate * 2.0 ** ((at - t) / life), np.inf)
            v = int(cur.argmin())
            if rate[e] - cur[v] >= gain: ok[v] = False; ok[e] = True; cur[v] = np.inf; cur[e] = rate[e]; left -= 1; done += t >= warm
    show(f'moving {moves} from {gain}', slow / n, f', {done / n:.1f} changes a token')
show('best', fixed(np.argsort(-late, kind='stable')))
