"""Which experts should lie in page-locked host memory when not all of them can? (Plans/qwen4exp-expert-residency-2026-12-21.md)

usage: py -3.13 sim_expert_pagelock.py TRACE.npy [TRACE2.npy ..] [--slots 2925] [--locked 0.7] [--warm 1000] [--us 267] [--pageable-us 494] [--ring]
TRACE.npy: int array [T, L, k]; several run one after the other, and the last one is scored. The device cache is the engine's: one pool, decayed frequency with a half-life of 32 tokens.
Windows lets a GPU lock about half of the RAM; an upload from the rest takes almost twice as long. --locked: the part of the experts that is page-locked.

Printed: the uploads a token that come from pageable memory, and what all uploads of a token cost, for
  blocks    the first blocks of the file are locked (today)
  spread    the same part of every block
  first     the experts with the most misses in the first --warm tokens are locked, fixed from then on
  moving    starts like blocks; an expert that misses from pageable memory changes places with a locked one that is missed less often. A change copies two experts on the
            host; at most --moves a token, only when the gain in the decayed miss counts is at least --gain
  best      the experts with the most misses in the scored tokens are locked (the bound of a fixed choice)
--ring: what an upload costs goes by how many a block sends at once, as measured with staged_upload_bench.cs on the RTX 2060 (page-locked, and pageable through a page-locked ring), instead of --us and
--pageable-us. A change then costs one more host copy (the missed expert stays in the slot it was copied to for its upload; the one it replaces is copied out): that time is printed apart, it can lie
beside the device's work.
"""
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('trace', nargs='+'); ap.add_argument('--slots', type=int, default=2925); ap.add_argument('--locked', type=float, default=0.7); ap.add_argument('--warm', type=int, default=None)
ap.add_argument('--us', type=float, default=267.0); ap.add_argument('--pageable-us', type=float, default=494.0); ap.add_argument('--half', type=float, default=32.0); ap.add_argument('--ring', action='store_true'); ap.add_argument('--copy-us', type=float, default=229.0)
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


# us an upload by how many the block sends at once (1, 4, 16, 64)
step = tok * L + key // E; at_once = np.bincount(step, minlength=T * L)[step]; size = np.log2(at_once)
LOCKED, RING = (np.interp(size, [0, 2, 4, 6], us) for us in ((294, 258, 256, 248), (467, 373, 346, 343)))
if a.ring: print(f'uploads a block sends at once, by share of the misses: 1: {(at_once[scored] == 1).mean():.0%}, 2-3: {((at_once[scored] > 1) & (at_once[scored] < 4)).mean():.0%}, 4 and more: {(at_once[scored] >= 4).mean():.0%}')


def show(name, slow, extra='', moved=0.0):
    '''slow: for every miss of the run, whether it came from pageable memory'''
    pageable = slow[scored].sum() / n
    ms = np.where(slow, RING, LOCKED)[scored].sum() / n / 1000 if a.ring else ((per - pageable) * a.us + pageable * a.pageable_us) / 1000
    print(f'{name:>22}: {pageable:5.1f} from pageable memory, {ms:5.2f} ms a token{extra}' + (f', {moved * a.copy_us / 1000:.2f} ms of host copies for them' if a.ring and moved else ''))


def fixed(order): ok = np.zeros(N, bool); ok[order[:room]] = True; return ~ok[key]


show('all locked', np.zeros(len(key), bool))
show('blocks', fixed(np.arange(N)))
show('spread', fixed(np.argsort(np.arange(N) % E, kind='stable')))
show('first', fixed(np.argsort(-early, kind='stable')))
for moves, gain in ((1, 0.5), (4, 0.5), (4, 1.0), (16, 0.5), (16, 1.0)):
    ok = np.zeros(N, bool); ok[:room] = True; life = 256.0; rate = np.zeros(N); at = np.zeros(N)
    slow = np.zeros(len(key), bool); done = 0; left = moves; now = -1
    for i, (t, e) in enumerate(misses):
        if t != now: now = t; left = moves; cur = None
        rate[e] = rate[e] * 2.0 ** ((at[e] - t) / life) + 1; at[e] = t
        if ok[e]: continue
        slow[i] = True
        if left:
            if cur is None: cur = np.where(ok, rate * 2.0 ** ((at - t) / life), np.inf)
            v = int(cur.argmin())
            if rate[e] - cur[v] >= gain: ok[v] = False; ok[e] = True; cur[v] = np.inf; cur[e] = rate[e]; left -= 1; done += t >= warm
    show(f'moving {moves} from {gain}', slow, f', {done / n:.1f} changes a token', done / n)
show('best', fixed(np.argsort(-late, kind='stable')))
