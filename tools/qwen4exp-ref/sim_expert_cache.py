"""Simulate GPU expert caches on a Qwen4 routing trace (Plans/qwen4exp-expert-residency-2026-12-21.md, step 1).

usage: py -3.13 sim_expert_cache.py TRACE.npy [--expert-mb 2.1] [--sizes-gb 1,2,4,6,8] [--warm 64]
TRACE.npy: int array [T, L, k] = the k selected expert ids of each of L MoE blocks for each of T tokens.

For each cache size and policy, prints the hit rate after --warm tokens (the start of a conversation fills the cache) and
the implied per-token miss upload in MB. Policies:
  lru-global   one LRU over every (block, expert)
  lru-block    the slots split evenly between blocks, one LRU each
  lfu-global   least frequently used so far (ties: least recent)
  static       the most used (block, expert) pairs of the WHOLE trace pinned (an oracle upper bound for any static choice)
Also prints the cross-block signal: how often an expert chosen in block l is chosen again in block l at the next token
(temporal reuse), the base of every LRU policy.
"""
import argparse, collections, heapq, sys
import numpy as np


def simulate(trace, slots, policy, warm):
    T, L, k = trace.shape
    hits = misses = 0
    if policy == 'static':
        cnt = collections.Counter((l, int(e)) for t in range(T) for l in range(L) for e in trace[t, l])
        pinned = {key for key, _ in cnt.most_common(slots)}
        for t in range(warm, T):
            for l in range(L):
                for e in trace[t, l]:
                    if (l, int(e)) in pinned: hits += 1
                    else: misses += 1
        return hits, misses
    if policy == 'lru-block':
        per = max(1, slots // L)
        caches = [collections.OrderedDict() for _ in range(L)]
        for t in range(T):
            for l in range(L):
                c = caches[l]
                for e in trace[t, l]:
                    e = int(e)
                    if e in c:
                        c.move_to_end(e)
                        if t >= warm: hits += 1
                    else:
                        if t >= warm: misses += 1
                        c[e] = True
                        if len(c) > per: c.popitem(last=False)
        return hits, misses
    if policy == 'lru-global':
        c = collections.OrderedDict()
        for t in range(T):
            for l in range(L):
                for e in trace[t, l]:
                    key = (l, int(e))
                    if key in c:
                        c.move_to_end(key)
                        if t >= warm: hits += 1
                    else:
                        if t >= warm: misses += 1
                        c[key] = True
                        if len(c) > slots: c.popitem(last=False)
        return hits, misses
    if policy == 'lfu-global':
        # heap of (freq, last use, key) with lazy invalidation: an entry is live only while it matches the key's current state
        freq = collections.Counter()
        last = {}
        resident = set()
        heap = []
        step = 0
        for t in range(T):
            for l in range(L):
                for e in trace[t, l]:
                    key = (l, int(e)); step += 1
                    freq[key] += 1; last[key] = step
                    if key in resident:
                        if t >= warm: hits += 1
                    else:
                        if t >= warm: misses += 1
                        resident.add(key)
                        while len(resident) > slots:
                            f, s, victim = heapq.heappop(heap)
                            if victim in resident and victim != key and freq[victim] == f and last[victim] == s:
                                resident.remove(victim)
                    heapq.heappush(heap, (freq[key], last[key], key))
        return hits, misses
    raise ValueError(policy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('--expert-mb', type=float, default=2.1)
    ap.add_argument('--sizes-gb', default='1,2,4,6,8')
    ap.add_argument('--warm', type=int, default=64)
    ap.add_argument('--policies', default='lru-global,lru-block,lfu-global,static')
    a = ap.parse_args()
    trace = np.load(a.trace)
    assert trace.ndim == 3, f'expected [T, L, k], got {trace.shape}'
    T, L, k = trace.shape
    n_exp = int(trace.max()) + 1
    print(f'trace: {T} tokens x {L} blocks x top-{k}; experts seen per block (max id + 1) {n_exp}; warm-up {a.warm} tokens')
    reuse = np.mean([len(set(trace[t, l]) & set(trace[t - 1, l])) / k for t in range(1, T) for l in range(L)])
    print(f'temporal reuse: {reuse:.1%} of a block\'s experts were also chosen by that block at the previous token')
    distinct = np.mean([len(np.unique(trace[:, l])) for l in range(L)])
    print(f'distinct experts used per block over the trace: {distinct:.0f} of {n_exp}')
    per_tok_mb = L * k * a.expert_mb
    print(f'all-miss upload: {per_tok_mb:.0f} MB a token\n')
    sizes = [float(s) for s in a.sizes_gb.split(',')]
    pols = a.policies.split(',')
    print('cache GB  slots  ' + ''.join(f'{p:>22}' for p in pols))
    for gb in sizes:
        slots = int(gb * 1024 / a.expert_mb)
        row = f'{gb:8.1f}  {slots:5d}  '
        for p in pols:
            h, m = simulate(trace, slots, p, a.warm)
            rate = h / max(1, h + m)
            row += f'{rate:9.1%} ({(1 - rate) * per_tok_mb:5.0f} MB/tok)'
        print(row)
        sys.stdout.flush()


if __name__ == '__main__':
    main()
