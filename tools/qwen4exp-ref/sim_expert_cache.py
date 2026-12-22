"""Simulate GPU expert caches on a Qwen4 routing trace (Plans/qwen4exp-expert-residency-2026-12-21.md, step 1).

usage: py -3.13 sim_expert_cache.py TRACE.npy [--expert-mb 2.1] [--sizes-gb 1,2,4,6,8] [--warm 64]
TRACE.npy: int array [T, L, k] = the k selected expert ids of each of L MoE blocks for each of T tokens.

For each cache size and policy, prints the hit rate after --warm tokens (the start of a conversation fills the cache) and
the implied per-token miss upload in MB. Policies:
  lru-global   one LRU over every (block, expert)
  lru-block    the slots split evenly between blocks, one LRU each
  lfu-global   least frequently used so far (ties: least recent)
  static       the most used (block, expert) pairs of the WHOLE trace pinned (an oracle upper bound for any static choice)
  static-half  the same, but chosen from the first half of the trace and scored on the second half (what a real static choice gets)
  lrfu-N       frequency with an exponential decay of N tokens half-life (between LRU and LFU)
  belady       evict the expert whose next use is farthest away: the best any policy without prefetch can do
--detail adds, per cache size (first policy): misses a token (mean, p50, p95), blocks a token with at least one miss (each one waits for
its uploads before its kernel can run), and the upload time a token at --us-per-expert.
--chunks prints the distinct experts a block needs per prefill chunk, and the bytes a chunk uploads if nothing is cached.
Also prints the cross-block signal: how often an expert chosen in block l is chosen again in block l at the next token
(temporal reuse), the base of every LRU policy.
"""
import argparse, collections, concurrent.futures, heapq, math, os, sys
import numpy as np


def simulate_heap(trace, slots, policy, warm, record=None):
    """lrfu-N and belady: a max-heap of eviction priorities with lazy invalidation."""
    T, L, k = trace.shape
    hits = misses = 0
    flat = trace.reshape(-1).astype(np.int64) + np.tile(np.repeat(np.arange(L) * 65536, k), T)
    if policy == 'belady':
        nxt = np.empty(len(flat), np.int64); seen = {}
        for i in range(len(flat) - 1, -1, -1):
            nxt[i] = seen.get(int(flat[i]), 1 << 60); seen[int(flat[i])] = i
    else:
        half = float(policy.split('-')[1])
    prio, resident, heap = {}, set(), []
    i = 0
    for t in range(T):
        for l in range(L):
            now = {int(key) for key in flat[i:i + k]}      # the block's own experts: never evicted while the block needs them
            deferred = []
            for key in flat[i:i + k]:
                key = int(key)
                if policy == 'belady':
                    p = -int(nxt[i])                       # smallest = farthest next use = evicted first
                else:
                    x = t / half                           # log2 of the decayed count, anchored at token 0 so it never needs aging
                    old = prio.get(key)
                    p = x if old is None else max(old, x) + math.log2(1 + 2 ** -abs(old - x))
                prio[key] = p; i += 1
                if key in resident:
                    if t >= warm: hits += 1
                else:
                    if t >= warm:
                        misses += 1
                        if record is not None: record[t, l] += 1
                    resident.add(key)
                    while len(resident) > slots:
                        q, victim = heapq.heappop(heap)
                        if victim not in resident or prio[victim] != q: continue
                        if victim in now: deferred.append((q, victim)); continue
                        resident.remove(victim)
                heapq.heappush(heap, (p, key))
            for d in deferred: heapq.heappush(heap, d)
    return hits, misses


def simulate(trace, slots, policy, warm, record=None):
    if policy == 'belady' or policy.startswith('lrfu-'):
        return simulate_heap(trace, slots, policy, warm, record)
    T, L, k = trace.shape
    hits = misses = 0
    if policy == 'static-half':
        cnt = collections.Counter((l, int(e)) for t in range(T // 2) for l in range(L) for e in trace[t, l])
        pinned = {key for key, _ in cnt.most_common(slots)}
        for t in range(T // 2, T):
            for l in range(L):
                for e in trace[t, l]:
                    if (l, int(e)) in pinned: hits += 1
                    else: misses += 1
        return hits, misses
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
                        if t >= warm:
                            misses += 1
                            if record is not None: record[t, l] += 1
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


def run_one(job):
    """One (policy, size) cell in its own process; every cell is independent of the others."""
    path, slots, policy, warm, detail = job
    trace = np.load(path)
    rec = np.zeros(trace.shape[:2], np.int32) if detail else None
    return simulate(trace, slots, policy, warm, rec), rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('--expert-mb', type=float, default=2.1)
    ap.add_argument('--sizes-gb', default='1,2,4,6,8')
    ap.add_argument('--warm', type=int, default=64)
    ap.add_argument('--policies', default='lru-global,lru-block,lfu-global,static')
    ap.add_argument('--detail', action='store_true')
    ap.add_argument('--us-per-expert', type=float, default=266, help='page-locked upload of one expert (NV1080 266, Yoda 95)')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) // 2), help='worker processes (default: half the threads)')
    ap.add_argument('--chunks', default='', help='prefill chunk sizes, e.g. 128,256,512,1024')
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
    if a.chunks:
        for c in (int(v) for v in a.chunks.split(',')):
            d = np.mean([sum(len(np.unique(trace[s:s + c, l])) for l in range(L)) for s in range(0, T - c + 1, c)])
            print(f'prefill chunk of {c:5d}: {d / L:5.1f} distinct experts a block, {d * a.expert_mb / 1024:5.1f} GB a chunk '
                  f'with nothing cached = {d * a.us_per_expert / 1e6:5.2f} s of upload ({c / (d * a.us_per_expert / 1e6):5.0f} tok/s ceiling)')
        print()
    sizes = [float(s) for s in a.sizes_gb.split(',')]
    pols = a.policies.split(',')
    detail = a.detail and (pols[0] in ('lru-global', 'belady') or pols[0].startswith('lrfu-'))
    jobs = [(a.trace, int(gb * 1024 / a.expert_mb), p, a.warm, detail and p == pols[0]) for gb in sizes for p in pols]
    with concurrent.futures.ProcessPoolExecutor(min(a.jobs, len(jobs))) as ex:
        cells = dict(zip([(j[1], j[2]) for j in jobs], ex.map(run_one, jobs)))
    print('cache GB  slots  ' + ''.join(f'{p:>22}' for p in pols))
    for gb in sizes:
        slots = int(gb * 1024 / a.expert_mb)
        row = f'{gb:8.1f}  {slots:5d}  '
        for p in pols:
            (h, m), _ = cells[(slots, p)]
            rate = h / max(1, h + m)
            row += f'{rate:9.1%} ({(1 - rate) * per_tok_mb:5.0f} MB/tok)'
        print(row)
        if detail:
            r = cells[(slots, pols[0])][1][a.warm:]; m = r.sum(1)
            print(f'          {pols[0]}: misses a token mean {m.mean():.1f}, p50 {np.median(m):.0f}, p95 {np.percentile(m, 95):.0f}; '
                  f'blocks with a miss {(r > 0).sum(1).mean():.1f} of {L}; upload {m.mean() * a.us_per_expert / 1e3:.1f} ms a token '
                  f'(p95 {np.percentile(m, 95) * a.us_per_expert / 1e3:.1f})')
        sys.stdout.flush()


if __name__ == '__main__':
    main()
