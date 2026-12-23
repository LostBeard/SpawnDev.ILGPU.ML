"""The list of a model's generally popular experts (ExpertPopularity), from recorded choices, and what it saves.
  expert_list.py make OUT.u8 TRACE.npy ...          one byte an expert, block after block: the mean over the texts of (uses a token)^(1/4), 255 = the most popular
  expert_list.py held-out SLOTS TRACE.npy ...       every text with a list made from the others: blocks a token with a missing expert, from an empty pool, with and without the list
  expert_list.py policy TRACE LIST.u8|pattern SLOTS,...   misses of ExpertSlotPolicy step by step as in C#, for the tests ("pattern": the list of ExpertSlotPolicy_RealTrace)
TRACE: [tokens, blocks, 8], from GGUFFORCED trace=<folder>/ texts=<a>,<b>:1500 of the DemoConsole, or the test's 250 x 40 x 8 bytes."""
import sys
import numpy as np
E = 256

def load(p): return (np.load(p) if p.endswith('.npy') else np.fromfile(p, np.uint8).reshape(250, 40, 8)).astype(np.int64)
def rate(tr):
    L = tr.shape[1]; return np.bincount((tr + (np.arange(L) * E)[None, :, None]).ravel(), minlength=L * E) / len(tr)
def make(traces):
    v = np.mean([rate(t) ** .25 for t in traces], 0); return np.round(v / v.max() * 255).astype(np.uint8)

def run(tr, slots, pop=None, H=32.):
    """misses, and per token the blocks with one. The pool begins with the list's most popular experts, whose use counts begin at value / 255."""
    T, L, _ = tr.shape; f = np.zeros(L * E) if pop is None else pop / 255.; of = np.full(L * E, -1); key = np.full(slots, -1)
    if pop is not None:
        k = np.lexsort((np.arange(L * E), pop))[::-1][:slots]; k = k[pop[k] > 0]; key[:len(k)] = k; of[k] = np.arange(len(k))      # equal: the higher (block, expert) stays, as evictions take the lower one first
    free = [s for s in range(slots) if key[s] < 0][::-1]; misses = 0; stops = np.zeros(T, np.int64)
    for t in range(T):
        for l in range(L):
            k = tr[t, l] + l * E; f[k] += 2 ** (t / H); miss = k[of[k] < 0]; m = len(miss); need = max(0, m - len(free)); go = []
            if need:
                w = np.where(key < 0, np.inf, f[key]); h = of[k]; w[h[h >= 0]] = np.inf; go = list(np.lexsort((key, w))[:need])
            for x in miss:
                if free: s = free.pop()
                else: s = go.pop(0); of[key[s]] = -1
                key[s] = x; of[x] = s
            misses += m; stops[t] += m > 0
    return misses, stops

if __name__ == '__main__':
    do, a = sys.argv[1], sys.argv[2:]
    if do == 'make': make([load(p) for p in a[1:]]).tofile(a[0]); print(a[0], len(a) - 1, 'texts')
    elif do == 'held-out':
        T = [load(p) for p in a[1:]]; cuts = ((0, 10), (10, 25), (25, 50), (50, 100), (100, 200), (0, 200)); r = np.zeros((2, len(cuts)))
        for i, t in enumerate(T):
            l = make([x for j, x in enumerate(T) if j != i])
            for w, p in enumerate((None, l)): s = run(t[:200], int(a[0]), p)[1]; r[w] += [s[x:y].mean() / len(T) for x, y in cuts]
        print(f'{a[0]} slots, tokens', *(f'{x}-{y}' for x, y in cuts))
        for w, n in enumerate(('empty', 'list')): print(f'  {n:6}', ' '.join(f'{x:6.2f}' for x in r[w]))
    elif do == 'policy':
        t = load(a[0]); n = t.shape[1] * E; p = (np.arange(n) * 37 % 251).astype(np.uint8) if a[1] == 'pattern' else np.fromfile(a[1], np.uint8)
        for s in map(int, a[2].split(',')):
            for name, q in (('without', None), ('with the list', p)): m, st = run(t, s, q); print(f'{s} slots, {name}: {m} misses, {st.sum()} blocks with one, {st[:50].sum()} in the first 50 tokens')
    else: sys.exit(__doc__)
