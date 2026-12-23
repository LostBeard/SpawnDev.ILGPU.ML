"""ExpertSlotPolicy with its two use counts, step by step as in C#: misses of a recorded trace. The reference of ExpertSlotPolicy_RealTrace_MatchesTheSimulator's rows with a slow count.
usage: sim_two_counts.py TRACE [slots,slots,...] [half-life:slow half-life:weight ...]
TRACE: .npy [tokens, blocks, 8] (GGUFFORCED trace= of the DemoConsole), or the test's 250 x 40 x 8 bytes. Weight 0: the fast count alone, as sim_expert_cache.py's lrfu-32."""
import sys
import numpy as np

def run(tr, slots, H=32., S=256., W=1., E=256):
    T, L, _ = tr.shape
    fast = np.zeros(L * E); slow = np.zeros(L * E); of = np.full(L * E, -1); key = np.full(slots, -1); sf = np.zeros(slots); ss = np.zeros(slots)
    free = list(range(slots))[::-1]; base = misses = steps = 0
    for t in range(T):
        for l in range(L):
            k = tr[t, l] + l * E; fast[k] += 2 ** ((t - base) / H); slow[k] += 2 ** ((t - base) / S)
            at = of[k]; miss = at < 0; sf[at[~miss]] = np.inf; m = int(miss.sum()); need = max(0, m - len(free)); go = []
            if need:
                worth = np.where(key < 0, np.inf, sf + ss * (W * H / S * 2 ** ((t - base) * (1 / H - 1 / S)))); go = list(np.lexsort((key, worth))[:need])   # equal worth: the lower block, then the lower expert
            for x in k[miss]:
                if free: s = free.pop()
                else: s = go.pop(0); of[key[s]] = -1
                key[s] = x; of[x] = s
            s = of[k]; sf[s] = fast[k]; ss[s] = slow[k]; misses += m; steps += m > 0
        age = t + 1 - base
        if age > 256 * H:
            a, b = 2 ** (-age / H), 2 ** (-age / S); fast *= a; sf *= a; slow *= b; ss *= b; base = t + 1
    return misses, steps / T

if __name__ == '__main__':
    path = sys.argv[1]; tr = (np.load(path) if path.endswith('.npy') else np.fromfile(path, np.uint8).reshape(250, 40, 8)).astype(np.int64)
    sizes = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [400, 1000, 2925]
    for n in sizes:
        for c in sys.argv[3:] or ['32:256:0', '32:256:1', '16:256:1']:
            m, s = run(tr, n, *map(float, c.split(':'))); print(f'{n} slots, {c:10}: {m} misses, {m / len(tr):.2f} uploads and {s:.2f} blocks with one a token')
