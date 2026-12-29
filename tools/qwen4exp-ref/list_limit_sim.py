"""WRONG ABOUT THE QUESTION ITSELF, see list_behind_text_sim.py (12-28: it leaves out the turn that the warm-up reads behind the system text). From how many slots on the list of popular experts pays (Data's question, 12-28: 3,295 of 10,240 on an RTX 2060 with UD-Q4_K_XL). Recorded chat answers; the list is made without the question it is tested on.
A warm-up reads 60 tokens of another conversation. Then, with a system text: the list and behind it the text; the text and behind it the list; the text, and then the experts with the most of both, the list and the text's own use.
The prompt is read in one piece, block by block, the answer token by token.
Printed, mean over the conversations: experts the prompt lacks; experts and blocks ("stops") lacking in the first 50, 100 and 200 tokens of the answer. One pool for all blocks (the real one has a part for each expert size).
  list_limit_sim.py <folder with answers/, answers-plain/ and the texts' .npy> <slots,slots,...> [<tokens of the system text> <doc-md,prose-en,chat: whose tokens; chat = another conversation>]"""
import sys, glob, os, numpy as np
from concurrent.futures import ProcessPoolExecutor
from expert_list import make, load, E
CUTS = (50, 100, 200)
class Pool:
    def __init__(s, slots, L, pop=None):
        s.f = np.zeros(L * E) if pop is None else pop / 255.; s.of = np.full(L * E, -1); s.key = np.full(slots, -1); s.t = 0
        if pop is not None: k = np.lexsort((np.arange(L * E), pop))[::-1][:slots]; k = k[pop[k] > 0]; s.key[:len(k)] = k; s.of[k] = np.arange(len(k))
        s.free = [i for i in range(slots) if s.key[i] < 0][::-1]
    def step(s, tokens):            # [n, blocks, 8]: read together; missing experts by block
        out = np.zeros(tokens.shape[1], int); up = 2. ** ((s.t + np.arange(len(tokens))) / 32.); s.t += len(tokens)
        for l in range(tokens.shape[1]):
            np.add.at(s.f, tokens[:, l] + l * E, up[:, None]); k = np.unique(tokens[:, l]) + l * E; miss = k[s.of[k] < 0]; out[l] = len(miss); need = max(0, len(miss) - len(s.free)); go = []
            if need:
                w = np.where(s.key < 0, np.inf, s.f[s.key]); h = s.of[k]; w[h[h >= 0]] = np.inf; go = list(np.lexsort((s.key, w))[:need])
            for x in miss:
                if s.free: i = s.free.pop()
                else: i = go.pop(0); s.of[s.key[i]] = -1
                s.key[i] = x; s.of[x] = i
        return out
    def refill(s, f):               # the pool becomes the best of these values, whatever was used before
        n = len(s.f); s.f = f.copy(); s.t = 0; s.of[:] = -1; s.key[:] = -1; k = np.lexsort((np.arange(n), f))[::-1][:len(s.key)]; k = k[f[k] > 0]; s.key[:len(k)] = k; s.of[k] = np.arange(len(k)); s.free = [i for i in range(len(s.key)) if s.key[i] < 0][::-1]
WAYS = ('no list', 'list, then text', 'text, then list', 'text, then list and its own')
def job(a):
    root, path, slots, way, system, text = a; path = os.path.normpath(path); name = os.path.basename(path); every = [os.path.normpath(p) for p in sorted(glob.glob(root + '/answers*/*.npy')) if 'scores' not in p]; tr = load(path); ends = lambda p: int(open(p[:-4] + '.ids').read().split('\n')[0]); P = ends(path); L = tr.shape[1]
    same = [p for p in every if os.path.dirname(p) == os.path.dirname(path)]; other = lambda n: same[(same.index(path) + n) % len(same)]; q = ends(other(1)); warm = load(other(1)); pool = Pool(slots, L); pool.step(warm[:q])
    for t in range(q, 60): pool.step(warm[t:t + 1])
    read = load(other(5) if text == 'chat' else f'{root}/{text}.npy')[:system]; used = [name] + ([os.path.basename(other(5))] if text == 'chat' else []); pop = make([load(p) for p in every + sorted(glob.glob(root + '/*.npy')) if os.path.basename(p) not in used + [text + '.npy']]) / 255. if way else None
    if way == 1: pool.refill(pop)
    if system: pool.step(read)
    if way == 2: pool.refill(pop)
    if way == 3: own = np.bincount((read + (np.arange(L) * E)[None, :, None]).ravel(), minlength=L * E) / max(1, len(read)); own = own ** .25; pool.refill(pop + own / own.max())
    first = pool.step(tr[:P]).sum(); m = np.array([pool.step(tr[t:t + 1]) for t in range(P, min(len(tr), P + CUTS[-1]))]); return [first] + [v for c in CUTS for v in (m[:c].sum(), (m[:c] > 0).sum())]
if __name__ == '__main__':
    root, sizes, system = sys.argv[1], [int(s) for s in sys.argv[2].split(',')], int(sys.argv[3]) if len(sys.argv) > 3 else 0
    for text in (sys.argv[4].split(',') if system else ['-']):
        for form in ('answers', 'answers-plain'):
            paths = [p for p in sorted(glob.glob(f'{root}/{form}/*.npy')) if 'scores' not in p and len(load(p)) > 260]; jobs = [(root, p, s, w, system, text) for s in sizes for w in range(4 if system else 2) for p in paths]
            with ProcessPoolExecutor(6) as ex: r = np.array(list(ex.map(job, jobs, chunksize=2))).reshape(len(sizes), -1, len(paths), 1 + 2 * len(CUTS))
            print(f'{form}: {len(paths)} conversations behind a system text of {system} tokens ({text})\n slots                              prompt lacks |' + '|'.join(f' {c} tokens: experts / stops ' for c in CUTS))
            for i, s in enumerate(sizes):
                for j in range(r.shape[1]): v = r[i, j].mean(0); print(f'{s:6} {WAYS[j]:28} {v[0]:10.0f}   |' + '|'.join(f'      {v[1 + 2 * c]:8.0f} / {v[2 + 2 * c]:5.0f}    ' for c in range(3)), flush=True)
