"""What the list of popular experts does behind a system text, with the warm-up as it is (12-28; Lore measured that list_limit_sim.py was wrong about the question itself: it left out the short "Hello" turn that the warm-up reads
behind the system text, whose turn marks every question has as well). Recorded chat answers of Qwen4 35B-A3B; the list is made without the question and without the texts it is read behind.
The pool reads: a system text, "Hello" in the turn marks of another conversation, one token of its answer. Then one of WAYS. Then the question without the recording's own system text, and its answer.
  list_behind_text_sim.py <folder with answers/, answers-plain/ and the texts' .npy> <slots,slots,...> [processes] [<chat,doc-md,prose-en: the system texts; none = without one>]
Printed, mean over the conversations and the system texts: experts the question lacks, and experts lacking in the first 50 and 200 tokens; and for how many of the conversations that is fewer than without a list."""
import sys, glob, os, numpy as np
from concurrent.futures import ProcessPoolExecutor
from expert_list import make, load, E
from list_limit_sim import Pool
SHIPPED = os.environ.get('LIST')         # a list from a file in place of the held-out one
HEAD, USER, SYSTEM = 14, 3, 600        # tokens: the recordings' own system turn, "<|im_start|>user\\n", the system text
# None: no list. ('list', 0): only the list counts, what was used is forgotten (local.4). ('sum', w): what was used keeps its decayed count, and the list counts w uses on top of it.
WAYS = [('no list', None)] + [('list alone (local.4)', 0.)] + [(f'used + {w} x list', w) for w in (1., 3., 10., 30.)]
def ends(p): return int(open(p[:-4] + '.ids').read().split('\n')[0])
def job(a):
    root, path, slots, text = a; every = [os.path.normpath(p) for p in sorted(glob.glob(root + '/answers*/*.npy')) if 'scores' not in p]; same = [p for p in every if os.path.dirname(p) == os.path.dirname(path)]; at = same.index(path)
    tr = load(path); P = ends(path); L = tr.shape[1]; other = same[(at + 1) % len(same)]; o = load(other); q = ends(other); chat = same[(at + 5) % len(same)]; tail = 6 if 'plain' not in path else 8
    # 'none': no system text, only the small question of the warm-up and 16 tokens of its answer
    read = o[HEAD:q + 15] if text == 'none' else np.concatenate([(load(chat) if text == 'chat' else load(f'{root}/{text}.npy'))[:SYSTEM], o[HEAD:HEAD + USER + 1], o[q - tail:q]]); used = {os.path.basename(p) for p in (path, other, chat)} | {text + '.npy'}
    pop = make([load(p) for p in every + sorted(glob.glob(root + '/*.npy')) if os.path.basename(p) not in used]) / 255.; out = []
    if SHIPPED: pop = np.fromfile(SHIPPED, np.uint8) / 255.       # has seen these conversations
    for _, w in WAYS:
        s = Pool(slots, L); s.step(read) if text != 'none' else [s.step(x) for x in [read[:q - HEAD]] + [read[i:i + 1] for i in range(q - HEAD, len(read))]]; s.step(o[q + 15:q + 16] if text == 'none' else o[q:q + 1])
        if w is not None: s.refill(pop if w == 0 else s.f / 2. ** (s.t / 32.) + w * pop)
        first = s.step(tr[HEAD:P]).sum(); m = np.array([s.step(tr[t:t + 1]).sum() for t in range(P, P + 200)]); out.append([first, m[:50].sum(), m.sum()])
    return out
if __name__ == '__main__':
    root, sizes = sys.argv[1], [int(s) for s in sys.argv[2].split(',')]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    for form in ('answers', 'answers-plain'):
        paths = [os.path.normpath(p) for p in sorted(glob.glob(f'{root}/{form}/*.npy')) if 'scores' not in p and len(load(p)) > 260]; texts = tuple(sys.argv[4].split(',')) if len(sys.argv) > 4 else ('chat', 'doc-md', 'prose-en'); jobs = [(root, p, s, t) for s in sizes for p in paths for t in texts]
        with ProcessPoolExecutor(n) as ex: r = np.array(list(ex.map(job, jobs))).reshape(len(sizes), len(paths) * len(texts), len(WAYS), 3)
        print(f'{form}: {len(paths)} conversations behind {len(texts)} system texts\n slots                          the question lacks    in 50 tokens   in 200 tokens   | fewer than without a list: question, 50, 200')
        for i, s in enumerate(sizes):
            for j, (name, _) in enumerate(WAYS): v = r[i, :, j]; print(f'{s:6} {name:24} {v[:, 0].mean():15.0f} {v[:, 1].mean():15.0f} {v[:, 2].mean():15.0f}   |' + (' '.join(f'{(v[:, c] < r[i, :, 0, c]).mean() * 100:6.0f} %' for c in range(3)) if j else ''), flush=True)
