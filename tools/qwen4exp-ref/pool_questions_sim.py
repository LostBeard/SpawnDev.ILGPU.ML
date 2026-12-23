"""How often a page has to ask the card for each token (Lore, 2026-12-23; a question costs 2.7 ms in Chrome, tools/browser-probes/roundtrip_probe.js). Today: once a block, 40. Running ahead: the card
looks the chosen experts up in its own table of slots and does nothing more once one is missing; the page then asks once a token and once more for each block with a miss. Pool in parts by expert size
(variant C of pool_parts_sim.py), use counts with a half-life of 32 tokens.      pool_questions_sim.py <experts.npy> <expert_sizes.json> <first tokens left out> <GB>..."""
import numpy as np,sys,json
from concurrent.futures import ProcessPoolExecutor
from pool_parts_sim import parts_of
def run(a):
    path,size,largest,mtp,gb,skip=a; e=np.load(path); T,B,K=e.shape; miss=np.zeros((T,B),int)
    for blocks,N in parts_of('C',size,gb*2**30,largest,mtp):
        pri=np.full(B*256,-1e18); slot=np.full(N,-1); sp=np.full(N,-np.inf); where=np.full(B*256,-1)
        for t in range(T):
            for b in blocks:
                k=b*256+np.unique(e[t,b]); pri[k]=np.logaddexp2(pri[k],t/32.); w=where[k]; here=w[w>=0]; sp[here]=np.inf; new=k[w<0]; miss[t,b]=len(new); to=[]
                for x in new:
                    i=int(np.argmin(sp)); where[slot[i]]=-1 if slot[i]>=0 else where[slot[i]]; slot[i]=x; where[x]=i; sp[i]=np.inf; to.append(i)
                sp[to]=pri[new]; sp[here]=pri[slot[here]]
    m=miss[skip:]; stops=(m>0).sum(1); return m.sum(1).mean(),stops.mean(),np.percentile(stops,[10,50,90]),(stops==0).mean()
if __name__=='__main__':
    path=sys.argv[1]; sizes={n:v for n,v in json.load(open(sys.argv[2])).items() if n!='about'}; skip=int(sys.argv[3]); gbs=[float(x) for x in sys.argv[4:]]; jobs=[(n,g) for n in sizes for g in gbs]
    with ProcessPoolExecutor(4) as p: res=dict(zip(jobs,p.map(run,[(path,sizes[n]['blocks'],sizes[n]['largest'],sizes[n]['mtp'],g,skip) for n,g in jobs])))
    for (n,g),(m,s,q,none) in res.items(): print(f'{n} {g:g} GB: {m:.1f} misses a token in {s:.1f} blocks (10/50/90 %: {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}; none at all: {none:.0%}): {1+s:.1f} questions = {2.7*(1+s):.0f} ms instead of {2.7*40:.0f}')
