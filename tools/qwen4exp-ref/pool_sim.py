"""Experts a token has to fetch for a pool of so many device slots, from recorded choices [tokens, blocks, 8], one token after another: ExpertSlotPolicy's rule for decode steps (use counts with a half-life of 32
tokens, the least used slot goes, never one the block needs now). python pool_sim.py <experts.npy> [skip=<tokens>: not counted, the pool fills] <GB> ..."""
import numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
def run(a):
    path,slots,skip=a; e=np.load(path); T,B,K=e.shape; pri=np.full(B*256,-1e18); slot=np.full(slots,-1); sp=np.full(slots,-np.inf); where=np.full(B*256,-1); fill=0; miss=np.zeros(T,int)
    for t in range(T):
        for b in range(B):
            k=b*256+np.unique(e[t,b]); pri[k]=np.logaddexp2(pri[k],t/32.); w=where[k]; here=w[w>=0]; sp[here]=np.inf; new=k[w<0]; miss[t]+=len(new); n=min(len(new),slots-fill); to=list(range(fill,fill+n)); fill+=n; more=len(new)-n
            if more: out=np.argpartition(sp,more-1)[:more]; where[slot[out]]=-1; to+=list(out)
            to=np.array(to,int); slot[to]=new; where[new]=to; sp[to]=pri[new]; sp[here]=pri[slot[here]]
    return miss[skip:].mean(),miss[-1000:].mean() if T>2000 else float('nan'),int(np.argmax(np.cumsum(miss)>=slots)) if miss.sum()>=slots else -1
if __name__=='__main__':
    path=sys.argv[1]; skip=next((int(x[5:]) for x in sys.argv if x.startswith('skip=')),0); gbs=[float(x) for x in sys.argv[2:] if '=' not in x]; sizes=(('UD-Q4_K_XL',2.195),('UD-Q2_K_XL',1.37)); jobs=[(n,mb,g,min(10240,int(g*1024/mb))) for n,mb in sizes for g in gbs]
    print(path.split('/')[-1],np.load(path).shape,'first',skip,'tokens not counted')
    with ProcessPoolExecutor(4) as p:
        for (n,mb,g,s),(m,l,f) in zip(jobs,p.map(run,[(path,j[3],skip) for j in jobs])): print(f'{n} pool {g:g} GB = {s} slots ({s/102.4:.0f} %), full after {f} tokens: {m:.1f} fetches a token ({l:.1f} in the last 1,000) = {m*mb:.0f} MB; upload at 1.6 GB/s {m*mb/1.6:.0f} ms',flush=True)
