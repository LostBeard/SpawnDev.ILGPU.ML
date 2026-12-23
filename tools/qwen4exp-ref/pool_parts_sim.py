"""Which shape of expert pool misses least (Tuvok's question, 2026-12-23): A one pool, every slot as large as the largest expert (a: without the MTP block, no drafts); B a part for each expert size; C as B, no part over 1,984 MB (its blocks dealt out in turn);
D one pool where every expert takes just its own size; c, E: as C beside the MTP block that drafts need (its own size, no choices recorded): c with its share of slots, E with at least 256 slots in every part. Same rule as ExpertSlotPolicy, evictions only inside a part. python pool_parts_sim.py <experts.npy [tokens, blocks, 8]> <sizes.json> <skip> <GB> ..."""
import numpy as np,sys,json
from concurrent.futures import ProcessPoolExecutor
MAX=1984<<20; KINDS='ACcED'
def parts_of(kind,size,budget,largest,mtp):      # [(blocks, slots)]; D: slots None
    B=len(size)
    if kind=='A': return [(list(range(B)),int(budget//largest))]
    if kind=='a': return [(list(range(B)),int(budget//max(size)))]
    if kind=='D': return [(list(range(B)),None)]
    each=budget/(sum(size)+(mtp if kind=='c' else 0)); out=[]
    if kind=='E' and each<256: budget-=256*mtp; each=budget/sum(size)      # the MTP block's part keeps 256 slots, the trunk shares the rest
    for s in sorted(set(size)):
        b=[i for i in range(B) if size[i]==s]; n=1 if kind=='B' else int(np.ceil(each*len(b)*s/MAX))
        for k in range(n): out.append((b[k::n],int(each*len(b[k::n]))))
    assert kind!='E' or all(n>=256 for _,n in out),'E: a trunk part below 256 slots'
    return out
def run(a):
    path,size,largest,mtp,kind,gb,skip=a; e=np.load(path); T,B,K=e.shape; budget=gb*2**30; miss=np.zeros((T,B),int); held=[]
    for blocks,slots in parts_of(kind,size,budget,largest,mtp):
        N=slots if slots is not None else int(budget//min(size)); pri=np.full(B*256,-1e18); slot=np.full(N,-1); sp=np.full(N,np.inf); where=np.full(B*256,-1); free=list(range(N))[::-1]; used=0; bytes_of=np.repeat(size,256)
        for t in range(T):
            for b in blocks:
                k=b*256+np.unique(e[t,b]); pri[k]=np.logaddexp2(pri[k],t/32.); w=where[k]; here=w[w>=0]; sp[here]=np.inf; new=k[w<0]; miss[t,b]=len(new); to=[]
                for x in new:
                    while (not free) if slots is not None else (used+bytes_of[x]>budget or not free):
                        i=int(np.argmin(sp)); where[slot[i]]=-1; used-=bytes_of[slot[i]]; slot[i]=-1; sp[i]=np.inf; free.append(i)
                    i=free.pop(); slot[i]=x; where[x]=i; used+=bytes_of[x]; to.append(i)
                sp[to]=pri[new]; sp[here]=pri[slot[here]]
        held.append(int((slot>=0).sum()))
    m=miss[skip:]; return m.sum(1).mean(),float((m.mean(0)*np.array(size)).sum()/1e6),sum(held),len(held),m.mean(0)
if __name__=='__main__':
    path=sys.argv[1]; sizes={n:v for n,v in json.load(open(sys.argv[2])).items() if n!='about'}; skip=int(sys.argv[3]); gbs=[float(x) for x in sys.argv[4:]]; jobs=[(n,k,g) for n in sizes for g in gbs for k in KINDS]
    with ProcessPoolExecutor(6) as p: res=dict(zip(jobs,p.map(run,[(path,sizes[n]['blocks'],sizes[n]['largest'],sizes[n]['mtp'],k,g,skip) for n,k,g in jobs])))
    for n in sizes:
        for g in gbs: print(f'{n} {g:g} GB: '+'; '.join(f'{k} {res[n,k,g][0]:.1f} misses, {res[n,k,g][1]:.0f} MB ({res[n,k,g][2]} experts, {res[n,k,g][3]} part{"s" if res[n,k,g][3]>1 else ""})' for k in KINDS))
        b=res[n,'C',gbs[len(gbs)//2]][4]; o=np.argsort(-b); print(f'   misses a token by block, C at {gbs[len(gbs)//2]:g} GB: most '+', '.join(f'{i}: {b[i]:.2f}' for i in o[:6])+'; least '+', '.join(f'{i}: {b[i]:.2f}' for i in o[-6:]))
