"""Expert fetches a token for a pool of so many slots, from the full model's recorded choices: ExpertSlotPolicy's rule (use counts with a half-life of 32 tokens), and a second tier of JS memory behind the pool."""
import numpy as np,glob,sys
D='L:/Projects/_qwen4_ref_dump/traces/'; dec=np.load(D+'full_experts.npy'); pro=np.load(D+'full_prompt-experts.npy') if glob.glob(D+'full_prompt-experts.npy') else None
print('decode',dec.shape,'prompt',None if pro is None else pro.shape)
T,B,K=dec.shape; H=32.
def run(slots,warm,ram=0):
    pri=np.full((B,256),-np.inf); where=np.zeros((B,256),bool); mem=np.zeros((B,256),bool); n=m=0; miss=[]; disk=[]; t=0
    for part,count in ((warm,False),(dec,True)):
        for row in part:
            a=c=0
            for b in range(B):
                e=np.unique(row[b]); pri[b,e]=np.logaddexp2(pri[b,e],t/H)
                for x in e[~where[b,e]]:
                    a+=1
                    if n>=slots:
                        p=np.where(where,pri,np.inf); p[b,e]=np.inf; i=np.unravel_index(p.argmin(),p.shape); where[i]=False; n-=1
                    where[b,x]=True; n+=1
                    if ram and not mem[b,x]:
                        c+=1
                        if m>=ram: p=np.where(mem,pri,np.inf); i=np.unravel_index(p.argmin(),p.shape); mem[i]=False; m-=1
                        mem[b,x]=True; m+=1
            if count: miss.append(a); disk.append(c)
            t+=1
    return np.mean(miss),np.mean(disk)
warm=pro[-160:] if pro is not None else dec[:0]
for name,mb in (('UD-Q4_K_XL, 2.20 MB an expert',2.195),('UD-Q2_K_XL, 1.37 MB an expert',13.7e3/10240/1.0)):
    print(name); 
    for gb in (2,3,4,6,8): s=int(gb*1024/mb); a,_=run(min(s,10240),warm); print(f'  pool {gb} GB = {s} slots ({100*min(1,s/10240):.0f} %): {a:.1f} fetches a token = {a*mb:.0f} MB; at 500 MB/s from disk {a*mb/.5:.0f} ms, at 4 GB/s from memory {a*mb/4:.0f} ms')
