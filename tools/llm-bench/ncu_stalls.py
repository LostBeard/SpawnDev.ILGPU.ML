"""py ncu_stalls.py <csv from `ncu --import x --page source --csv`>: waiting samples and executed instructions by opcode, by reason, and the instructions that wait most."""
import csv,sys,collections
L=open(sys.argv[1],encoding='utf-8',errors='replace').read().splitlines(); i=next(k for k,l in enumerate(L) if l.startswith('"Address"')); R=list(csv.DictReader(L[i:]))
def f(r,k):
    try: return float((r.get(k) or '0').replace(',',''))
    except ValueError: return 0.
S='Warp Stall Sampling (All Samples)'; X='Instructions Executed'; tot=sum(f(r,S) for r in R); ex=sum(f(r,X) for r in R); op=lambda r: ([w for w in r['Source'].split() if not w.startswith('@')] or ['?'])[0]
a=collections.Counter(); b=collections.Counter(); n=collections.Counter()
for r in R: o='.'.join(op(r).split('.')[:2]); a[o]+=f(r,S); b[o]+=f(r,X); n[o]+=1
print(f'{len(R)} instructions, executed {ex:,.0f}, samples {tot:,.0f}'); print('opcode: waiting %, executed %, in the code'); [print(f'  {o:16} {100*a[o]/tot:5.1f} {100*b[o]/ex:5.1f} {n[o]:5}') for o,_ in a.most_common(18)]
st=collections.Counter({k:sum(f(r,k) for r in R) for k in R[0] if k.startswith('stall_') and 'Not Issued' not in k}); print('reasons: '+', '.join(f'{k[6:]} {100*v/tot:.1f}' for k,v in st.most_common(10)))
print('most waiting:'); 
for k,r in sorted(enumerate(R),key=lambda t:-f(t[1],S))[:28]: w=max((q for q in st),key=lambda q:f(r,q)); print(f'  {k:5} {100*f(r,S)/tot:4.1f}% {w[6:]:12} {r["Source"][:95]}')
if len(sys.argv)>2:
    lo,hi=map(int,sys.argv[2].split(':'))
    for k in range(lo,hi): r=R[k]; print(f'{k:5} {100*f(r,S)/tot:4.1f} {f(r,X):9.0f} {r["Source"][:100]}')
