"""wgsl_sizes.py DAWNLOG OUTDIR DXC : every different compute shader in a Chrome log written with Dawn's dump_shaders, through naga (WGSL -> HLSL) and Microsoft's compiler: seconds, basic blocks, instructions, by kernel, the slowest first"""
import re,sys,os,hashlib,subprocess,time,json
from concurrent.futures import ThreadPoolExecutor
log,out,dxc=sys.argv[1:4]; os.makedirs(out,exist_ok=True); t=open(log,encoding='utf-8',errors='replace').read(); S={}
for w in re.findall(r'"// Dumped WGSL:\n(.*?)\n?", source: ',t,re.S):
    if '@compute' not in w: continue
    m=re.search(r'// Kernel: (\S+)',w); h=hashlib.md5(w.encode()).hexdigest()[:8]; S.setdefault((m[1] if m else '?',h),[w,0])[1]+=1
print(len(S),'different shaders')
def one(k):
    w,n=S[k]; f=f'{out}/{re.sub(r"[^A-Za-z0-9_]","_",k[0])}_{k[1]}'; open(f+'.wgsl','w',encoding='utf-8').write(re.sub(r'(?m)^enable (f16|subgroups);','',w)+'\n'); r=dict(kernel=k[0],hash=k[1],kb=len(w)//1024,times=n)
    try: a=subprocess.run(['naga',f+'.wgsl',f+'.hlsl','--shader-model','62'],capture_output=True,text=True,timeout=120)
    except subprocess.TimeoutExpired: return dict(r,note='naga over 120 s')
    if a.returncode: return dict(r,note='naga: '+(a.stderr or a.stdout).strip().split('\n')[0][:120])
    s=time.time()
    try: b=subprocess.run([dxc,'-T','cs_6_2','-E','main','-enable-16bit-types','-HV','2018','-no-warnings','-O3','-Fc',f+'.ll','-Fo',f+'.dxil',f+'.hlsl'],capture_output=True,text=True,timeout=300)
    except subprocess.TimeoutExpired: return dict(r,seconds=300.0,note='dxc over 300 s')
    r['seconds']=round(time.time()-s,2)
    if b.returncode: return dict(r,note='dxc: '+(b.stderr or b.stdout).strip().split('\n')[0][:120])
    l=open(f+'.ll',encoding='utf-8',errors='ignore').read(); i=l.find('define void @main'); l=l[i:l.find('\n}',i)]; r['blocks']=len(re.findall(r'\n; <label>|\n\w+:',l)); r['instructions']=sum(x.startswith('  ') for x in l.split('\n')); return r
with ThreadPoolExecutor(3) as p: R=sorted(p.map(one,list(S)),key=lambda r:-(r.get('seconds') or 0))
json.dump(R,open(out+'/sizes.json','w'),indent=0); print(f"sum {sum(r.get('seconds') or 0 for r in R):.0f} s")
for r in R[:45]: print(f"SIZE {r.get('seconds',-1):7.2f} s {r.get('blocks',-1):6d} blocks {r.get('instructions',-1):7d} instr {r['kb']:4d} KB  {r['kernel'][:70]} {r['hash']} {r.get('note','')}")
bad=[r for r in R if 'note' in r]; print(len(bad),'without a result'); [print('  ',r['kernel'][:60],r['kb'],'KB',r['note']) for r in bad[:15]]
