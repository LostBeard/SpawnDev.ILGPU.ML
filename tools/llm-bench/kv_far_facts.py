# kv_far_facts.py <gguf> <tokens> [stores] [texts from:to]: what rounding the K/V store does to answers about facts far back in a long text. Twelve facts at 2 to 97 % of it, the questions with their answers at the end read one token at a time; against fp32
import subprocess,sys,re,math,json,random,time,os
R=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..')).replace(os.sep,'/')+'/'; os.makedirs(R+'_scratch',exist_ok=True); E=R+'SpawnDev.ILGPU.ML.DemoConsole/bin/Release/net10.0/SpawnDev.ILGPU.ML.DemoConsole.exe'
g,tokens=sys.argv[1],int(sys.argv[2]); stores=sys.argv[3] if len(sys.argv)>3 else 'f16,q8,t8b32,t8b64'; a,b=map(int,(sys.argv[4] if len(sys.argv)>4 else '0:3').split(':'))
F=[('CHANGELOG.md',0),('Plans/fast-enough-2026-12-29.md',0),('CHANGELOG.md',450000)][a:b]
W=['north gate','boat house','glass tower','old library','red barn','east tunnel','stone bridge','night market','salt mine','pine lodge','harbour office','wind mill']; C=['amber','copper','violet','silver','crimson','ivory','jade','cobalt','coral','ebony','golden','turquoise']
def run(text,count,extra): 
    p=R+f'_scratch/far8_{a}.txt'; open(p,'w',encoding='utf-8',newline='\n').write(text)
    return subprocess.run([E,'GGUFKVDIST',g,f'{p}:{count}','CUDA',*extra],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=900)
def length(text):
    o=run(text,120000,[]); m=re.search(r'the text has (\d+) tokens',o.stdout+o.stderr); assert m,(o.stdout[-300:],o.stderr[-500:]); return int(m[1])
got={}; out=open(R+'_scratch/far8.jsonl','a',encoding='utf-8')
for n,(name,at) in enumerate(F):
    rng=random.Random(a+n+1); facts=[(w,c,rng.randrange(1000,9999)) for w,c in zip(rng.sample(W,12),rng.sample(C,12))]; body=open(R+name,encoding='utf-8').read()[at:]; chars=int(tokens*2.9); body=body[:chars]; assert len(body)==chars,'the text is too short'
    for i,(w,c,k) in reversed(list(enumerate(facts))): q=body.find('\n',int(chars*(.02+.95*i/11)) if i<11 else int(chars*.97)); q=q if q>0 else len(body); body=body[:q]+f'\nNote: the code of the {w} is {k}, and its door is {c}.'+body[q:]
    order=facts[:]; rng.shuffle(order); tail='\n\nQuestions about the notes in the text above, each with its right answer.\n'+''.join(f'Question: What is the code of the {w}, and what colour is its door? Answer: {k}, {c}.\n' for w,c,k in order)
    whole,end=length(body+tail),length(tail); t0=time.time(); o=run(body+tail,whole,[f'prompt={whole-end}','stores='+stores]); row={}
    for s in stores.split(','):
        m=re.search(rf'^\s*{re.escape(s)}\s*: KL (\S+) on average, (\S+) without.*?another token first in (\d+) of (\d+) \((\d+)',o.stdout,re.M)
        if m: row[s]=(float(m[1]),float(m[2]),int(m[3]),int(m[4]),int(m[5])); got.setdefault(s,[]).append(row[s])
    right={m[1]:int(m[2]) for m in re.finditer(r'^\s*(\S+): bits .*comes first (\d+) of',o.stdout,re.M)}; print('  right, by store:',right,flush=True)
    if len(row)<len(stores.split(',')): print('MISSING in',name,o.returncode,o.stdout[-400:],o.stderr[-600:])
    print(f'{name}@{at}: {whole-end} + {end} tokens, {time.time()-t0:.0f} s',{k:f'{v[0]:.2e} first {v[2]}/{v[3]} ({v[4]})' for k,v in row.items()},flush=True); out.write(json.dumps({'model':g,'text':f'{name}@{at}','read':whole-end,'more':end,'right':right,'rows':row})+'\n'); out.flush()
for s,v in got.items(): print(f'{s:6} geometric mean KL {math.exp(sum(math.log(max(x[0],1e-12)) for x in v)/len(v)):.2e}; another first {sum(x[2] for x in v)} of {sum(x[3] for x in v)}, {sum(x[4] for x in v)} with a lead')
