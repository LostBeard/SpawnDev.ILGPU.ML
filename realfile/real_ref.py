"""real_ref.py SERVER MODEL OUT : greedy answers of llama.cpp with the 100 likeliest tokens of every step"""
import json,os,subprocess,sys,time,urllib.request
server,model,out=sys.argv[1:4]; P=8931
TEXTS=["The capital of France is","def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
 "The history of the steam engine begins in the first century, when Hero of Alexandria described a hollow ball that turned when steam left it through two bent pipes. Nobody used it for work. In 1698 Thomas Savery built a pump that lifted water out of mines, and in 1712 Thomas Newcomen built the first engine with a piston. James Watt gave it a condenser of its own in 1769, which saved three quarters of the coal, and"]
log=open('server.log','w'); p=subprocess.Popen([server,'-m',model,'--port',str(P),'-c','1024','-np','1','-t','4','-ctk','f32','-ctv','f32','--no-warmup'],stdout=log,stderr=log)
def post(path,body): return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{P}/{path}',json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=1200))
try:
    for _ in range(3000):
        if p.poll() is not None: raise SystemExit(open('server.log',errors='replace').read()[-1500:])
        try: urllib.request.urlopen(f'http://127.0.0.1:{P}/health',timeout=2); break
        except OSError: time.sleep(.2)
    rows=[]; talk=[{'role':'user','content':'Write a haiku about the sea.'}]
    try: chat=post('apply-template',{'messages':talk})['prompt']
    except Exception as e: chat=None; print('REF no chat template:',str(e)[:200])
    for number,(kind,t) in enumerate([('text',t) for t in TEXTS]+([('chat',chat)] if chat else [])):
        if os.environ.get('REAL_TEXTS') and str(number) not in os.environ['REAL_TEXTS'].split(','): continue
        ids=post('tokenize',{'content':t,'add_special':True,'parse_special':True})['tokens']; began=time.time()
        r=post('completion',{'prompt':ids,'n_predict':24,'temperature':0,'n_probs':100,'cache_prompt':False,'return_tokens':True,'ignore_eos':True})
        rows.append({'kind':kind,'text':t,'tokens':ids,'answer':r['content'],'steps':[{'token':s['id'],'top':[[x['id'],x['logprob']] for x in s['top_logprobs']]} for s,had in zip(r['completion_probabilities'],r['tokens']) if s['id']==had][:next((i for i,(s,had) in enumerate(zip(r['completion_probabilities'],r['tokens'])) if s['id']!=had),99)]})      # the server leaves out the steps of a character that is not whole yet: what comes after them has other tokens before it
        print('REF',kind,len(ids),'tokens, first',ids[:4],repr(r['content'][:90]),f'{time.time()-began:.0f} s')
    json.dump(rows,open(out,'w'))
finally: p.kill(); p.wait()
