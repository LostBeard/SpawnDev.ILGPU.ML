"""faults/run.py GROUP : the group's tests without a fault (all must pass), then once with each fault: which tests fail NOW that passed without it. A fault nobody sees is the group's failure; the skipped tests are named beside it."""
import json,os,subprocess,sys,shutil,time
g=sys.argv[1]; d=json.load(open('faults/groups.json'))[g]; os.makedirs('faults/out',exist_ok=True); bad=0
def tests(name):
    try: os.remove('_mldump/playwright-latest.json')
    except FileNotFoundError: pass
    t=time.time(); r=subprocess.run(['dotnet','test','PlaywrightMultiTest/PlaywrightMultiTest.csproj','-c','Release','--nologo'],env=dict(os.environ,PMT_LANES=d['lane'],PMT_FILTER=d['filter']),capture_output=True,text=True)
    open(f'faults/out/{name}.log','w').write(r.stdout+r.stderr)
    try: all_=[x for x in json.load(open('_mldump/playwright-latest.json',encoding='utf-8'))['tests'] if str(x.get('name')).startswith(d['lane']+'.')]
    except FileNotFoundError: return None,None,None,time.time()-t
    shutil.copy('_mldump/playwright-latest.json',f'faults/out/{name}.json')
    short=lambda x:x['name'].split('.')[1]
    return {short(x):str(x.get('error')) for x in all_ if x['result'] not in ('Pass','Skip')},{short(x) for x in all_ if x['result']=='Pass'},[short(x) for x in all_ if x['result']=='Skip'],time.time()-t
f,good,skipped,s=tests('without'); print(f'WITHOUT: {len(good or [])} passed, {"nothing ran" if f is None else list(f)}, {len(skipped or [])} skipped, {s:.0f} s',flush=True); bad+=f is None or bool(f) or not good
for k in d['faults']:
    what=open(f'faults/{k}.txt',encoding='utf-8').read().strip(); subprocess.run(['git','apply',f'faults/{k}.patch'],check=True)
    f,n,_,s=tests(k); subprocess.run(['git','apply','-R',f'faults/{k}.patch'],check=True)
    if f is None: print(f'{k} NOT RUN (does it compile?) {what}',flush=True); bad+=1; continue
    new={x:e for x,e in f.items() if x in (good or ())}; print(f'{k} {"SEEN" if new else "NOT SEEN"} ({what}), {len(n)} passed, {s:.0f} s',flush=True); bad+=not new
    for x,e in new.items(): print(f'     {x}: {e[:260]}'.replace('\n',' '),flush=True)
    if not new and skipped: print('     skipped here: '+', '.join(skipped),flush=True)
print('RESULTS:','every fault was seen' if not bad else f'{bad} to look at'); sys.exit(1 if bad else 0)
