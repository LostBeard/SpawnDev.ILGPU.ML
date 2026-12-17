"""Which shaders a demo page waits for: times every WebGPU pipeline the page builds, from its sample's click to the result.

    python pipeline_times.py <page url> <Chrome profile dir: new = first visit> '<css of the button to click>'

12-16: found the one 458 KB shader that cost /depth 26 of its first 27 seconds.
"""
import asyncio,json,subprocess,sys,time,urllib.request,websockets
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from demo_page_run import CHROME,Cdp
sys.stdout.reconfigure(encoding='utf-8',errors='replace')
url,profile,btn,runs=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]) if len(sys.argv)>4 else 1
HOOK=r"""(()=>{ if(!self.GPUDevice) return; const T=self.__pt=[]; const code=new WeakMap(); const now=()=>performance.now();
const csm=GPUDevice.prototype.createShaderModule; GPUDevice.prototype.createShaderModule=function(d){const m=csm.call(this,d); code.set(m,d.code||''); return m;};
const nm=d=>{const c=code.get(d.compute.module)||''; const k=/\/\/ Kernel: (\w+)/.exec(c); return [(k?k[1]:d.label||'?'),c.length];};
const a=GPUDevice.prototype.createComputePipelineAsync; GPUDevice.prototype.createComputePipelineAsync=function(d){const t=now(),n=nm(d); return a.call(this,d).then(p=>{T.push(['async',n[0],n[1],t,now()-t]);return p;});};
const s=GPUDevice.prototype.createComputePipeline; GPUDevice.prototype.createComputePipeline=function(d){const t=now(),n=nm(d); const p=s.call(this,d); const e=['sync',n[0],n[1],t,-1]; T.push(e);
 const self_=this; a.call(this,d).then(()=>{e[4]=now()-t;},()=>{}); return p;};
})();"""
async def main():
    c=subprocess.Popen([CHROME,f'--user-data-dir={profile}','--remote-debugging-port=9395','--remote-allow-origins=*','--no-first-run','--no-default-browser-check','--window-size=1200,1000','--disable-background-timer-throttling','--disable-renderer-backgrounding','--disable-backgrounding-occluded-windows','about:blank'])
    for _ in range(60):
        try: t=next(x for x in json.load(urllib.request.urlopen('http://127.0.0.1:9395/json',timeout=2)) if x['type']=='page'); break
        except Exception: await asyncio.sleep(.5)
    async with websockets.connect(t['webSocketDebuggerUrl'],max_size=None) as ws:
        d=Cdp(ws); await d.call('Runtime.enable'); await d.call('Page.enable'); await d.call('Page.addScriptToEvaluateOnNewDocument',source=HOOK)
        await d.call('Page.navigate',url=url)
        while not await d.eval(f"!!document.querySelector({json.dumps(btn)})"): await asyncio.sleep(.3)
        t0=await d.eval("performance.now()"); await d.eval(f"(document.querySelector({json.dumps(btn)}).click(),1)")
        ms=''
        for _ in range(240):
            await asyncio.sleep(.5); ms=await d.eval("((document.querySelector('.timer-ms')||{}).textContent||'').trim()")
            if ms and float(ms)>0: break
        await asyncio.sleep(2)
        T=json.loads(await d.eval("JSON.stringify(self.__pt||[])"))
        print(f'run {ms} ms; {len(T)} pipelines: {sum(x[0]=="async" for x in T)} async, {sum(x[0]=="sync" for x in T)} sync; WGSL {sum(x[2] for x in T)/1e6:.2f} MB')
        print(f'created between {min(x[3] for x in T)-t0:.0f} and {max(x[3] for x in T)-t0:.0f} ms after the click; last ready {max(x[3]+max(x[4],0) for x in T)-t0:.0f} ms')
        for x in sorted(T,key=lambda x:-x[4])[:16]: print(f'{x[4]:8.0f} ms  {x[0]:5} at {x[3]-t0:7.0f}  {x[2]/1000:7.0f} KB  {x[1]}')
        try: await d.call('Browser.close')
        except Exception: pass
    try: c.wait(timeout=15)
    except Exception: c.kill()
asyncio.run(main())
