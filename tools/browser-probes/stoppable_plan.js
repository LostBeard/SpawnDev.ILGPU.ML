// A recorded WebGPU step that can stop on the card and go on where it stopped (Lore, 2026-12-23; meant for SpawnDev.ILGPU's webgpuDispatchPlan.js, tested by stoppable_plan_test.js).
//
// A plan is ilgpuWebGPUPlan's flat array of 7-element records: [0, pipeline, bindGroup, x, y, z, submitAfter] dispatch, [1, src, srcOffset, dst, dstOffset, size, 0] copy, [2, buffer, offset, size, 0, 0, 0] clear.
// Some of its dispatches are ROUTERS: they may write another number than 0xFFFFFFFF into one word (stepBuffer + stepOffset), and then nothing behind them may change anything, until the host has put the word back and
// goes on from that router. Why not indirect dispatches with a count of 0: Chrome checks each one with work of its own, 38 ms for 1,200 (stop_probe.js); a check at each program's start costs about 1 ms.
//
// So behind the first router every program is its twin with `if (stop) return` first, in a bind group of its own (group 1, a uniform buffer: no kernel comes nearer to the limit of storage buffers), and copies and clears,
// which cannot stop, become small programs with the same check.
(() => {
    const GO = 0xFFFFFFFF, WG = 256, MAXX = 65535, SLOT = 256;
    const codes = new WeakMap(), pipes = new WeakMap(), groups = new WeakMap(), kept = new WeakSet();
    const api = {
        // Remembers from now on what each pipeline and bind group of the device was made of. Call it before the kernels are built: a plan with others cannot be made stoppable.
        keepSources(device) {
            if (kept.has(device)) return; kept.add(device);
            const wrap = (name, note) => { const f = device[name].bind(device); device[name] = d => { const r = f(d); if (r && typeof r.then === 'function') return r.then(x => { note(x, d); return x; }); note(r, d); return r; }; };
            const pipe = (p, d) => { pipes.set(p, { code: codes.get(d.compute.module), entryPoint: d.compute.entryPoint, constants: d.compute.constants, label: d.label }); };
            wrap('createShaderModule', (m, d) => codes.set(m, d.code)); wrap('createComputePipeline', pipe); wrap('createComputePipelineAsync', pipe);
            wrap('createBindGroup', (g, d) => groups.set(g, Array.from(d.entries, e => ({ binding: e.binding, resource: e.resource }))));
        },
        // The WGSL with the check as the entry function's first statement.
        guarded(code, entryPoint) {
            const at = new RegExp('\\bfn\\s+' + (entryPoint || 'main').replace(/\$/g, '\\$') + '\\s*\\(').exec(code); if (!at) throw new Error(`no entry function '${entryPoint}'`);
            let i = at.index + at[0].length, depth = 1; for (; depth > 0; i++) { if (i >= code.length) throw new Error('the entry function has no end of its parameters'); if (code[i] === '(') depth++; else if (code[i] === ')') depth--; }
            const body = code.indexOf('{', i); if (body < 0) throw new Error('the entry function has no body');
            // declarations may stand in any order, but directives (enable, requires, diagnostic) come before all of them: the new one goes to the end
            return code.slice(0, body + 1) + ` if (ilgpu_stop.x != ${GO}u) { return; } ` + code.slice(body + 1) + '\n@group(1) @binding(0) var<uniform> ilgpu_stop : vec4<u32>;\n';
        },
        // routers: the entry numbers of the router dispatches, ascending. Rejects when a program's source is not known. The plan's own objects stay as they are, and it can still be replayed the plain way.
        async makeStoppable(device, plan, stepBuffer, stepOffset, routers) { const { wanted, finish } = api._prepare(device, plan, stepBuffer, stepOffset, routers, false); await Promise.all(wanted); return finish(); },
        // The same at once: the browser then compiles while the first step waits.
        makeStoppableNow(device, plan, stepBuffer, stepOffset, routers) { return api._prepare(device, plan, stepBuffer, stepOffset, routers, true).finish(); },
        _prepare(device, plan, stepBuffer, stepOffset, routers, now) {
            const n = plan.length / 7, first = routers[0], isRouter = new Set(routers), limit = device.limits.maxStorageBufferBindingSize, U = GPUBufferUsage;
            for (const r of routers) if (plan[r * 7] !== 0) throw new Error(`router entry ${r} is not a dispatch`);
            const word = device.createBuffer({ label: 'ilgpu-stop', size: 16, usage: U.UNIFORM | U.COPY_DST }), twins = new Map(), wanted = [];
            const twin = (key, code, entryPoint, constants, label) => {
                let t = twins.get(key); if (t) return t; t = { pipeline: null, stop: null }; twins.set(key, t);
                const compute = { module: device.createShaderModule({ code }), entryPoint }; if (constants) compute.constants = constants;
                const have = p => { t.pipeline = p; t.stop = device.createBindGroup({ layout: p.getBindGroupLayout(1), entries: [{ binding: 0, resource: { buffer: word } }] }); };
                if (now) have(device.createComputePipeline({ layout: 'auto', compute, label })); else wanted.push(device.createComputePipelineAsync({ layout: 'auto', compute, label }).then(have)); return t;
            };
            const head = '@group(0) @binding(0) var<uniform> p : vec4<u32>; @group(1) @binding(0) var<uniform> ilgpu_stop : vec4<u32>;', main = `@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g : vec3<u32>) { if (ilgpu_stop.x != ${GO}u) { return; } let i = g.x + g.y * ${MAXX * WG}u; if (i < p.z)`;
            const COPY = `${head} @group(0) @binding(1) var<storage, read> a : array<u32>; @group(0) @binding(2) var<storage, read_write> b : array<u32>; ${main} { b[p.y + i] = a[p.x + i]; } }`;
            const CLEAR = `${head} @group(0) @binding(2) var<storage, read_write> b : array<u32>; ${main} { b[p.y + i] = 0u; } }`;
            // a copy or clear binds the whole buffer, so that a patched offset stays inside; a larger buffer only its part, and its offset cannot be patched
            const windowOf = (buffer, offset, size) => { if (buffer.size <= limit) return { offset: 0, size: buffer.size, whole: true }; const o = Math.floor(offset / 256) * 256; return { offset: o, size: Math.min(buffer.size - o, Math.ceil((offset + size - o) / 4) * 4), whole: false }; };
            let slots = 0; for (let e = first + 1; e < n; e++) if (plan[e * 7] !== 0) slots++;
            const params = device.createBuffer({ label: 'ilgpu-stoppable-copies', size: Math.max(1, slots) * SLOT, usage: U.UNIFORM | U.COPY_DST }), values = new Uint32Array(Math.max(1, slots) * SLOT / 4), ops = new Array(n), later = []; let slot = 0;
            for (let e = 0; e < n; e++) {
                const i = e * 7, tag = plan[i];
                if (e < first) { ops[e] = tag === 0 ? { t: null, pipeline: plan[i + 1], group: plan[i + 2], x: plan[i + 3], y: plan[i + 4], z: plan[i + 5], end: plan[i + 6] === 1 } : null; continue; }
                if (tag === 0) {
                    const made = pipes.get(plan[i + 1]), entries = groups.get(plan[i + 2]); if (!made || made.code === undefined || !entries) throw new Error(`entry ${e} (${plan[i + 1].label || 'no label'}): its ${made && made.code !== undefined ? 'bindings are' : 'source is'} not known, keepSources came too late`);
                    const t = twin(plan[i + 1], api.guarded(made.code, made.entryPoint), made.entryPoint, made.constants, made.label), op = { t, pipeline: null, group: null, x: plan[i + 3], y: plan[i + 4], z: plan[i + 5], end: plan[i + 6] === 1 };
                    ops[e] = op; later.push(() => { op.group = device.createBindGroup({ layout: t.pipeline.getBindGroupLayout(0), entries }); });
                } else {
                    const copy = tag === 1, src = copy ? plan[i + 1] : null, dst = copy ? plan[i + 3] : plan[i + 1], so = copy ? plan[i + 2] : 0, to = copy ? plan[i + 4] : plan[i + 2], size = copy ? plan[i + 5] : (plan[i + 3] ?? dst.size - to), words = size / 4;
                    if (!(dst.usage & U.STORAGE) || src && !(src.usage & U.STORAGE)) throw new Error(`entry ${e}: a ${copy ? 'copy' : 'clear'} of a buffer that no program can bind`);
                    const t = copy ? twin('copy', COPY, 'main', null, 'ilgpu-copy') : twin('clear', CLEAR, 'main', null, 'ilgpu-clear'), a = src ? windowOf(src, so, size) : null, b = windowOf(dst, to, size);      // WebGPU has no copy within one buffer
                    const at = slot++ * SLOT, k = at / 4; values[k] = a ? (so - a.offset) / 4 : 0; values[k + 1] = (to - b.offset) / 4; values[k + 2] = words;
                    const count = Math.ceil(words / WG), op = { t, pipeline: null, group: null, x: Math.min(count, MAXX), y: Math.ceil(count / MAXX), z: 1, end: false, at, whole: b.whole, copy, size, room: dst.size }; ops[e] = op;
                    later.push(() => { const entries = [{ binding: 0, resource: { buffer: params, offset: at, size: 16 } }, { binding: 2, resource: { buffer: dst, offset: b.offset, size: b.size } }]; if (a) entries.push({ binding: 1, resource: { buffer: src, offset: a.offset, size: a.size } }); op.group = device.createBindGroup({ layout: t.pipeline.getBindGroupLayout(0), entries }); });
                }
            }
            device.queue.writeBuffer(params, 0, values);
            return { wanted, finish() { for (const f of later) f(); for (const op of ops) if (op && op.t) op.pipeline = op.t.pipeline; return { plan, ops, first, isRouter, stepBuffer, stepOffset, word, params, programs: twins.size, copies: slot }; } };
        },
        // Encodes and submits the step from entry `from` (0, or the router it stopped at). Whether it ran to the end is in the step word, which the host reads and puts back to 0xFFFFFFFF before it goes on.
        replayStoppable(device, s, from, maxPassesPerSubmit) {
            const cap = maxPassesPerSubmit > 0 ? maxPassesPerSubmit : 0x7fffffff, n = s.ops.length; let enc = device.createCommandEncoder(), pass = null, pipeline = null, stop = null, count = 0;
            const close = () => { if (pass !== null) { pass.end(); pass = null; pipeline = stop = null; } }, flush = () => { close(); device.queue.submit([enc.finish()]); count = 0; };
            const take = () => { close(); enc.copyBufferToBuffer(s.stepBuffer, s.stepOffset, s.word, 0, 4); };      // the word as the checks read it
            take();
            for (let e = from; e < n; e++) {
                const op = s.ops[e];
                if (op === null) { close(); const i = e * 7, p = s.plan; if (p[i] === 1) enc.copyBufferToBuffer(p[i + 1], p[i + 2], p[i + 3], p[i + 4], p[i + 5]); else enc.clearBuffer(p[i + 1], p[i + 2], p[i + 3]); continue; }
                if (pass === null) pass = enc.beginComputePass(); if (op.pipeline !== pipeline) { pass.setPipeline(op.pipeline); pipeline = op.pipeline; } if (op.t !== null && op.t.stop !== stop) { pass.setBindGroup(1, op.t.stop); stop = op.t.stop; }
                pass.setBindGroup(0, op.group); pass.dispatchWorkgroups(op.x, op.y, op.z); if (s.isRouter.has(e)) take();
                if (++count >= cap || op.end) { flush(); enc = device.createCommandEncoder(); }
            }
            flush(); return n - from;
        },
        // As patchCopyDst, for a stoppable plan and the plan it was made of.
        patchStoppableCopyDst(device, s, entryIndices, newDstOffsets) {
            for (let k = 0; k < entryIndices.length; k++) {
                const e = entryIndices[k], op = s.ops[e], to = newDstOffsets[k]; if (s.plan[e * 7] !== 1) throw new Error(`patchStoppableCopyDst: entry ${e} is not a copy`); s.plan[e * 7 + 4] = to; if (op === null) continue;
                if (!op.whole) throw new Error(`patchStoppableCopyDst: entry ${e} writes into a buffer too large to bind`); if (to < 0 || to % 4 || to + op.size > op.room) throw new Error(`patchStoppableCopyDst: entry ${e}: offset ${to}`);
                device.queue.writeBuffer(s.params, op.at + 4, new Uint32Array([to / 4]));
            }
        },
        destroyStoppable(s) { s.word.destroy(); s.params.destroy(); },

        // ── Until SpawnDev.ILGPU has this itself (5.4.97): its WebGPUDispatchPlan keeps the plan's array to itself, but hands it to ilgpuWebGPUPlan.replay and patchCopyDst. ──
        _next: null, _taken: null, _of: new Map(), _ids: 0,
        install() {
            const plans = globalThis.ilgpuWebGPUPlan; if (plans.stoppableInstalled) return; plans.stoppableInstalled = true; const replay = plans.replay, patch = plans.patchCopyDst;
            plans.replay = (device, plan, cap) => { const next = api._next; api._next = null; if (next === null) return replay.call(plans, device, plan, cap); if (next < 0) { api._taken = plan; return 0; } return api.replayStoppable(device, api._of.get(plan), next, cap); };
            plans.patchCopyDst = (plan, entries, offsets) => { patch.call(plans, plan, entries, offsets); const s = api._of.get(plan); if (s) api.patchStoppableCopyDst(s.device, s, entries, offsets); };
        },
        // The next replay call only leaves its plan here (-1), or runs the stoppable step from this entry.
        next(entry) { api._next = entry; },
        async makeOfTaken(device, stepBuffer, stepOffset, routers) { const plan = api._taken; api._taken = null; const s = await api.makeStoppable(device, plan, stepBuffer, stepOffset, Array.from(routers)); s.device = device; s.id = ++api._ids; api._of.set(plan, s); return s.id; },
        release(id) { for (const [plan, s] of api._of) if (s.id === id) { api._of.delete(plan); api.destroyStoppable(s); } },
    };
    globalThis.ilgpuStoppablePlan = api;
})();
