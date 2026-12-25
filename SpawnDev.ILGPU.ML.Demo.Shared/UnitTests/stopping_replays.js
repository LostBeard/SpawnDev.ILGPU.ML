// Test only: every replay of a recorded step stops at random places and goes on (makeStoppable of SpawnDev.ILGPU's webgpuDispatchPlan.js), without the code that replays knowing about it: only the first replay of a plan is an ordinary one, ready() waits for the programs before the next. Routers of the test's own are put into a copy of the plan; which of them find
// something missing is decided here, so the whole row of stops can be submitted at once, in order.
(() => {
    const plans = globalThis.ilgpuWebGPUPlan, GO = 0xFFFFFFFF; let own = null;
    globalThis.ilgpuStoppingReplays = {
        start(device, seed, every) {
            const replay = plans.replay, patch = plans.patchCopyDst, U = GPUBufferUsage, S = U.STORAGE | U.COPY_SRC | U.COPY_DST, stats = { plans: 0, ordinary: 0, replays: 0, stops: 0, programs: 0, copies: 0, entries: 0, routers: 0, patched: 0 }, made = new Map();
            const rnd = n => { seed = (Math.imul(seed, 1103515245) + 12345) >>> 0; return (seed >>> 8) % n; };
            const route = device.createComputePipeline({ layout: 'auto', compute: { entryPoint: 'main', module: device.createShaderModule({ code: '@group(0) @binding(0) var<storage, read_write> step: array<atomic<u32>>; @group(0) @binding(1) var<storage, read> missing: array<u32>; @group(0) @binding(2) var<uniform> b: vec4u; @compute @workgroup_size(1) fn main() { if (missing[b.x] != 0u) { atomicMin(&step[0], b.x); } }' }) } });
            const build = plan => {
                const n = plan.length / 7, step = device.createBuffer({ size: 16, usage: S }), missing = device.createBuffer({ size: 4 * Math.max(4, n), usage: S }), p = [], routers = [], where = [];
                for (let e = 0; e < n; e++) {
                    if (e === 1 || e > 1 && rnd(every) === 0) { const u = device.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST }); device.queue.writeBuffer(u, 0, new Uint32Array([routers.length, 0, 0, 0])); routers.push(p.length / 7); p.push(0, route, device.createBindGroup({ layout: route.getBindGroupLayout(0), entries: [step, missing, u].map((buffer, binding) => ({ binding, resource: { buffer } })) }), 1, 1, 1, 0); }
                    where.push(p.length / 7); for (let k = 0; k < 7; k++) p.push(plan[e * 7 + k]);
                }
                const m = { p, s: null, step, missing, routers, where, table: new Uint32Array(Math.max(4, n)), late: [] };
                m.ready = plans.makeStoppable(device, p, step, 0, routers).then(s => {
                    m.s = s; for (const [entries, offsets] of m.late) patch.call(plans, p, entries, offsets);      // what was patched while the programs were built
                    stats.plans++; stats.programs += s.programs; stats.copies += s.work.filter(w => w && w.values).length; stats.entries += n; stats.routers += routers.length;
                }); return m;
            };
            const of = plan => { let m = made.get(plan); if (!m) made.set(plan, m = build(plan)); return m; };
            plans.replay = (d, plan, cap, single) => {
                if (d !== device) return replay.call(plans, d, plan, cap, single); const m = of(plan); if (!m.s) { stats.ordinary++; return replay.call(plans, d, plan, cap, single); }
                m.table.fill(0); const gone = m.routers.map((_, b) => b).filter(() => rnd(3) === 0); gone.forEach(b => { m.table[b] = 1; });
                const tell = () => { device.queue.writeBuffer(m.missing, 0, m.table); device.queue.writeBuffer(m.step, 0, new Uint32Array([GO])); }; tell(); plans.replayStoppable(m.s, 0, cap); stats.replays++;
                for (const b of gone) { m.table[b] = 0; tell(); plans.replayStoppable(m.s, m.routers[b], cap); stats.stops++; } return plan.length / 7;
            };
            plans.patchCopyDst = (plan, entries, offsets) => {
                patch.call(plans, plan, entries, offsets); const m = of(plan), there = Array.from(entries, e => m.where[e]), to = Array.from(offsets);
                patch.call(plans, m.p, there, to); if (!m.s) m.late.push([there, to]); stats.patched += there.length;
            };
            own = { ready: () => Promise.all([...made.values()].map(m => m.ready)).then(all => all.length), stop() { plans.replay = replay; plans.patchCopyDst = patch; return JSON.stringify(stats); } }; return 0;
        },
        ready() { return own.ready(); },
        stop() { const o = own; own = null; return o ? o.stop() : ''; },
    };
})();
