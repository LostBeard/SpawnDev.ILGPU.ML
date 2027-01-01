using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary><see cref="DeviceRoom"/>: how much of a device a page can use, found from the time that reading takes.</summary>
public abstract partial class MLTestBase
{
    /// <param name="ms">The milliseconds a read of a whole part takes: by the parts there (a quarter counts 0.25), the part that is read, and the reads before this one.</param>
    /// <param name="room">The device refuses more parts than this.</param>
    private sealed class FakeParts(Func<double, int, int, double> ms, double room = double.MaxValue) : DeviceRoom.IParts
    {
        public readonly List<double> Sizes = new(); public int Reads; public double Most;
        public Task<bool> AddAsync(bool quarter) { double size = quarter ? 0.25 : 1; if (Sizes.Sum() + size > room) return Task.FromResult(false); Sizes.Add(size); Most = Math.Max(Most, Sizes.Sum()); return Task.FromResult(true); }
        public void Remove() => Sizes.RemoveAt(Sizes.Count - 1);
        public Task<double> ReadAsync(int part) => Task.FromResult(ms(Sizes.Sum(), part, Reads++) * Sizes[part]);
    }

    /// <summary>A card with room for <paramref name="room"/> parts that moves out what was not used for the longest time, as Chrome does on Windows, and counts it.</summary>
    private sealed class FakeCard(double room) : DeviceRoom.IParts
    {
        public readonly List<(double Size, bool There, long Used)> Parts = new(); public double MovedOut; private long _now;
        private void Bring(int part)
        {
            while (Parts.Where((p, i) => p.There && i != part).Sum(p => p.Size) + Parts[part].Size > room)
            {
                int oldest = -1; for (int i = 0; i < Parts.Count; i++) if (i != part && Parts[i].There && (oldest < 0 || Parts[i].Used < Parts[oldest].Used)) oldest = i;
                MovedOut += Parts[oldest].Size; Parts[oldest] = Parts[oldest] with { There = false };
            }
            Parts[part] = (Parts[part].Size, true, ++_now);
        }
        public Task<bool> AddAsync(bool quarter) { Parts.Add((quarter ? 0.25 : 1, false, 0)); Bring(Parts.Count - 1); return Task.FromResult(true); }
        public void Remove() => Parts.RemoveAt(Parts.Count - 1);
        public Task<double> ReadAsync(int part) { bool there = Parts[part].There; Bring(part); return Task.FromResult((there ? 2.6 : 39) * Parts[part].Size); }
    }

    /// <summary>
    /// What the search moves out of the card on its way: on a full one every part that is read pushes out the next, so reading them all would send the whole card through the memory of the PC, 12 GB of it with a 12 GB card. A few parts must do,
    /// the edge is found all the same, and at the end everything is back on the card.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task DeviceRoom_MovesLittleOutOfTheCard() => await RunTest(async accelerator =>
    {
        foreach (var (room, most, parts) in new[] { (20.3, 32, 20.25), (20.9, 32, 20.75), (6.0, 32, 6.0), (1.6, 8, 1.5), (47.55, 64, 47.5), (12.2, 12, 12.0) })
        {
            var card = new FakeCard(room); var found = await DeviceRoom.FindAsync(card, most); double got = found.Parts + found.Quarters / 4.0;
            if (got != parts || found.Full != parts < most) throw new Exception($"room for {room}: {got} parts, full: {found.Full}; expected {parts}");
            if (card.MovedOut > 2 * (DeviceRoom.SlowInARow + 1)) throw new Exception($"room for {room}: {card.MovedOut} parts were moved out of the card");
            if (card.Parts.Any(p => !p.There)) throw new Exception($"room for {room}: {card.Parts.Count(p => !p.There)} parts are still outside");
        }
        await Task.CompletedTask;
    });

    /// <summary>
    /// The search on devices that behave as measured (RTX 2060, parts of 1 GB: one slow part at 10, all slow from 11 on), with a card that is faster beside its bus and one that is slower, with room for everything, with a device
    /// that does say no, and with pauses that have nothing to do with memory: those must not end it. The edge is found to a quarter of a part, and never more than one part too many is asked for.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task DeviceRoom_StopsWhereReadingGetsSlow() => await RunTest(async accelerator =>
    {
        async Task Case(string what, FakeParts device, int most, double parts, bool full)
        {
            var found = await DeviceRoom.FindAsync(device, most); double got = found.Parts + found.Quarters / 4.0;
            if (got != parts || found.Full != full) throw new Exception($"{what}: {got} parts, full: {found.Full}; expected {parts}, {full} ({found.One:F1} ms a part, the slowest {found.Slowest:F1})");
            if (device.Most > Math.Floor(parts) + (full ? 1 : 0) || device.Sizes.Sum() != parts) throw new Exception($"{what}: up to {device.Most} parts were allocated for {parts}, {device.Sizes.Sum()} are left");
        }
        // between 9.3 and 10.5 parts one is moved out, behind that all are
        double Measured(double count, int part) => count <= 9.3 ? 5.1 : count <= 10.5 ? part == 3 ? 78.5 : 5.1 : 370;
        await Case("RTX 2060", new((n, p, _) => Measured(n, p)), 16, 9.25, true);
        await Case("RTX 2060, less wanted", new((n, p, _) => Measured(n, p)), 9, 9, false);
        await Case("the first slow round is the full one", new((n, _, _) => n <= 7 ? 2.6 : 39), 24, 7, true);
        await Case("a quarter that is slow itself", new((n, p, _) => n == 7.75 && p == 9 || n >= 8 && p == 7 ? 39 : 2.6), 24, 7.5, true);
        await Case("a fast card on a fast bus", new((n, p, _) => n > 40 && p == 0 ? 9 : 0.4), 64, 40, true);
        await Case("a slow card", new((n, p, _) => n > 5.75 && p == 2 ? 40 : 6), 16, 5.75, true);
        await Case("room for everything", new((_, _, _) => 5), 12, 12, false);
        await Case("the device says no", new((_, _, _) => 5, room: 4.6), 12, 4.5, true);
        await Case("the device says no at once", new((_, _, _) => 5, room: 0.9), 12, 0, true);
        await Case("one part wanted", new((_, _, _) => 5), 1, 1, false);
        await Case("the first reads are slow", new((_, _, read) => read < 3 ? 60 : 5), 8, 8, false);
        await Case("a pause now and then", new((_, _, read) => read % 37 == 36 ? 80 : 5), 8, 8, false);
        await Case("three pauses in one round, not in a row", new((_, _, read) => read is 200 or 205 or 210 ? 80 : 5), 24, 24, false);        // the reads 194 to 213 are the first round with 20 parts
        await Case("a pause now and then, and full", new((n, p, read) => read % 37 == 36 ? 80 : Measured(n, p)), 16, 9.25, true);
        // in bytes; and a need that ends within the part that did not fit as a whole, but within its first quarter, is met
        const long Part = 512L << 20; var wanted = await DeviceRoom.MeasureAsync(new FakeParts((n, p, _) => Measured(n, p)), 16 * Part, Part); var met = await DeviceRoom.MeasureAsync(new FakeParts((n, p, _) => Measured(n, p)), 9 * Part + Part / 8, Part);
        if (wanted.Bytes != 9 * Part + Part / 4 || !wanted.Full || met.Bytes != wanted.Bytes || met.Full) throw new Exception($"9.25 parts of {Part} bytes are there: {wanted} for 16, {met} for 9.125");
        // what was moved out comes back slowly once, after the part too many is given back
        bool wasFull = false; await Case("one is still on its way back", new((n, p, _) => { if (n >= 7) { wasFull = true; return p == 1 ? 39 : 2.6; } if (wasFull && p == 1) { wasFull = false; return 39; } return 2.6; }), 24, 6.75, true);
    });

    /// <summary>
    /// On the device: the kernel reads every value of a part (a value put at its beginning, in it, or at its end is found; else nothing is written), the measuring asks for no more than is needed and gives everything back.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task DeviceRoom_ReadsAllOfAPart_AndGivesItBack() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);      // every thread may write the one result
        await accelerator.SynchronizeAsync(); long before = accelerator.AllocatedDeviceBytes; const int Bytes = 1 << 20;
        using (var parts = new DeviceRoom.DeviceParts(accelerator, Bytes))
        {
            if (parts.Bytes != Bytes) throw new Exception($"a part has {parts.Bytes} bytes");
            for (int i = 0; i < 3; i++) if (!await parts.AddAsync()) throw new Exception("no memory for 3 MB");
            foreach (int at in new[] { -1, 0, 12345, Bytes / 8, Bytes / 4 - 1 })
            {
                parts.Sink.MemSetToZero(); if (at >= 0) parts.Part(1).SubView(at, 1).CopyFromCPU(new[] { DeviceRoom.DeviceParts.Never });
                for (int p = 0; p < 3; p++)
                {
                    double ms = await parts.ReadAsync(p); int got = (await parts.Sink.CopyToHostAsync<int>())[0], want = at >= 0 && p >= 1 ? DeviceRoom.DeviceParts.Never : 0;
                    if (got != want) throw new Exception($"value {at} of part 1: after reading part {p} the result is {got}, expected {want}"); if (!(ms > 0)) throw new Exception($"{ms} ms");
                }
                if (at >= 0) parts.Part(1).SubView(at, 1).CopyFromCPU(new[] { 0 });
            }
            // a quarter: the value at its end is found too
            if (!await parts.AddAsync(quarter: true) || parts.Part(3).Length != Bytes / 16) throw new Exception($"a quarter of a part has {parts.Part(3).Length} values");
            parts.Sink.MemSetToZero(); parts.Part(3).SubView(Bytes / 16 - 1, 1).CopyFromCPU(new[] { DeviceRoom.DeviceParts.Never }); await parts.ReadAsync(3);
            if ((await parts.Sink.CopyToHostAsync<int>())[0] != DeviceRoom.DeviceParts.Never) throw new Exception("the last value of a quarter was not read");
            long with = accelerator.AllocatedDeviceBytes; parts.Remove(); if (with - accelerator.AllocatedDeviceBytes != Bytes / 4) throw new Exception($"{with - accelerator.AllocatedDeviceBytes} bytes came back with a quarter of {Bytes}");
            await accelerator.SynchronizeAsync();
        }
        var found = await DeviceRoom.MeasureAsync(accelerator, 7 * (long)Bytes / 2, Bytes, default); await accelerator.SynchronizeAsync();
        if (found.Bytes % (Bytes / 4) != 0 || found.Bytes > 4 * Bytes || found.Full != (found.Bytes < 7 * (long)Bytes / 2)) throw new Exception($"3.5 MB wanted: {found}");
        if (accelerator.AllocatedDeviceBytes != before) throw new Exception($"{accelerator.AllocatedDeviceBytes - before} bytes were not given back");
        Console.WriteLine($"[DeviceRoom] {accelerator.AcceleratorType}: {found}");
    });

    // On WebGPU a pool leaves 1/16 of the budget free (ExpertStore.ReserveBytes). With this budget that is the most it leaves, 1 GB, so that Reserve - PoolRest is what it leaves beside it
    private const long LargeBudget = 1L << 40;
    private static long PoolRest(Accelerator accelerator) => accelerator.AcceleratorType == AcceleratorType.WebGPU ? 1L << 30 : 0;
    /// <summary>The budget of which <paramref name="held"/> bytes are left when that is taken off.</summary>
    private static long BudgetFor(Accelerator accelerator, long held) => accelerator.AcceleratorType == AcceleratorType.WebGPU ? held * 16 / 15 + 1 : held;

    /// <summary>
    /// What an automatic pool leaves free. In a browser 1/16 of the budget, at most 1 GB, and nothing for a prompt, except in WebKit; before anything is measured 1/16 of the model's weights. Elsewhere 1/16 of the device and all the model works with.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task DeviceRoom_WhatAPoolLeavesFree() => await RunTest(async accelerator =>
    {
        var (bytes, _) = await LoadQwen4Tiny(); using var stream = new MemoryStream(bytes); var model = await GGUFParser.ParseHeaderAsync(stream); model.SourceStream = stream; var graph = GGUFGraphBuilder.BuildGraph(model).Graph;
        const long GB = 1L << 30; const int Context = 8192; const KVCachePrecision Kv = KVCachePrecision.BF16; long? before = accelerator.DeviceMemoryBudgetBytes; bool? webKit = DeviceRoom.WebKit; bool browser = accelerator.AcceleratorType == AcceleratorType.WebGPU;
        long work = ExpertStore.WorkBytes(graph, model, Context, Kv, out long kvWanted, out long prompt);
        // keys and values: what a cache of this length holds once a step has gone through it, its conversion scratch included where it has one
        var (heads, dims) = GGUFGraphBuilder.GetKvCacheGeometry(model); long stores = 0, widest = 0; for (int l = 0; l < heads.Length; l++) { long keys = 2L * heads[l] * dims[l] * Context; stores += 2 * keys; widest = Math.Max(widest, keys); }
        long scratch = OperatingSystem.IsBrowser() || !GGUFDecodeKVCache.StraightToStores ? widest : 0; if (kvWanted != stores + scratch) throw new Exception($"keys and values: {kvWanted} bytes, expected {stores} and {scratch} for the conversion");
        // a prompt: 48 rows of the model's width for 1,024 tokens, and the residuals of three more parts that wait
        long width = 4 * model.EmbeddingLength, rows = width * 48 * 1024, waiting = prompt - rows; if (waiting < 2 * width * 3 * 1024 || waiting % (width * 3 * 1024) != 0) throw new Exception($"a prompt takes {prompt} bytes, {rows} of them for its rows");
        try
        {
            foreach (bool inWebKit in new[] { false, true })
            foreach (var (budget, rest) in new (long?, long)[] { (8 * GB, GB / 2), (10112L << 20, 632L << 20), (16 * GB, GB), (24 * GB, GB), (null, ExpertStore.WholeBytes(graph, model) / 16) })
            {
                DeviceRoom.WebKit = inWebKit; accelerator.DeviceMemoryBudgetBytes = budget; long got = ExpertStore.ReserveBytes(accelerator, graph, model, Context, Kv, out long kv), want = browser ? rest + work - (inWebKit ? 0 : prompt) : Math.Min(accelerator.MemorySize / 16, GB) + work;
                if (got != want || kv != kvWanted) throw new Exception($"a budget of {budget?.ToString() ?? "none"}: {got} bytes stay free, {kv} of them for keys and values; expected {want} and {kvWanted}");
            }
        }
        finally { accelerator.DeviceMemoryBudgetBytes = before; DeviceRoom.WebKit = webKit; }
    });

    /// <summary>
    /// A browser loads a mixture-of-experts model without a pool size: room for all of it leaves every expert on the device and sets no budget; less room becomes the budget, and the pool takes what the rest of the model leaves.
    /// A second model finds the budget and nothing is measured again; a given size measures nothing.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task DeviceRoom_DecidesTheExpertPool() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("measured on WebGPU only: elsewhere the device says what is free, or the experts stay on it");
        var (bytes, _) = await LoadQwen4Tiny(); long? budget = accelerator.DeviceMemoryBudgetBytes; long least = DeviceRoom.Least; int asked = 0; long need = 0; long? room = null;
        async Task<InferenceSession> Load(long? size = null) { using var stream = new MemoryStream(bytes); return await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, expertCacheBytes: size); }
        try
        {
            accelerator.DeviceMemoryBudgetBytes = null; DeviceRoom.Least = 1;
            DeviceRoom.Instead = (_, n) => { asked++; need = n; return Task.FromResult(room is long r ? new DeviceRoom.Found(r, true, 5, 80) : new DeviceRoom.Found(n, false, 5, 5)); };
            long slot, rest, reserve;
            using (var given = await Load(1 << 28)) { await accelerator.SynchronizeAsync(); slot = given.Experts!.SlotBytes; rest = given.DeviceBytes - given.Experts.DeviceBytes; }
            if (asked != 0) throw new Exception("a given pool size, yet the device was measured");
            accelerator.DeviceMemoryBudgetBytes = LargeBudget; using (var given = await Load(1 << 28)) reserve = given.Experts!.Reserve - PoolRest(accelerator);
            await accelerator.SynchronizeAsync(); accelerator.DeviceMemoryBudgetBytes = null;
            using (var all = await Load())
            {
                if (asked != 1 || need < reserve + 20 * slot || need > reserve + 2 * (rest + 24 * slot)) throw new Exception($"asked {asked} times, for {need} bytes; the model has {rest} and 24 experts of {slot}, and {reserve} are to stay free");
                if (all.Experts != null || accelerator.DeviceMemoryBudgetBytes != null) throw new Exception($"room for everything, yet a pool: {all.Experts != null}, a budget: {accelerator.DeviceMemoryBudgetBytes}");
            }
            await accelerator.SynchronizeAsync(); using var pageHas = accelerator.Allocate1D<byte>(3 << 20);      // what the page holds already is not room for the model, but part of the budget
            long allocated = accelerator.AllocatedDeviceBytes; if (allocated < 3 << 20) throw new Exception($"{allocated} bytes allocated, with 3 MB of the test's own"); room = BudgetFor(accelerator, allocated + reserve + rest + 5 * slot + slot / 2) - allocated;
            using (var tight = await Load())
            {
                if (asked != 2 || tight.Experts?.Slots != 5) throw new Exception($"asked {asked} times, {tight.Experts?.Slots.ToString() ?? "no pool, all"} slots; there was room for 5");
                if (accelerator.DeviceMemoryBudgetBytes is not long set || Math.Abs(set - allocated - room.Value) > slot / 2) throw new Exception($"the budget is {accelerator.DeviceMemoryBudgetBytes}, with {allocated} allocated and room for {room}");
            }
            await accelerator.SynchronizeAsync();
            using (var again = await Load()) if (asked != 2 || again.Experts?.Slots != 5) throw new Exception($"the second model: asked {asked} times, {again.Experts?.Slots.ToString() ?? "no pool, all"} slots");
        }
        finally { DeviceRoom.Instead = null; DeviceRoom.Least = least; accelerator.DeviceMemoryBudgetBytes = budget; }
    });

    /// <summary>
    /// WebKit (Safari, and every browser on an iPhone or iPad) ends a page that takes too much device memory, and reading is fast until then, so the limit there is given and not measured. First who is WebKit, by the names the browsers give; then a device with
    /// room for everything, of which a loader takes only what WebKit allows, what the page holds already counted in.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task DeviceRoom_StaysBelowWhereWebKitEndsThePage() => await RunTest(async accelerator =>
    {
        const string Mac = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/", Phone = "Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) ";
        foreach (var (name, agent, want) in new (string, string?, bool)[]
        {
            ("Safari on a Mac", Mac + "605.1.15 (KHTML, like Gecko) Version/27.0 Safari/605.1.15", true), ("Safari on an iPhone", Phone + "Version/26.0 Mobile/15E148 Safari/604.1", true), ("Chrome on an iPhone", Phone + "CriOS/159.0.0.0 Mobile/15E148 Safari/604.1", true),
            ("Chrome on a Mac", Mac + "537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36", false), ("Edge", Mac + "537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36 Edg/159.0.0.0", false),
            ("Firefox", "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:159.0) Gecko/20100101 Firefox/159.0", false), ("no name", null, false),
        }) if (DeviceRoom.IsWebKit(agent) != want) throw new Exception($"{name}: taken for WebKit: {!want}");
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) return;

        var (bytes, _) = await LoadQwen4Tiny(); long? budget = accelerator.DeviceMemoryBudgetBytes; long least = DeviceRoom.Least, most = DeviceRoom.WebKitMost, asked = -1; bool? webKit = DeviceRoom.WebKit;
        async Task<InferenceSession> Load(long? size = null) { using var stream = new MemoryStream(bytes); return await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, expertCacheBytes: size); }
        try
        {
            DeviceRoom.WebKit = true; DeviceRoom.Least = 1; DeviceRoom.Instead = (_, n) => { asked = n; return Task.FromResult(new DeviceRoom.Found(n + (1 << 20), false, 5, 5)); };       // whole parts: more than was asked for
            long slot, rest, reserve; accelerator.DeviceMemoryBudgetBytes = LargeBudget;
            using (var given = await Load(1 << 28)) { await accelerator.SynchronizeAsync(); slot = given.Experts!.SlotBytes; rest = given.DeviceBytes - given.Experts.DeviceBytes; reserve = given.Experts.Reserve - PoolRest(accelerator); }
            await accelerator.SynchronizeAsync(); accelerator.DeviceMemoryBudgetBytes = null; using var pageHas = accelerator.Allocate1D<byte>(3 << 20); long allocated = accelerator.AllocatedDeviceBytes;
            DeviceRoom.WebKitMost = BudgetFor(accelerator, allocated + reserve + rest + 5 * slot + slot / 2);
            // nothing is tried out on the device, whatever is needed: what fits sets no budget, and of more (this tiny model needs less than its own limit here) what WebKit leaves is the answer
            long left = DeviceRoom.WebKitMost - allocated; var fits = await DeviceRoom.LimitAsync(accelerator, left);
            if (asked != -1 || fits != new DeviceRoom.Found(left, false, 0, 0) || accelerator.DeviceMemoryBudgetBytes != null) throw new Exception($"exactly what is left: asked for {asked} bytes and found {fits}, the budget {accelerator.DeviceMemoryBudgetBytes}");
            var limited = await DeviceRoom.LimitAsync(accelerator, 1L << 30);
            if (asked != -1 || limited != new DeviceRoom.Found(left, true, 0, 0)) throw new Exception($"asked for {asked} bytes and found {limited}, with {allocated} allocated of {DeviceRoom.WebKitMost}");
            if (accelerator.DeviceMemoryBudgetBytes != DeviceRoom.WebKitMost) throw new Exception($"the budget is {accelerator.DeviceMemoryBudgetBytes?.ToString() ?? "none"}, WebKit allows {DeviceRoom.WebKitMost}");
            using (var tight = await Load())
            {
                if (asked != -1) throw new Exception("the limit is known, yet the device was asked again");
                if (tight.Experts?.Slots != 5) throw new Exception($"{tight.Experts?.Slots.ToString() ?? "no pool, all"} slots; there was room for 5");
            }
            await accelerator.SynchronizeAsync();

            // an iPhone and an iPad give less than a Mac, and a model below the size that is worth measuring is compared there too; one with nothing that could stay out of the device never is
            DeviceRoom.WebKitMost = most; DeviceRoom.Least = least;
            foreach (var (device, mb) in new[] { (WebKitDevice.Phone, 980L), (WebKitDevice.SmallTablet, 1630L), (WebKitDevice.Tablet, 2920L), (WebKitDevice.Mac, 5504L), (WebKitDevice.None, 5504L) })
            {
                WebKitDevices.Instead = device; accelerator.DeviceMemoryBudgetBytes = null; long there = (mb << 20) - accelerator.AllocatedDeviceBytes; var over = await DeviceRoom.LimitAsync(accelerator, there + 1);
                if (asked != -1 || over != new DeviceRoom.Found(there, true, 0, 0) || accelerator.DeviceMemoryBudgetBytes != mb << 20) throw new Exception($"{device}: found {over}, the budget {accelerator.DeviceMemoryBudgetBytes}, not {mb} MB");
                accelerator.DeviceMemoryBudgetBytes = null; if (await DeviceRoom.LimitAsync(accelerator, 0) != null || accelerator.DeviceMemoryBudgetBytes != null) throw new Exception($"{device}: a model without experts was given a budget");
            }
            WebKitDevices.Instead = null; DeviceRoom.Least = 1;

            // the page holds more than that already; and in another browser all of it is asked for
            accelerator.DeviceMemoryBudgetBytes = null; DeviceRoom.WebKitMost = 1; var none = await DeviceRoom.LimitAsync(accelerator, 1L << 30);
            if (asked != -1 || none is not { Bytes: 0, Full: true }) throw new Exception($"no room left in WebKit: asked for {asked}, found {none}");
            accelerator.DeviceMemoryBudgetBytes = null; DeviceRoom.WebKit = false; var all = await DeviceRoom.LimitAsync(accelerator, 1L << 30);
            if (asked != 1L << 30 || all is not { Full: false } || accelerator.DeviceMemoryBudgetBytes != null) throw new Exception($"another browser: asked for {asked}, found {all}, the budget {accelerator.DeviceMemoryBudgetBytes}");
        }
        finally { DeviceRoom.Instead = null; WebKitDevices.Instead = null; DeviceRoom.Least = least; DeviceRoom.WebKitMost = most; DeviceRoom.WebKit = webKit; accelerator.DeviceMemoryBudgetBytes = budget; }
    });
}
