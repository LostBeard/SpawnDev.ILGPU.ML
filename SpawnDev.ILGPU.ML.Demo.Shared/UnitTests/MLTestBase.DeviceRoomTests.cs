using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary><see cref="DeviceRoom"/>: how much of a device a page can use, found from the time that reading takes.</summary>
public abstract partial class MLTestBase
{
    /// <param name="ms">The milliseconds a read of a part takes: by the number of parts there, the part that is read, and the reads before this one.</param>
    private sealed class FakeParts(Func<int, int, int, double> ms, int refusesFrom = int.MaxValue) : DeviceRoom.IParts
    {
        public int Count, Reads;
        public Task<bool> AddAsync() { if (Count + 1 >= refusesFrom) return Task.FromResult(false); Count++; return Task.FromResult(true); }
        public Task<double> ReadAsync(int part) => part < Count ? Task.FromResult(ms(Count, part, Reads++)) : throw new Exception($"part {part} of {Count} was read");
    }

    /// <summary>
    /// The search on devices that behave as measured (RTX 2060, parts of 1 GB: one slow part at 10, all slow from 11 on), with a card that is faster beside its bus and one that is slower, with room for everything, with a device
    /// that does say no, and with pauses that have nothing to do with memory: those must not end it.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task DeviceRoom_StopsWhereReadingGetsSlow() => await RunTest(async accelerator =>
    {
        async Task Case(string what, FakeParts device, int most, int parts, bool full)
        {
            var found = await DeviceRoom.FindAsync(device, most);
            if (found.Parts != parts || found.Full != full) throw new Exception($"{what}: {found.Parts} parts, full: {found.Full}; expected {parts}, {full} ({found.One:F1} ms a part, the slowest {found.Slowest:F1})");
            if (device.Count > parts + (full ? 1 : 0)) throw new Exception($"{what}: {device.Count} parts were allocated for {parts}");
        }
        double Measured(int count, int part) => count < 10 ? 5.1 : count == 10 ? part == 3 ? 78.5 : 5.1 : 370;
        await Case("RTX 2060", new((n, p, _) => Measured(n, p)), 16, 9, true);
        await Case("RTX 2060, less wanted", new((n, p, _) => Measured(n, p)), 9, 9, false);
        await Case("the first slow round is the full one", new((n, _, _) => n <= 7 ? 2.6 : 39), 24, 7, true);
        await Case("a fast card on a fast bus", new((n, p, _) => n > 40 && p == 0 ? 9 : 0.4), 64, 40, true);
        await Case("a slow card", new((n, p, _) => n > 5 && p == n - 1 ? 40 : 6), 16, 5, true);
        await Case("room for everything", new((_, _, _) => 5), 12, 12, false);
        await Case("the device says no", new((_, _, _) => 5, refusesFrom: 5), 12, 4, true);
        await Case("the device says no at once", new((_, _, _) => 5, refusesFrom: 1), 12, 0, true);
        await Case("one part wanted", new((_, _, _) => 5), 1, 1, false);
        await Case("the first reads are slow", new((_, _, read) => read < 3 ? 60 : 5), 8, 8, false);
        await Case("a pause now and then", new((_, _, read) => read % 37 == 36 ? 80 : 5), 8, 8, false);
        await Case("a pause now and then, and full", new((n, p, read) => read % 37 == 36 ? 80 : Measured(n, p)), 16, 9, true);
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
            await accelerator.SynchronizeAsync();
        }
        var found = await DeviceRoom.MeasureAsync(accelerator, 7 * (long)Bytes / 2, Bytes, default); await accelerator.SynchronizeAsync();
        if (found.Bytes % Bytes != 0 || found.Bytes > 4 * Bytes || !found.Full && found.Bytes != 4 * Bytes) throw new Exception($"3.5 MB wanted: {found}");
        if (accelerator.AllocatedDeviceBytes != before) throw new Exception($"{accelerator.AllocatedDeviceBytes - before} bytes were not given back");
        Console.WriteLine($"[DeviceRoom] {accelerator.AcceleratorType}: {found}");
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
            using (var given = await Load(1 << 28)) { await accelerator.SynchronizeAsync(); slot = given.Experts!.SlotBytes; rest = given.DeviceBytes - given.Experts.DeviceBytes; reserve = given.Experts.Reserve; }
            if (asked != 0) throw new Exception("a given pool size, yet the device was measured");
            using (var all = await Load())
            {
                if (asked != 1 || need < reserve + 20 * slot || need > reserve + 2 * (rest + 24 * slot)) throw new Exception($"asked {asked} times, for {need} bytes; the model has {rest} and 24 experts of {slot}, and {reserve} are to stay free");
                if (all.Experts != null || accelerator.DeviceMemoryBudgetBytes != null) throw new Exception($"room for everything, yet a pool: {all.Experts != null}, a budget: {accelerator.DeviceMemoryBudgetBytes}");
            }
            await accelerator.SynchronizeAsync(); room = reserve + rest + 5 * slot + slot / 2; long allocated = accelerator.AllocatedDeviceBytes;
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
}
