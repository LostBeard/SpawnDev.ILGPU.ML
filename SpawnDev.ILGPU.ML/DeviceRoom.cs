using System.Diagnostics;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.ILGPU.ML;

/// <summary>
/// How much device memory a page can use before it gets slow. WebGPU has no question for free memory, and on Windows a full card is no error either: Chrome moves the least recently used memory out before it creates more. What
/// shows it is the time to read a part that was moved out. RTX 2060 with 12 GB, parts of 1 GB (tools/browser-probes/memory_probe.js, Lore, 2026-12-23): 5.1 ms each up to 9 GB, one part of 78 ms at 10 GB, all of them 370 ms
/// from 11 GB on, no error at 13 GB, and 5.1 ms again after giving back to 9 GB.
/// So: parts are added, all of them are read after each one, and the first slow one ends it; how much of that one still fits, quarters of it show the same way. Memory of this page that nothing used meanwhile may have been moved out instead of a part, and is not noticed.
/// </summary>
public static class DeviceRoom
{
    /// <summary>What was found. <paramref name="Bytes"/>: so much more can be allocated and read at full speed. <paramref name="Full"/>: more than that cannot; false: that was all that was asked for.</summary>
    /// <param name="PartMs">The time to read one part that is on the card.</param>
    /// <param name="SlowestMs">The slowest part of the last round.</param>
    public readonly record struct Found(long Bytes, bool Full, double PartMs, double SlowestMs);

    /// <summary>One part: large enough that its reading takes longer than the wait for it is uncertain (2.6 ms on an RTX 2060, 39 when it was moved out), small enough to come close to the edge.</summary>
    internal const long PartBytes = 512L << 20;
    /// <summary>A model that needs less is loaded without measuring.</summary>
    internal static long Least = 2L << 30;
    /// <summary>Tests: answers instead of the device.</summary>
    internal static Func<Accelerator, long, Task<Found>>? Instead;

    /// <summary>
    /// Before a model that needs <paramref name="need"/> bytes is loaded on a device that cannot say what is free (WebGPU): measures whether there is room for it, and if not, sets what there is as the accelerator's
    /// <see cref="Accelerator.DeviceMemoryBudgetBytes"/>. From then on <see cref="Accelerator.TryGetFreeMemory"/> answers, and with it a pool of experts and <see cref="ModelResidency"/> choose as they do on CUDA. Null when nothing
    /// was measured: the device answers already, or the application set a budget, or the model is small.
    /// </summary>
    public static async Task<Found?> LimitAsync(Accelerator accelerator, long need, CancellationToken ct = default)
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU || need < Least || accelerator.TryGetFreeMemory(out _)) return null;
        long t = Stopwatch.GetTimestamp(); var found = await (Instead?.Invoke(accelerator, need) ?? MeasureAsync(accelerator, need, ct)).ConfigureAwait(false);
        if (found.Full) accelerator.DeviceMemoryBudgetBytes = accelerator.AllocatedDeviceBytes + found.Bytes;
        Console.WriteLine($"[DeviceRoom] {need >> 20} MB needed, " + (found.Full ? $"{found.Bytes >> 20} MB there: set as the budget" : "there") + $" (a part {found.PartMs:F1} ms, the slowest {found.SlowestMs:F1}; {Stopwatch.GetElapsedTime(t).TotalSeconds:F1} s)");
        return found;
    }

    /// <summary>Measures how much of <paramref name="need"/> bytes can be allocated and read at full speed. It allocates that much for a moment, and gives everything back.</summary>
    public static Task<Found> MeasureAsync(Accelerator accelerator, long need, CancellationToken ct = default) => MeasureAsync(accelerator, need, Math.Min(PartBytes, accelerator.MaxBufferLengthInBytes), ct);

    internal static async Task<Found> MeasureAsync(Accelerator accelerator, long need, long partBytes, CancellationToken ct)
    {
        using var parts = new DeviceParts(accelerator, partBytes);
        try { return await MeasureAsync(parts, need, parts.Bytes, ct).ConfigureAwait(false); }
        finally { await accelerator.SynchronizeAsync().ConfigureAwait(false); }      // nothing queued reads a part when it is given back
    }

    internal static async Task<Found> MeasureAsync(IParts parts, long need, long partBytes, CancellationToken ct = default)
    {
        var (count, quarters, full, one, slowest) = await FindAsync(parts, checked((int)((need + partBytes - 1) / partBytes)), ct).ConfigureAwait(false);
        long bytes = count * partBytes + quarters * (partBytes / 4);
        return new Found(bytes, full && bytes < need, one, slowest);
    }

    /// <summary>What the search needs of a device (a fake one in tests).</summary>
    internal interface IParts
    {
        /// <summary>One part more, or a quarter of one; false when the device says that it has no memory left.</summary>
        Task<bool> AddAsync(bool quarter);
        /// <summary>Gives the last one back.</summary>
        void Remove();
        /// <summary>Reads all of a part and returns the milliseconds.</summary>
        Task<double> ReadAsync(int part);
    }

    /// <summary>A part that was moved out comes over the bus: 10 to 60 GB/s, where the card's own memory has 100 to 1,800. The 3 ms are for the waiting.</summary>
    internal static double Slow(double one) => 3 * one + 3;

    /// <summary>How many parts can be read at full speed, up to <paramref name="most"/>, and when that is not all: how many quarters of the next one. Slowest: of the last round, the one that ended the search if anything did.</summary>
    internal static async Task<(int Parts, int Quarters, bool Full, double One, double Slowest)> FindAsync(IParts device, int most, CancellationToken ct = default)
    {
        double one = double.MaxValue, slowest = 0; int parts = 0, quarters = 0;
        // one more, whole or a quarter: is everything still fast?
        async Task<bool> FitsAsync(bool quarter)
        {
            ct.ThrowIfCancellationRequested();
            if (!await device.AddAsync(quarter).ConfigureAwait(false)) return false;
            if (parts == 0) { for (int i = 0; i < 5; i++) one = Math.Min(one, await device.ReadAsync(0).ConfigureAwait(false)); slowest = one; return true; }
            // a full card is slow in every round; a pause of the page or of the desktop is not, and neither is the way back of a part that was moved out before the last one was given back
            slowest = double.MaxValue; bool fast = false; int there = parts + quarters + 1;
            for (int round = 0; round < 3 && !fast; round++)
            {
                double worst = 0; fast = true;
                for (int p = 0; p < there; p++)
                {
                    double ms = await device.ReadAsync(p).ConfigureAwait(false), alone = quarter && p >= parts ? one / 4 : one;
                    worst = Math.Max(worst, ms); fast &= ms <= Slow(alone);
                }
                slowest = Math.Min(slowest, worst);
            }
            if (!fast) device.Remove();
            return fast;
        }
        while (parts < most && await FitsAsync(quarter: false).ConfigureAwait(false)) parts++;
        if (parts == most) return (parts, 0, false, one, slowest);
        while (parts > 0 && quarters < 3 && await FitsAsync(quarter: true).ConfigureAwait(false)) quarters++;
        return (parts, quarters, true, parts == 0 ? 0 : one, slowest);
    }

    /// <summary>Parts on a device, and the kernel that reads one.</summary>
    internal sealed class DeviceParts : IParts, IDisposable
    {
        private const int IntsOfThread = 64;
        /// <summary>The sum of a thread's values that is written to <see cref="Sink"/>. The parts hold zeros, so it never is, but the reads stay in the program.</summary>
        internal const int Never = 0x4D3C2B1A;
        private readonly Accelerator _acc; private readonly int _threads; private readonly List<MemoryBuffer1D<int, Stride1D.Dense>> _parts = new(); private readonly MemoryBuffer1D<int, Stride1D.Dense> _sink;
        private readonly Action<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int> _read;

        public DeviceParts(Accelerator accelerator, long partBytes)
        {
            _acc = accelerator; _threads = checked((int)(partBytes / (IntsOfThread * sizeof(int)))) / 4 * 4; if (_threads < 4) throw new ArgumentOutOfRangeException(nameof(partBytes));
            _read = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>(ReadImpl);
            _sink = accelerator.Allocate1D<int>(1); _sink.MemSetToZero();
        }

        public long Bytes => (long)_threads * IntsOfThread * sizeof(int);
        internal ArrayView1D<int, Stride1D.Dense> Part(int part) => _parts[part].View;
        internal MemoryBuffer1D<int, Stride1D.Dense> Sink => _sink;

        private static void ReadImpl(Index1D i, ArrayView1D<int, Stride1D.Dense> part, ArrayView1D<int, Stride1D.Dense> sink, int threads)
        {
            int sum = 0;
            for (int k = 0; k < IntsOfThread; k++) sum += part[i + k * threads];
            if (sum == Never) sink[0] = sum;
        }

        public async Task<bool> AddAsync(bool quarter = false)
        {
            // the scope is opened and closed around the allocation without waiting in between, so other scopes of the device stay in order
            var device = (_acc as WebGPUAccelerator)?.NativeAccelerator.NativeDevice; device?.PushErrorScope(GPUErrorFilter.OutOfMemory);
            static async Task<bool> RefusedAsync(GPUDevice d) { using var error = await d.PopErrorScope(); return error != null; }
            MemoryBuffer1D<int, Stride1D.Dense> buffer; Task<bool>? refused = null;
            try { buffer = _acc.Allocate1D<int>((long)(quarter ? _threads / 4 : _threads) * IntsOfThread); } finally { if (device != null) refused = RefusedAsync(device); }
            if (refused != null && await refused.ConfigureAwait(false)) { buffer.Dispose(); return false; }
            _parts.Add(buffer); buffer.MemSetToZero(); await _acc.SynchronizeAsync().ConfigureAwait(false);
            return true;
        }

        public async Task<double> ReadAsync(int part)
        {
            int threads = (int)(_parts[part].Length / IntsOfThread); long t = Stopwatch.GetTimestamp(); _read(threads, _parts[part].View, _sink.View, threads); await _acc.SynchronizeAsync().ConfigureAwait(false);
            return Stopwatch.GetElapsedTime(t).TotalMilliseconds;
        }

        /// <summary>Every read was waited for, so nothing queued uses the part.</summary>
        public void Remove() { _parts[^1].Dispose(); _parts.RemoveAt(_parts.Count - 1); }

        public void Dispose() { foreach (var p in _parts) p.Dispose(); _parts.Clear(); _sink.Dispose(); }
    }
}
