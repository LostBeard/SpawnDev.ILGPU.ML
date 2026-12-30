using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Tensors;

// ── A limit for what lies idle during a run without a plan ──
//
// The size buckets keep each size's own peak until a plan replaces them (BufferPool.PlannedReuse.cs), and a plan needs two recorded runs. So a model's FIRST runs hold the SUM of every size's peak. The reclaim that would
// bound it waits for an allocation to fail, and in a browser none does: createBuffer returns at once. MEASURED 2026-12-29 (SpawnGen, WebGPU): Depth Anything V2 (a file of 94 MB) took 627 MB of buffers in its first run,
// RMBG-1.4 (168 MB) 896 MB, and Safari on iPhones ended the page around those runs.
// So the executor asks after each node: when more than the limit lies idle, it waits for the device (memory of a destroyed WebGPU buffer comes back only when the submitted work that uses it is done) and disposes the
// largest idle buffers until half the limit is left, so that one wait serves many nodes. A later rent of such a size allocates again: that is the price, and only runs without a plan pay it.
public partial class BufferPool
{
    /// <summary>
    /// How many bytes may lie idle (returned, not in use) in a pool during a run that has no reuse plan. Null (default): <see cref="DefaultIdleLimitBytes"/> on WebGPU except in Safari, no limit on the other backends, whose allocations fail when
    /// the memory is gone and then reclaim. A value applies to every backend; 0 or less turns the limit off.
    /// </summary>
    public static long? IdleLimitBytes;

    /// <summary>The limit on WebGPU, not in WebKit, when <see cref="IdleLimitBytes"/> is null.</summary>
    public const long DefaultIdleLimitBytes = 32L << 20;

    /// <summary>
    /// Buffers of <see cref="FineSizesFromBytes"/> and more come in this many sizes per doubling, instead of only powers of two, where the idle limit applies: rounding up wastes up to half of a large buffer. Without the limit
    /// finer sizes are WORSE, as every size keeps its own idle peak (measured 2026-11-03, Plans/activation-arena-2026-11-03.md); with it nothing idle is kept for long. 1: powers of two.
    /// </summary>
    public static int FineSizeSteps = 8;

    /// <summary>From this size on <see cref="FineSizeSteps"/> applies.</summary>
    public const long FineSizesFromBytes = 8L << 20;

    /// <summary>The size a rent of <paramref name="count"/> floats takes.</summary>
    private int BucketSize(int count)
    {
        int whole = NextPowerOf2(count);
        if (FineSizeSteps <= 1 || whole * 4L <= FineSizesFromBytes || IdleLimit <= 0) return whole;
        int step = Math.Max(1, whole / 2 / FineSizeSteps);
        return (int)Math.Min(whole, ((long)count + step - 1) / step * step);
    }

    /// <summary>How often a run waited and disposed idle buffers, and how many bytes that gave back (cumulative, diagnostic).</summary>
    public static long IdleTrims, IdleTrimmedBytes;

    /// <summary>
    /// The limit that applies to this pool, 0: none. NOT in WebKit: there the page is ended when idle buffers are destroyed in the middle of a long run, whatever their amount. MEASURED 2026-12-30, SD-Turbo in Safari 26.4 on a Mac: with the
    /// limit 8 of 8 runs lost the page, the last sign of life at 3,852 to 4,404 MB of buffers; without it 5 of 5 passed, two of them seen with 6,383 MB. The finer sizes make no difference. Why WebKit does it is not known.
    /// </summary>
    internal long IdleLimit => IdleLimitBytes ?? (_accelerator.AcceleratorType == AcceleratorType.WebGPU && !DeviceRoom.InWebKit ? DefaultIdleLimitBytes : 0);

    /// <summary>More lies idle than the limit allows, and this run may do something about it: no plan serves it, and no captured graph needs the buffers (<see cref="Pin"/>). Cheap: asked after every node.
    /// <paramref name="alsoIdle"/>: bytes outside the pool that nothing needs any more (replaced scratch of the kernels).</summary>
    internal bool IdleOverLimit(long alsoIdle = 0)
    {
        long limit = IdleLimit;
        return limit > 0 && Interlocked.Read(ref _freeBucketedBytesCounter) + alsoIdle > limit && (_replay == null || _replayOff) && Volatile.Read(ref _pinCount) == 0;
    }

    /// <summary>
    /// Disposes the largest idle buffers until no more than half the limit is left. The caller has waited for the device. Plans keep their slots (those are not in the buckets), so unlike a reclaim this drops no plan.
    /// </summary>
    internal long TrimIdle()
    {
        lock (_sync)
        {
            if (IsDisposed || Graph.GraphExecutor.SuppressDrains || IdleLimit <= 0 || Volatile.Read(ref _pinCount) > 0 || (_replay != null && !_replayOff)) return 0;
            long idle = Interlocked.Read(ref _freeBucketedBytesCounter), keep = IdleLimit / 2, freed = 0;
            DrainBeforeFree();   // whatever was queued since the caller's wait
            foreach (var (_, half, key) in _buckets.Where(b => b.Value.Count > 0).Select(b => (Bytes: b.Key * 4L, Half: false, b.Key))
                         .Concat(_halfBuckets.Where(b => b.Value.Count > 0).Select(b => (Bytes: b.Key * 2L, Half: true, b.Key))).OrderByDescending(b => b.Bytes).ToList())
            {
                if (idle - freed <= keep) break;
                if (half)
                    for (var free = _halfBuckets[key]; free.Count > 0 && idle - freed > keep;)
                    {
                        var b = free.Pop(); freed += b.LengthInBytes;
                        _allHalfBuffers.Remove(b); _rentable.Remove(b.Buffer); b.Dispose();
                    }
                else
                    for (var free = _buckets[key]; free.Count > 0 && idle - freed > keep;)
                    {
                        var b = free.Pop(); freed += b.LengthInBytes;
                        _allBuffers.Remove(b); _rentable.Remove(b.Buffer); b.Dispose();
                    }
            }
            Interlocked.Add(ref _freeBucketedBytesCounter, -freed);
            IdleTrims++; IdleTrimmedBytes += freed;
            return freed;
        }
    }
}
