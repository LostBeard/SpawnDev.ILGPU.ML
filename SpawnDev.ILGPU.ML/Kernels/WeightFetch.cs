using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// CUDA, recorded steps of one token: while a small launch runs (a norm, a gate), the card's memory has nothing to do, so a second stream reads 2 MB of the matrix that comes next into the L2 cache, spread over the matrix. It only loads, and the step waits
/// for it at its end (<see cref="Join"/>), so no number changes. A core's shared memory and its L1 cache are one block, divided by what the kernels on it ask for: beside a fetch without shared memory a product that needs some had to wait until the fetch had left the
/// core (2.3 us, Nsight Systems, 2027-01-01), so the fetch asks for as much as the product behind it (<see cref="SharedOf"/>). For cards with a large cache (RTX 40 series on, <see cref="CudaCaps.SmallCache"/>). Used by <see cref="Pipelines.GgufBatchDecoder.FetchAhead"/>. In the session engine (<see cref="CudaDecodeCapture"/>) it was tried twice,
/// with shared memory the second time, and not kept: tokens a second behind 256, without -> with: Qwen3.5 9B 76.7 -> 75.1, Qwen3.5 0.8B 484 -> 478, Gemma 3 4B 147.2 -> 145.5, Gemma 4 E4B 122.0 -> 121.1, E2B 217.3 -> 219.1.
/// </summary>
internal sealed class WeightFetch : IDisposable
{
    /// <summary>The smallest matrix of which a part is fetched, in bytes (1.8 MB of Qwen2.5 1.5B: 4 % slower). Tests lower it.</summary>
    internal static long From = long.TryParse(Environment.GetEnvironmentVariable("GGUF_FETCH_FROM"), out long fetchFrom) ? fetchFrom : 4L << 20;
    /// <summary>Also during an attention, for its output matrix. MEASURED (RTX 4070, 2027-01-01, tokens a second behind 256, without -> with): Llama 3.2 3B (3,072 wide) 191.3 -> 193.2, Ministral 3 3B (3,072) 180.0 -> 181.0, Mistral 7B (4,096) 95.4 -> 96.4; narrower models gain nothing: SmolLM2 1.7B 333.3 -> 333.9, Qwen2.5 1.5B 340.9 -> 340.6, Qwen3 4B 151.3 -> 150.9. Env GGUF_FETCH_ACROSS=0 / 1 is the A/B.</summary>
    internal static bool Across(int width) => _across ?? width >= 3072;
    private static readonly bool? _across = Environment.GetEnvironmentVariable("GGUF_FETCH_ACROSS") is { } across ? across == "1" : null;
    /// <summary>Env GGUF_FETCH_AHEAD=0 / 1; else on where the cache is large enough.</summary>
    public static bool Wanted(Accelerator accelerator) => accelerator is CudaAccelerator && (Environment.GetEnvironmentVariable("GGUF_FETCH_AHEAD") is { } set ? set == "1" : !CudaCaps.SmallCache(accelerator));

    private readonly CudaStream _stream; private readonly int _groups; private readonly Action<AcceleratorStream, KernelConfig, ArrayView<byte>, int, int> _fetch; private bool _open;
    /// <summary>How many such launches there were.</summary>
    public long Launches { get; private set; }

    public WeightFetch(CudaAccelerator accelerator)
    {
        _stream = (CudaStream)accelerator.CreateStream(); _groups = accelerator.NumMultiprocessors; _fetch = accelerator.LoadKernel<ArrayView<byte>, int, int>(FetchImpl);
    }

    /// <summary>Reads <paramref name="most"/> bytes of the matrix, behind what <paramref name="main"/> has so far and beside what it gets next.</summary>
    public void Behind(CudaStream main, ArrayView<byte> matrix, int shared, int most = 2 << 20)
    {
        int pieces = (int)Math.Min(most >> 10, matrix.Length >> 10); if (pieces < 1) return; int stride = (int)(matrix.Length / pieces & ~127L);
        _stream.WaitFor(main); _open = true; _fetch(_stream, new KernelConfig(_groups, 256, SharedMemoryConfig.RequestDynamic<int>(Math.Max(1, (_shared ?? shared) / 4))), matrix, pieces * 32, stride); Launches++;
    }

    private static readonly int? _shared = int.TryParse(Environment.GetEnvironmentVariable("GGUF_FETCH_SHARED"), out int shared) ? shared : null;      // A/B
    /// <summary>
    /// Bytes of shared memory for a fetch ahead of one row times this matrix: none before the kernels without any (<c>Row16Body</c>, <c>Row16Of6Impl</c>), else what makes a core divide its memory alike. Their groups take 8 KB each; a core holds about eight groups of 256 threads
    /// of the fetch, as many of the product's with 80 threads or more, and twice as many with 48. MEASURED (RTX 4070, tokens a second with 4 bytes / 8 KB / 16 KB): Llama 3.2 3B (96 threads) 187.7 / 191.4 / 190.0, Qwen3 4B (80) 148.5 / 151.4 / 151.0, Qwen2.5 1.5B (48) 333.2 / 334.5 / 344.5, Mistral 7B (none) 96.2 / 96.0 / 95.8.
    /// </summary>
    public static int SharedOf(GGMLType type, int K)
    {
        int units = K / 64; if (type == GGMLType.Q6_K || type == GGMLType.Q4_K && units % 32 == 0) return 0;
        return units <= 32 ? 16384 : 8192;
    }

    /// <summary>Every stream that took part has to come back before a recording ends.</summary>
    public void Join(CudaStream main) { if (!_open) return; _open = false; main.WaitFor(_stream); }

    public void Dispose() => _stream.Dispose();

    // a load a sector of 32 bytes, a warp 1 KB side by side
    private static unsafe void FetchImpl(ArrayView<byte> m, int sectors, int stride)
    {
        var held = SharedMemory.GetDynamic<int>(); if (sectors < 0) held[Group.IdxX] = stride;      // never: the shared memory is asked for, not used
        for (int s = Grid.IdxX * Group.Dimension.X + Group.IdxX; s < sectors; s += Grid.Dimension.X * Group.Dimension.X)
        {
            ulong p = (ulong)Unsafe.AsPointer(ref m[(long)(s >> 5) * stride + (s & 31) * 32]); CudaAsm.Emit("ld.volatile.global.b32 %0, [%1];", out int _, p);
        }
    }
}
