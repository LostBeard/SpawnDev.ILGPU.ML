using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Whether an accelerator can run a kernel that reduces ACROSS the threads of a group (shared memory + barriers with more than one thread per group).
/// </summary>
/// <remarks>
/// ⚠️ WebGL cannot: it has no shared memory or barriers across threads, and its kernels run as transform feedback, where each thread stores ONE value at
/// its own index. Before SpawnDev.ILGPU 5.4.63 such a kernel loaded on WebGL and silently computed wrong values (each thread saw only its own partial
/// sum); from 5.4.63 the launch throws UnsupportedKernelFeatureException. Every kernel that reduces across a group therefore has a second form for
/// these accelerators - one thread per output, one store per thread - and picks it with <see cref="Supported"/> (Data's scan, 2026-12-01: SkinTokens
/// Gemv, GgufBatchDecoder HeadNorm / HeadNormQk, LTX ChannelStats, Gemma 3 Stats, FusedDequantMatMul.RepackQ8_0Grouped).
/// </remarks>
public static class GroupReduce
{
    private static readonly AcceleratorRequirements Requirements = new() { RequiresSharedMemory = true, RequiresBarriers = true };

    /// <summary>True when <paramref name="accelerator"/> supports shared memory and barriers across a group's threads.</summary>
    public static bool Supported(Accelerator accelerator) => accelerator.Device.Satisfies(Requirements);

    /// <summary>
    /// True when <paramref name="accelerator"/> can run a group reduction of <paramref name="groupSize"/> threads: group reductions at all, AND groups that big.
    /// ⚠️ The second half matters too: the CPU accelerator caps a group at 64 threads, so a 128-thread GEMV group ("exceeds maximum (64, 64, 64)") never ran there.
    /// </summary>
    public static bool Supported(Accelerator accelerator, int groupSize) => Supported(accelerator) && groupSize <= accelerator.MaxNumThreadsPerGroup;
}
