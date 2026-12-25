using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML;

/// <summary>
/// Cross-backend extension methods for GPU buffer readback.
/// Provides CopyToHostAsync(offset, count) that works on all accelerator backends.
/// On WebGPU/WebGL/Wasm: uses SpawnDev's async readback.
/// On CPU/CUDA/OpenCL: uses synchronous CopyToCPU.
/// </summary>
public static class AcceleratorExtensions
{
    /// <summary>
    /// Copy a range of elements from a GPU buffer to a CPU array. Works on all accelerator backends (CPU, CUDA, OpenCL, WebGPU, WebGL, Wasm).
    /// Only the range crosses to the host. Until 2026-12-22 this copied the whole buffer and cut the range out: a buffer that had grown for a long prompt then made every small
    /// readback after it slow (Qwen4's expert routing, 256 values a block out of 1.4 MB: 0.41 instead of 0.08 ms, 40 times a token).
    /// </summary>
    public static Task<T[]> CopyToHostAsync<T>(this MemoryBuffer1D<T, Stride1D.Dense> buffer, long offset, long count) where T : unmanaged
        => SpawnDev.ILGPU.SpawnDevContextExtensions.CopyToHostAsync<T>(buffer, offset, count);

    /// <summary>
    /// Synchronize the accelerator (await all pending GPU work).
    /// Works on all backends.
    /// </summary>
    public static async Task SynchronizeAsync(this Accelerator accelerator)
    {
        await SpawnDev.ILGPU.SpawnDevContextExtensions.SynchronizeAsync(accelerator);
    }

    /// <summary>
    /// For a catch block, before it frees what queued work may still use: waits for the device like <see cref="SynchronizeAsync"/>, but never throws. A wait that fails too (the device was lost, or the queued work is what failed)
    /// took the place of the error being handled, and what the block was about to free stayed on the device.
    /// </summary>
    internal static async Task SettleAsync(this Accelerator accelerator)
    {
        try { await accelerator.SynchronizeAsync().ConfigureAwait(false); } catch { }
    }
}
