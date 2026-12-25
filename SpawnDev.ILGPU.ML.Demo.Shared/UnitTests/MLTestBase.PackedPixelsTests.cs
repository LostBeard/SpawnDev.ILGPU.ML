using System.Runtime.InteropServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Packed pixels (a canvas, a PNG file) to an IMAGE and back on the device (<see cref="ImageTensorKernels.FromRgba"/>, <see cref="ImageTensorKernels.ToRgba"/>): every byte becomes byte / 255f to the last bit on every backend and comes back as it was,
    /// the fourth one as 255; and what a model draws, between two bytes and beyond both ends, becomes the nearer byte, as in the pipelines that hand out bytes.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ImageTensor_PackedPixels_ThereAndBack() => await RunTest(async accelerator =>
    {
        const int Pixels = 20_000; var bytes = new byte[4 * Pixels]; new Random(7).NextBytes(bytes); for (int i = 0; i < 4 * 256; i++) bytes[i] = (byte)(i / 4);      // every value in every channel first
        using var kernels = new ImageTensorKernels(accelerator);
        using var packed = accelerator.Allocate1D(MemoryMarshal.Cast<byte, int>(bytes).ToArray()); using var image = accelerator.Allocate1D<float>(3 * Pixels); using var back = accelerator.Allocate1D<int>(Pixels);
        kernels.FromRgba(packed.View, image.View); await accelerator.SynchronizeAsync(); var floats = await image.CopyToHostAsync<float>(0, 3 * Pixels);
        for (int i = 0; i < floats.Length; i++) if (floats[i] != bytes[i / 3 * 4 + i % 3] / 255f) throw new Exception($"pixel {i / 3}, channel {i % 3}: {floats[i]:R}, the byte is {bytes[i / 3 * 4 + i % 3]}");
        kernels.ToRgba(image.View, back.View); await accelerator.SynchronizeAsync(); var again = MemoryMarshal.AsBytes((await back.CopyToHostAsync<int>(0, Pixels)).AsSpan()).ToArray();
        for (int i = 0; i < again.Length; i++) if (again[i] != (i % 4 == 3 ? 255 : bytes[i])) throw new Exception($"pixel {i / 4}, channel {i % 4} came back as {again[i]}, it was {bytes[i]}");

        var drawn = new float[30_000]; for (int i = 0; i < drawn.Length; i++) drawn[i] = (i - 1000) / 28_000f; drawn[0] = -1e6f; drawn[^1] = 1e6f;
        using var between = accelerator.Allocate1D(drawn); using var levels = accelerator.Allocate1D<int>(drawn.Length / 3); kernels.ToRgba(between.View, levels.View); await accelerator.SynchronizeAsync();
        var made = MemoryMarshal.AsBytes((await levels.CopyToHostAsync<int>(0, drawn.Length / 3)).AsSpan()).ToArray();
        for (int i = 0; i < drawn.Length; i++) { double off = Math.Abs(made[i / 3 * 4 + i % 3] - Math.Clamp(drawn[i] * 255.0, 0, 255)); if (off > 0.501) throw new Exception($"{drawn[i]} became {made[i / 3 * 4 + i % 3]}, {off:F3} away"); }

        int refused = 0; try { kernels.FromRgba(packed.View, image.View.SubView(0, 3 * Pixels - 3)); } catch (ArgumentException) { refused++; } try { kernels.ToRgba(image.View.SubView(0, 3 * Pixels - 3), back.View); } catch (ArgumentException) { refused++; }
        if (refused != 2) throw new Exception($"an IMAGE of another size was refused {refused} times of 2");
    });
}
