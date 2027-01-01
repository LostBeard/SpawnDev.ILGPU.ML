using System.Numerics;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.ILGPU.ML.Trellis2;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Matrices a file has as fp32 or BF16 and that lose nothing as fp16: on a card with tensor cores a product with an fp16 matrix takes two multiplications a step at fp32 accuracy, one with an fp32 matrix three, and one with a BF16 matrix ran without the
/// tensor cores. Gemma 4 E4B has 85 of them (its per-layer projections: BF16 values, 84 of the matrices stored as fp32), 20.6 of the 150.7 ms of a prompt of 256 tokens on an RTX 2060 (Lore, 2026-12-30).
/// Whether a matrix qualifies is counted when it is loaded: no value too large, and the rounding of all its values together not more than what fp32 itself rounds (<see cref="MostError"/>). A real fp32 matrix is ten thousand times over that and stays as it is.
/// </summary>
internal static class HalfWeights
{
    /// <summary>A/B: false = matrices stay as the file has them (env GGUF_HALF_WEIGHTS=0). Read when a model is loaded.</summary>
    internal static bool Enabled = Environment.GetEnvironmentVariable("GGUF_HALF_WEIGHTS") != "0";
    /// <summary>The largest error of a matrix as fp16 against its size, both as root mean squares: half a unit in the last place of fp32.</summary>
    internal const double MostError = 1.0 / (1 << 24);
    private const int Part = 1024;                                                         // values a thread converts
    /// <summary>Matrices taken since the program started (tests).</summary>
    internal static int Taken;

    /// <summary>The weights of <paramref name="graph"/> that could be fp16 matrices here: the right side of MatMuls and nothing else, in a size the tensor-core product takes. Empty where the card has no tensor cores.</summary>
    internal static HashSet<string> Of(Accelerator accelerator, ModelGraph graph)
    {
        var fit = new HashSet<string>(); if (!Enabled || !DiTKernels.EnableTensorCores || !CudaCaps.TuringTensorCores(accelerator)) return fit;
        var not = graph.Outputs.Select(o => o.Name).ToHashSet();
        foreach (var node in graph.Nodes)
            for (int i = 0; i < node.Inputs.Count; i++)
            {
                string name = node.Inputs[i]; if (!graph.Initializers.TryGetValue(name, out var shape)) continue;
                if (node.OpType is "MatMul" or "DenseGate" && i == 1 && shape is { Length: 2 } && shape[0] >= MmaGemm.BK && shape[0] % 4 == 0 && shape[1] >= 8 && shape[1] % 8 == 0 && (long)shape[0] * shape[1] <= int.MaxValue) fit.Add(name); else not.Add(name);
            }
        fit.ExceptWith(not); return fit;
    }

    /// <summary>The matrix [K, N] as fp16 from the file's order [N, K], or null when it would lose something. Waits for the card: CUDA only (<see cref="Of"/>).</summary>
    internal static Tensor? TryTake<T>(Accelerator accelerator, TransposeKernel transpose, ArrayView1D<T, Stride1D.Dense> file, int[] shapeKN, string name, List<IDisposable> owned) where T : unmanaged, INumber<T>
    {
        int count = checked(shapeKN[0] * shapeKN[1]), parts = (count + Part - 1) / Part; file = file.SubView(0, count);
        using var half = accelerator.Allocate1D<global::ILGPU.Half>(count); using var sums = accelerator.Allocate1D<float>(2L * parts);
        accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<global::ILGPU.Half, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(Convert<T>)(parts, file, half.View, sums.View, count);
        double error = 0, size = 0; float[] host = sums.GetAsArray1D(); for (int i = 0; i < parts; i++) { error += host[2 * i]; size += host[2 * i + 1]; }
        if (!(error <= size * MostError * MostError)) return null;                          // also for infinities and NaN
        var kept = accelerator.Allocate1D<global::ILGPU.Half>(count); owned.Add(kept);
        transpose.Transpose(half.View, kept.View, new[] { shapeKN[1], shapeKN[0] }, new[] { 1, 0 }); accelerator.Synchronize();       // half goes when this returns
        Taken++; return Tensor.FromLowP(kept.View, TensorDataType.Float16, shapeKN, name);
    }

    private static void Convert<T>(Index1D i, ArrayView1D<T, Stride1D.Dense> file, ArrayView1D<global::ILGPU.Half, Stride1D.Dense> half, ArrayView1D<float, Stride1D.Dense> sums, int count) where T : unmanaged, INumber<T>
    {
        float error = 0f, size = 0f; int end = Math.Min(count, (i + 1) * Part);
        for (int k = i * Part; k < end; k++)
        {
            float v = PrecisionConvert.ConvertToSingle(file[k]); var h = PrecisionConvert.ConvertFromSingle<global::ILGPU.Half>(v); half[k] = h;
            float d = v - PrecisionConvert.ConvertToSingle(h); error += d * d; size += v * v;
        }
        sums[2 * i] = error; sums[2 * i + 1] = size;
    }
}
