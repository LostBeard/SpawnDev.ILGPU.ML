using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

public partial class ReductionKernels
{
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _squaredDistance;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, float>? _standardize;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float>? _inverseDeviation;

    /// <summary>Mean and variance of each row of [rows, length]. <paramref name="squares"/>: working memory as large as the input.</summary>
    internal void MeanAndVariance(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> mean, ArrayView1D<float, Stride1D.Dense> variance, ArrayView1D<float, Stride1D.Dense> squares, int rows, int length)
    {
        ReduceMean(input, mean, rows, length, 1);
        (_squaredDistance ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(SquaredDistanceImpl))(rows * length, input, mean, squares, length);
        ReduceMean(squares, variance, rows, length, 1);
    }

    /// <summary>output = (input - mean) / (deviation + epsilon), with one mean and variance a row.</summary>
    internal void Standardize(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> mean, ArrayView1D<float, Stride1D.Dense> variance, ArrayView1D<float, Stride1D.Dense> output, int length, float epsilon, int count)
        => (_standardize ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, float>(StandardizeImpl))
            (count, input, mean, variance, output, length, epsilon);

    /// <summary>output = 1 / sqrt(variance + epsilon).</summary>
    internal void InverseDeviation(ArrayView1D<float, Stride1D.Dense> variance, ArrayView1D<float, Stride1D.Dense> output, float epsilon, int count)
        => (_inverseDeviation ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, float>(InverseDeviationImpl))(count, variance, output, epsilon);

    private static void SquaredDistanceImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> mean, ArrayView1D<float, Stride1D.Dense> output, int length)
    {
        float d = input[i] - mean[i / length];
        output[i] = d * d;
    }

    private static void StandardizeImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> mean, ArrayView1D<float, Stride1D.Dense> variance, ArrayView1D<float, Stride1D.Dense> output, int length, float epsilon)
    {
        int row = i / length;
        output[i] = (input[i] - mean[row]) / (MathF.Sqrt(variance[row]) + epsilon);
    }

    private static void InverseDeviationImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> variance, ArrayView1D<float, Stride1D.Dense> output, float epsilon) => output[i] = 1f / MathF.Sqrt(variance[i] + epsilon);
}
