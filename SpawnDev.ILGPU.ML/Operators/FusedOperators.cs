using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// Fused Linear operator: Output = Activation(MatMul(Input, Weights) + Bias)
/// Executes matrix multiplication, bias addition, and activation in a single kernel dispatch.
/// Eliminates 2 out of 3 global memory write cycles.
///
/// Inputs: [input, weights, bias]
/// Outputs: [result]
/// Attributes: activation ("none", "Relu", "Gelu", "Sigmoid", "Tanh", "Clip")
/// </summary>
public class FusedLinearOperator : IOnnxOperator, IDisposable
{
    private readonly OperatorRegistry _registry;
    private FusedLinearKernel? _kernel;

    public FusedLinearOperator(OperatorRegistry registry) => _registry = registry;

    /// <summary>Releases the kernel's split-K scratch (OperatorRegistry.Dispose disposes IDisposable operators).</summary>
    public void Dispose() { _kernel?.Dispose(); _kernel = null; }

    /// <summary>Frees the split-K scratch, see <see cref="OperatorRegistry.ReleaseScratch"/>. Returns the bytes freed.</summary>
    internal long ReleaseScratch() => _kernel?.ReleaseScratch() ?? 0;

    public string OpType => "FusedLinear";

    public int[][] InferOutputShapes(int[][] inputShapes, Dictionary<string, object> attributes)
    {
        // Input: [M, K], Weights: [K, N] or [N, K] (transB) → Output: [M, N]
        if (inputShapes.Length < 2) return new[] { inputShapes[0] };
        int K = inputShapes[0][^1];
        // Detect weight layout: if weights[^1] == K, layout is [N, K] (transB)
        int N = inputShapes[1][^1] == K ? inputShapes[1][0] : inputShapes[1][^1];
        var outShape = inputShapes[0].ToArray();
        outShape[^1] = N;
        return new[] { outShape };
    }

    public void Execute(OnnxOpContext ctx)
    {
        var input = ctx.Inputs[0];  // [..., M, K] (may have leading batch dims)
        var weights = ctx.Inputs[1]; // [K, N]
        var bias = ctx.Inputs[2];    // [N]
        var output = ctx.Outputs[0]; // [..., M, N]

        // Determine activation type
        var actStr = ctx.GetString("activation", "none").ToLowerInvariant();
        var activation = actStr switch
        {
            "relu" => FusedActivation.ReLU,
            "gelu" => FusedActivation.GELU,
            "sigmoid" => FusedActivation.Sigmoid,
            "tanh" => FusedActivation.Tanh,
            "silu" => FusedActivation.SiLU,
            "none" => FusedActivation.None,
            // No "clip": a clamp needs its min/max, which this node does not carry. It used to map to ReLU ("RELU6
            // approximation") and silently computed something else - GraphOptimizer no longer fuses Clip.
            _ => throw new NotSupportedException($"FusedLinear: activation '{actStr}' is not implemented; it must stay a separate node.")
        };

        int K = input.Shape[^1];
        if (input.ElementCount == 0)        // no rows, or rows without values: those give the bias
        {
            if (output.ElementCount == 0) return;
            _registry.ElementWise.Fill(output.Data, output.ElementCount, 0f); _registry.ElementWise.AddBias(output.Data, bias.Data, output.ElementCount, output.Shape[^1]); Activate(output.Data.SubView(0, output.ElementCount), output.ElementCount, activation); return;
        }
        // Detect weight layout: [K, N] or [N, K] (transB from TFLite/Gemm)
        int N = weights.Shape[^1] == K ? weights.Shape[0] : weights.Shape[^1];
        // Flatten all leading dimensions into M — kernel does flat row/col indexing
        int M = input.ElementCount / K;

        // Bounds validation with diagnostic info. NOTE: weights.ElementCount is SHAPE-derived, so it is correct
        // for both a fp32 weight (float Data, length == ElementCount) AND a native low-p weight (data in the
        // typed low-p view; float Data EMPTY). The low-p case is routed below — it must NOT touch weights.Data.
        if (M < 1 || M * K != input.ElementCount || K * N > weights.ElementCount || N > bias.ElementCount || M * N > output.ElementCount)
        {
            throw new InvalidOperationException(
                $"FusedLinear bounds mismatch: M={M} K={K} N={N}, " +
                $"input=[{string.Join(",", input.Shape)}] buf={input.ElementCount}, " +
                $"weights=[{string.Join(",", weights.Shape)}] buf={weights.ElementCount}, " +
                $"bias=[{string.Join(",", bias.Shape)}] buf={bias.ElementCount}, " +
                $"output=[{string.Join(",", output.Shape)}] buf={output.ElementCount}");
        }

        _kernel ??= new FusedLinearKernel(_registry.Accelerator);

        // Native low-precision weight (bf16/fp16/FP8 — e.g. gpt-oss attn/output projections kept native by the
        // GGUF loader, no f32 upcast): its float Data view is EMPTY, so the fp32 kernel below would read out of
        // bounds. Route to the generic low-p fused kernel, which reads the weight in its native type and converts
        // to float in-register (Rule 4 no-upcast). Input/bias/output are always fp32 activations.
        if (LowPWeightDispatch.IsLowP(weights))
        {
            // fp16 on a tensor-core card (12-22): two MMAs a step at fp32 accuracy; the activation runs after, as on the paths below
            if (weights.DType == TensorDataType.Float16 && _registry.ConvGemm.TryLinearF16TensorCores(input.Data, weights.HalfData, bias.Data.SubView(0, N), output.Data, M, K, N))
            {
                Activate(output.Data.SubView(0, M * N), M * N, activation);
                return;
            }
            // sigmoid and tanh run after it: the low-precision kernels do not have them (until 12-23 they left them out without a word)
            bool after = activation is FusedActivation.Sigmoid or FusedActivation.Tanh;
            LowPWeightDispatch.FusedLinear(_kernel,
                input.Data.SubView(0, M * K),
                weights,
                bias.Data.SubView(0, N),
                output.Data.SubView(0, M * N),
                M, K, N, after ? FusedActivation.None : activation);
            if (after) Activate(output.Data.SubView(0, M * N), M * N, activation);
            return;
        }

        // Quantized weight (Q4_K/Q6_K/…) fused into FusedLinear: its float Data is EMPTY (ShapeOnly), so the
        // FP32 kernel can't read it. Route through the fused dequant matmul, then bias + activation — the
        // correct equivalent of the unfused MatMul→Add→Activation. This is what lets qwen2/qwen3 run: their
        // attention q/k/v projections carry a bias, so GraphOptimizer fuses them into FusedLinear; gemma4's
        // bias-less projections never fuse (they stay MatMul → dequant). Robust to shape-recompiles (runs at
        // execute time off ctx.QuantizedWeights, independent of how the graph was compiled).
        if (weights.Data.Length < (long)K * N && ctx.QuantizedWeights != null
            && weights.Name != null && ctx.QuantizedWeights.TryGetValue(weights.Name, out var qWeightData))
        {
            if (_registry.QuantizedWeightTypes == null
                || !_registry.QuantizedWeightTypes.TryGetValue(weights.Name, out var qType))
                throw new InvalidOperationException(
                    $"FusedLinear: quantized weight '{weights.Name}' has no GGML type registered " +
                    "(OperatorRegistry.QuantizedWeightTypes) — the loader must record the type with the bytes.");
            var outView = output.Data.SubView(0, M * N);
            _registry.FusedDequant.Forward(input.Data.SubView(0, M * K), qWeightData, outView, M, K, N, qType);
            _registry.ElementWise.AddBias(outView, bias.Data.SubView(0, N), M * N, N); // broadcast bias over rows
            Activate(outView, M * N, activation);
            return;
        }

        if (weights.Data.Length < (long)K * N)
            throw new InvalidOperationException(
                $"FusedLinear weight '{weights.Name}' float path but its float Data is empty (len={weights.Data.Length}, " +
                $"need K*N={(long)K * N}, DType={weights.DType}, shape=[{string.Join(",", weights.Shape)}]). A quantized/shape-only " +
                $"weight reached the FP32 linear path but is not in ctx.QuantizedWeights — the quantized byte-view map " +
                "was not wired into this executor.");

        // fp32 weights on a tensor-core card (12-08): Conv2DGemm.LinearF32TensorCores, activations and weights each fp16 hi + lo, three MMAs a step: fp32
        // accuracy. The SD 1.5 ONNX UNet's FusedLinear nodes were 23% of a 768 call on the kernel below once its attention and convolutions moved. The
        // weight is [K, N] (what the kernel below reads); the activation runs after, as on the quantized path.
        if (_registry.ConvGemm.SupportsLinearF32TensorCores(M, K, N))
        {
            var outView = output.Data.SubView(0, M * N);
            _registry.ConvGemm.LinearF32TensorCores(input.Data.SubView(0, M * K), weights.Data.SubView(0, K * N), true, bias.Data.SubView(0, N), outView, M, K, N);
            Activate(outView, M * N, activation);
            return;
        }

        _kernel.Forward(
            input.Data.SubView(0, M * K),
            weights.Data.SubView(0, K * N),
            bias.Data.SubView(0, N),
            output.Data.SubView(0, M * N),
            M, K, N, activation);
    }

    // The activation after a product that has none of its own: those FusedLinearKernel has.
    private void Activate(ArrayView1D<float, Stride1D.Dense> values, int count, FusedActivation activation)
    {
        switch (activation)
        {
            case FusedActivation.None: break;
            case FusedActivation.ReLU: _registry.ElementWise.ReLUInPlace(values, count); break;
            case FusedActivation.GELU: _registry.ElementWise.GELUInPlace(values, count); break;
            case FusedActivation.Sigmoid: _registry.Activations.SigmoidInPlace(values, count); break;
            case FusedActivation.Tanh: _registry.Activations.TanhInPlace(values, count); break;
            case FusedActivation.SiLU: _registry.Activations.SiLUInPlace(values, count); break;
            default: throw new NotSupportedException($"FusedLinear: activation {activation} is not supported.");
        }
    }
}
