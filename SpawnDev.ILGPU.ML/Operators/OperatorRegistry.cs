using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// Registry of ONNX operator implementations.
/// Automatically registers all built-in operators on construction.
/// Custom operators can be added via Register().
/// </summary>
public class OperatorRegistry : IDisposable
{
    private readonly Dictionary<string, IOnnxOperator> _ops = new(StringComparer.OrdinalIgnoreCase);
    private readonly Accelerator _accelerator;
    public Accelerator Accelerator => _accelerator;

    private Kernels.ContentParamBuffers<float>? _opParams;
    /// <summary>
    /// A device view of an operator's small params array: content-addressed and WRITE-ONCE (see <see cref="Kernels.ContentParamBuffers{T}"/>),
    /// so the same shapes reuse one buffer forever and no call writes the device.
    /// </summary>
    /// <remarks>
    /// 🔴 Replaces "Rent a scratch buffer, CopyFromCPU the params" in 17 operators (GridSample, Col2Im, DFT, STFT, CumSum, LRN, ...). The host
    /// copy synchronises the CUDA stream, which a CUDA graph capture forbids: MEASURED 2026-11-08, D-FINE-S could not capture on CUDA
    /// ("GridSample failed: operation not permitted when stream is capturing"), and every frame paid a host write per such node.
    /// </remarks>
    public ArrayView1D<float, Stride1D.Dense> ParamsView(float[] data)
        => (_opParams ??= new Kernels.ContentParamBuffers<float>(_accelerator)).Get(data);

    private Kernels.ContentParamBuffers<int>? _opTables;
    /// <summary><see cref="ParamsView"/> for whole numbers.</summary>
    internal ArrayView1D<int, Stride1D.Dense> IntParamsView(int[] data) => (_opTables ??= new Kernels.ContentParamBuffers<int>(_accelerator)).Get(data);

    /// <summary>
    /// Canonical, accelerator-free manifest of every ONNX op-type registered by
    /// <see cref="RegisterBuiltins"/>. Consumers that must answer "do we support this op?"
    /// WITHOUT constructing a full registry (e.g. the streaming Model Inspector, which is
    /// structure-only and never touches an accelerator) read this set instead.
    ///
    /// SINGLE SOURCE OF TRUTH: this list and the live registration calls are locked together
    /// by <c>MLTestBase.Op_BuiltinOpTypes_MatchesLiveRegistry</c>, which constructs a real
    /// registry and asserts <see cref="SupportedOps"/> set-equals this manifest. Add or remove
    /// a <c>Register(...)</c> call and forget to mirror it here (or vice versa) and that test
    /// fails. Do NOT maintain a second, divergent op list anywhere — point it at this one
    /// (Model Inspector, Home count, Docs/operators.md all do). Stale parallel lists are
    /// exactly what made GPT-2 falsely report 90% compatibility.
    /// Human-facing policy: <c>Docs/operators.md</c>.
    /// </summary>
    public static readonly IReadOnlySet<string> BuiltinOpTypes = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
    {
        "Abs", "Acos", "Acosh", "Add", "AddRMSNorm", "AffineGrid", "And", "ArgMax", "ArgMin",
        "Asin", "Asinh", "Atan", "Atanh", "AveragePool", "BatchNormalization", "Bernoulli", "BitShift",
        "Binarizer", "BitCast", "BitwiseAnd", "BitwiseNot", "BitwiseOr", "BitwiseXor", "BlackmanWindow", "Cast", "CastLike", "Ceil",
        "Celu", "CenterCropPad", "ChunkedAttention", "Clip", "Col2Im", "Compress", "Concat", "ConcatFromSequence", "Constant",
        "ConstantOfShape", "Conv", "ConvInteger", "ConvTranspose", "Cos", "Cosh", "CumProd", "CumSum", "DFT",
        "DeformConv", "DepthToSpace", "DequantizeLinear", "Det", "Div", "Dropout", "DynamicQuantizeLinear", "Einsum",
        "Elu", "Equal", "Erf", "Exp", "Expand", "Expm1", "EyeLike", "Flatten", "Floor",
        "FusedAtan2", "FusedAttention", "FusedInstanceNorm", "FusedLinear", "FusedScaledMatMul", "GRU", "Gather", "GatherElements", "GatherND", "Gelu", "GeGLU", "Gemm",
        "GlobalAveragePool", "GlobalLpPool", "GlobalMaxPool", "Greater", "GreaterOrEqual", "GridSample", "GroupNormalization", "HammingWindow",
        "HannWindow", "HardSigmoid", "HardSwish", "Hardmax", "Identity", "If", "ImageDecoder", "InstanceNormalization",
        "IsInf", "IsNaN", "LRN", "LSTM", "LayerNormalization", "LeakyRelu", "Less", "LessOrEqual",
        "Log", "Log1p", "LogCumSumExp", "LogSoftmax", "Loop", "LpNormalization", "LpPool", "MatMul", "MatMulInteger", "MatMulIntegerToFloat", "Max",
        "MaxPool", "MaxRoiPool", "MaxUnpool", "Mean", "MeanVarianceNormalization", "MelWeightMatrix", "Min", "Mish",
        "MoE", "Mod", "Mul", "Multinomial", "Neg", "NegativeLogLikelihoodLoss", "NonMaxSuppression", "NonZero", "Not",
        "OneHot", "Optional", "OptionalGetElement", "OptionalHasElement", "Or", "PRelu", "Pad", "Pow",
        "QLinearConv", "QLinearMatMul", "QLinearAdd", "QLinearMul", "QLinearSigmoid", "QLinearLeakyRelu", "QLinearAveragePool", "QLinearGlobalAveragePool", "QLinearReduceMean", "QLinearSoftmax", "QLinearConcat", "QLinearWhere", "QuantizeLinear", "RNN", "RandomNormal", "RandomNormalLike", "RandomUniform", "RandomUniformLike",
        "Range", "Reciprocal", "ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp", "ReduceMax", "ReduceMean",
        "RoPE", "RoPEPair", "NormTurnPair", "ShortConv", "GatedDeltaNet", "Mamba2", "HCExpand", "HCNorm", "HCGate", "HCMix", "HCCombine", "PLEEmbed", "PLEGate", "PLEConv", "BlockSelect", "PictureRows", "CausalTaps", "DepthMix", "RowClip", "HeadLinear",
        // gradient ops emitted by the training autograd (Training/BackwardKernels.cs)
        "RMSNormGrad", "SwiGLUGrad", "RoPEGrad", "SoftmaxCrossEntropyLossGrad", "FusedAttentionGrad", "GatedMatMul", "DenseGate", "NormFirstHalf", "GateSecondHalf", "MatMulGradInput", "HeadLossAndGrad", "GatherRowsGrad", "LoraLinear", "LoraLinearGrad", "MatMulGroup", "GateUpSwiGLUDown",
        "ReduceMin", "ReduceProd", "ReduceSum", "ReduceSumSquare", "Relu", "Reshape", "Resize", "ReverseSequence",
        "RMSNormAdd", "RMSNormalization",
        "RoiAlign", "Round", "STFT", "Scan", "Scatter", "ScatterElements", "ScatterND", "Selu",
        "SequenceAt", "SequenceConstruct", "SequenceEmpty", "SequenceErase", "SequenceInsert", "SequenceLength", "SequenceMap", "Shape",
        "Shrink", "SiLU", "Sigmoid", "Sign", "SimplifiedLayerNormalization", "Sin", "Sinh", "Size", "Slice",
        "Softmax", "SoftmaxCrossEntropyLoss", "Softplus", "Softsign", "SpaceToDepth", "Split", "SplitToSequence", "Sqrt", "SwiGLU",
        "Squeeze", "StringConcat", "StringNormalizer", "StringSplit", "Sub", "Sum", "Swish", "Tan", "Tanh",
        "ThresholdedRelu", "Tile", "TopK", "Transpose", "Trilu", "Unique", "Unsqueeze", "Upsample",
        "Where", "Xor",
        "Attention", "FlexAttention", "RotaryEmbedding", "LinearAttention", "CausalConvWithState", "TensorScatter", "GroupedMatMul", "Pack", "Unpack", "DequantizePacked", "Momentum", "Adagrad", "Adam",
        "ArrayFeatureExtractor", "TreeEnsemble", "TfIdfVectorizer",
        "SkipLayerNormalization", "SkipSimplifiedLayerNormalization", "BiasGelu", "FastGelu", "FusedConv", "FusedGemm", "DynamicQuantizeMatMul", "NhwcMaxPool",
        "com.microsoft.Attention", "MultiHeadAttention", "MultiHeadLatentAttention", "DecoderMaskedMultiHeadAttention", "SparseAttention", "FastWalshHadamard", "AttnLSTM", "GatherPacked", "MatMulPacked", "MatMulFpQ4", "SkipAdd", "ComplexMul", "ComplexMulConj", "RelativePositionBias", "com.microsoft.SwiGLU", "GemmaRotaryEmbedding",
        "GroupNorm", "SkipGroupNorm", "BiasSplitGelu", "BiasAdd", "BiasSoftmax", "NhwcConv", "Rfft", "Irfft", "GatedRelativePositionBias",
        "FusedMatMulActivation", "GemmFastGelu", "NhwcFusedConv", "MulInteger", "ReduceSumInteger", "TorchEmbedding", "IsAllFinite", "MatMulNBitsMlp", "MatMulNBitsQkv", "RouterGateUpProj",
        "BiasDropout", "BitmaskDropout", "BitmaskBiasDropout", "GroupQueryAttention", "com.microsoft.RotaryEmbedding", "QuickGelu", "FusedMatMul", "TransposeMatMul", "EmbedLayerNormalization", "MatMulNBits", "GatherBlockQuantized",
        "Affine", "CDist", "CropAndResize", "MaxpoolWithMask", "UnfoldTensor", "NGramRepeatBlock", "WordConvEmbedding", "MRotaryEmbedding", "GatedRMSNorm", "BranchwiseRMSNorm", "EngramGate", "HyperConnectionPreMix", "HyperConnectionPostMix", "MoEGroupRouter", "MatMulBnb4", "ConvTransposeWithDynamicPads", "Inverse", "DynamicTimeWarping", "BifurcationDetector", "GatedAdd", "ScaledSiLU", "ExpandDims", "SampleOp", "LinearAttentionGate", "QuantizeDequantizeLinear", "QAttention", "QGemm", "QEmbedLayerNormalization", "MatMulInteger16", "DynamicQuantizeLSTM",
        "MaxPoolingWithArgmax2D", "MaxUnpooling2D", "TransformTensorBilinear", "Landmarks2TransformMatrix", "Resampler",          // MediaPipe's additions to TensorFlow Lite
        "com.microsoft.MoE", "QMoE", "com.microsoft.LinearAttention", "com.microsoft.GatedDeltaNet", "com.microsoft.CausalConvWithState", "VarlenCausalConvWithState",
    };

    // Kernel instances (shared across operators)
    public MatMulKernel MatMul { get; }
    public LayerNormKernel LayerNorm { get; }
    public SoftmaxKernel Softmax { get; }
    public ElementWiseKernels ElementWise { get; }

    /// <summary>
    /// The random operators output their distribution's MEAN instead of a sample: RandomNormal / RandomNormalLike give <c>mean</c>, RandomUniform / RandomUniformLike
    /// <c>(low + high) / 2</c>. For a graph that samples where a caller wants the expected value: the Stable Diffusion VAE encoders exported to ONNX sample their
    /// posterior inside the graph (<c>mean + std * RandomNormalLike</c>, output <c>latent_sample</c>), so every encode differed by ~1e-2 in nearly every latent value
    /// (Lore, 2026-11-26, sd_turbo and SD 1.5); at the mean they give the posterior mean, the deterministic encode. Bernoulli and Multinomial still sample (their mean is
    /// not one of their outcomes); <see cref="RandomSeed"/> makes them repeat. Off by default (ONNX semantics).
    /// </summary>
    public bool RandomAtMean { get; set; }

    /// <summary>
    /// Null (the default): a random operator without its own <c>seed</c> attribute draws fresh values every run (ONNX semantics). Set: each one is seeded from this value
    /// and its node's output name, so every run with the same seed gives the same values, and different nodes still differ. A <c>seed</c> attribute in the model wins.
    /// </summary>
    public int? RandomSeed { get; set; }

    /// <summary>The seed a random operator uses (see <see cref="RandomSeed"/>): the model's own <c>seed</c> attribute, else one derived from <see cref="RandomSeed"/> and the
    /// node's first output name (FNV-1a: string.GetHashCode differs per process), else a fresh one.</summary>
    internal int SeedFor(OnnxOpContext ctx)
    {
        int own = ctx.GetInt("seed", 0);
        if (own != 0) return own;
        if (RandomSeed is int session)
        {
            uint h = 2166136261u;
            foreach (char c in ctx.OutputNames.Length > 0 ? ctx.OutputNames[0] : "") { h ^= c; h *= 16777619u; }
            h ^= (uint)session; h *= 16777619u;
            int s = (int)(h & 0x7FFFFFFF);
            return s == 0 ? 1 : s;
        }
        return Random.Shared.Next(1, int.MaxValue);
    }

    public Conv2DKernel Conv2D { get; }
    public Conv1DKernel Conv1D { get; }

    /// <summary>The LSTM recurrence as a GPU kernel - see <see cref="Kernels.RecurrentKernels"/>
    /// for why the host path it replaces was unusable in a browser.</summary>
    public RecurrentKernels Recurrent { get; }
    /// <summary>RNN, GRU and LSTM with activation functions, limits and lengths of a model's own.</summary>
    public RecurrentOptionKernels RecurrentOptions { get; }
    public ShortConvKernel ShortConv { get; }
    public GatedDeltaNetKernel GatedDeltaNetScan { get; }
    public GatedDeltaNetOps GatedDeltaNetOps { get; }
    /// <summary>Qwen4 hyper-connection kernels (stateless; nothing to dispose).</summary>
    public HyperConnectionKernels HyperConnection { get; }
    public InklingKernels Inkling { get; }
    public Mamba2Kernels Mamba2 { get; }
    /// <summary>Block keys, scores and selection of Qwen4's sparse attention (stateless).</summary>
    public SparseAttentionKernels SparseAttention { get; }
    /// <summary>Qwen4 PLE kernels (stateless).</summary>
    public PleKernels Ple { get; }
    /// <summary>Per-step state of the recurrent mixers (Gated DeltaNet scan + conv history, PLE conv history). Set by the
    /// session for the duration of a decode-mode run; null = those operators recompute from a zero state.</summary>
    public RecurrentStateCache? RecurrentState { get; set; }
    /// <summary>The pictures in the context of a session loaded for them (the session owns it), else null: what stands in the place of their tokens, and the rotary positions of all tokens.</summary>
    public ContextPictures? Pictures { get; internal set; }
    /// <summary>Host side of Qwen4's PLE (n-gram hash + row reads); set by the session for a model with a PLE table, else null.</summary>
    public GGUF.PleEmbedSource? PleSource { get; set; }
    /// <summary>The token of the steps to come, when the host knows it before they run: see <see cref="Operators.PleStep"/>.</summary>
    internal PleStep? PleStep { get; set; }
    private PleRows? _pleRows;
    /// <summary>Where <see cref="PLEEmbedOperator"/> puts the rows of a prompt.</summary>
    internal PleRows PleRows => _pleRows ??= new PleRows(Accelerator);
    /// <summary>The experts of a model whose expert tensors are not on the device whole (the session owns it and sets it at load); null = they are.
    /// The MoE operator makes the experts its router picked resident there and reads them from its slots.</summary>
    internal ExpertStore? Experts { get; set; }
    /// <summary>The experts of a mixture-of-experts model are chosen on the device; null: on the host. The session's, as the store is.</summary>
    internal ExpertRouting? Routing { get; set; }
    public ActivationKernels Activations { get; }
    public ReductionKernels Reductions { get; }
    public PoolingKernels Pooling { get; }
    public NormalizationKernels Normalization { get; }
    /// <summary>Gradient kernels for the training autograd.</summary>
    public Training.BackwardKernels Backward { get; }
    public TransposeKernel Transpose { get; }
    public GatherKernel Gather { get; }
    /// <summary>The 2D Conv as an implicit GEMM (fp16 weights): see <see cref="Kernels.Conv2DGemm"/>.</summary>
    public Kernels.Conv2DGemm ConvGemm { get; }

    /// <summary>GPU scatter for ScatterElements / ScatterND (both were no-ops before it existed).</summary>
    public ScatterKernel Scatter { get; }
    public PadKernel Pad { get; }
    /// <summary>Readings between the elements of pictures and volumes (GridSample, AffineGrid, RoiAlign).</summary>
    public SamplingKernels Sampling { get; }
    /// <summary>Fourier transforms and the sum of overlapping blocks (DFT, STFT, Col2Im).</summary>
    public SignalKernels Signal { get; }
    /// <summary>Attention with a mask over scores that are laid out (Attention, FlexAttention).</summary>
    public MaskedAttentionKernels MaskedAttention { get; }
    /// <summary>Rotary positions, linear attention, causal convolution, cache writes, products with a matrix a row.</summary>
    public SequenceKernels Sequence { get; }
    /// <summary>Codes of a few bits packed into bytes (Pack, Unpack).</summary>
    public PackedCodeKernels PackedCode { get; }
    /// <summary>Steps of Momentum, Adagrad and Adam.</summary>
    public OptimizerKernels Optimizer { get; }
    /// <summary>The weights of a few bits that the session keeps as they are in the file (MatMulNBits, GatherBlockQuantized); null if the model has none. The registry frees them.</summary>
    public Graph.PackedWeights? PackedWeights { get; internal set; }
    /// <summary>Weights of a few bits in blocks (MatMulNBits, GatherBlockQuantized), given as tensors.</summary>
    public BlockWeightKernels BlockWeights { get; }
    /// <summary>Kernels of the smaller operators of ONNX Runtime (domain com.microsoft).</summary>
    public ContribKernels Contrib { get; }
    /// <summary>Kernels of the operators MediaPipe adds to TensorFlow Lite.</summary>
    public MediaPipeKernels MediaPipe { get; }
    /// <summary>Kernels for recurrent operators over many texts at once.</summary>
    public StreamKernels Streams { get; }
    /// <summary>Walsh-Hadamard transforms.</summary>
    public FWHTKernel Hadamard { get; }
    /// <summary>The mixtures of experts of ONNX Runtime.</summary>
    public PackedExpertKernels PackedExperts { get; }
    /// <summary>Decision trees.</summary>
    public TreeKernels Trees { get; }
    /// <summary>Changes the length of an axis by weighted sums along it (Resize).</summary>
    public ResampleKernel Resample { get; }
    public ConvTranspose2DKernel ConvTranspose { get; }

    /// <summary>1-D transposed convolution - every neural vocoder upsamples with these.</summary>
    public Kernels.ConvTranspose1DKernel ConvTranspose1D { get; }
    /// <summary>Transposed convolutions in three dimensions, in groups, dilated, or with different strides and paddings per dimension.</summary>
    public Kernels.ConvTransposeNDKernel ConvTransposeND { get; }
    public Kernels.ConvNDKernel ConvND { get; }
    public Kernels.FusedDequantMatMul FusedDequant { get; }
    public Kernels.FusedDequantGather FusedDequantGather { get; }
    public Kernels.MoEKernels MoE { get; }
    public Kernels.RoPEKernel RoPE { get; }
    public Kernels.FusedAttentionKernel FusedAttention { get; }
    public Kernels.SliceKernel Slice { get; }
    public Kernels.ConcatKernel Concat { get; }
    public Kernels.MissingElementWiseKernels MissingElementWise { get; }
    /// <summary>Widens NATIVE int8/uint8 quantized weights to fp32 at use (see <see cref="Kernels.IntConvertKernels"/>).</summary>
    public Kernels.IntConvertKernels IntConvert { get; }
    /// <summary>QuantizeLinear and DequantizeLinear, with one scale, one an index of an axis or one a block.</summary>
    public QuantizeLinearKernels QuantizeLinear { get; }
    /// <summary>Approach-(i) precision-aware op kernels (read+write low-p activations, no fp32 temp).
    /// Used by <see cref="IPrecisionAwareOperator"/> implementations under the F16 executor path.</summary>
    public Kernels.PrecisionAwareKernels PrecisionAware { get; }

    /// <summary>
    /// GGML quantization type per quantized-weight tensor name, set by the GGUF loader
    /// alongside <c>OnnxOpContext.QuantizedWeights</c> (which carries only the raw byte
    /// views). Operators that route a tensor to a fused dequant kernel MUST resolve its
    /// type here - a quantized view without a type is an error, never "assume Q4_0"
    /// (decoding one GGML layout as another produces silent garbage; see the K-quant
    /// landmine, DevComms seven P1 thread 2026-06-11). Session-scoped: lives on the
    /// registry because the registry already flows to every operator, keeping
    /// GraphExecutor's plumbing untouched.
    /// </summary>
    public IReadOnlyDictionary<string, GGUF.GGMLType>? QuantizedWeightTypes { get; set; }

    public OperatorRegistry(Accelerator accelerator)
    {
        _accelerator = accelerator;

        // Create kernel instances
        MatMul = new MatMulKernel(accelerator);
        LayerNorm = new LayerNormKernel(accelerator);
        Softmax = new SoftmaxKernel(accelerator);
        ElementWise = new ElementWiseKernels(accelerator);
        Conv2D = new Conv2DKernel(accelerator);
        Conv1D = new Conv1DKernel(accelerator);
        Recurrent = new RecurrentKernels(accelerator); RecurrentOptions = new RecurrentOptionKernels(accelerator);
        ShortConv = new ShortConvKernel(accelerator);
        GatedDeltaNetScan = new GatedDeltaNetKernel(accelerator);
        GatedDeltaNetOps = new GatedDeltaNetOps(accelerator);
        HyperConnection = new HyperConnectionKernels(accelerator);
        Inkling = new InklingKernels(accelerator);
        Mamba2 = new Mamba2Kernels(accelerator);
        SparseAttention = new SparseAttentionKernels(accelerator);
        Ple = new PleKernels(accelerator);
        Activations = new ActivationKernels(accelerator);
        Reductions = new ReductionKernels(accelerator);
        Pooling = new PoolingKernels(accelerator);
        Normalization = new NormalizationKernels(accelerator);
        Backward = new Training.BackwardKernels(accelerator);
        Transpose = new TransposeKernel(accelerator);
        Gather = new GatherKernel(accelerator);
        ConvGemm = new Kernels.Conv2DGemm(accelerator);
        Scatter = new ScatterKernel(accelerator);
        Pad = new PadKernel(accelerator);
        Resample = new ResampleKernel(accelerator); Sampling = new SamplingKernels(accelerator); Signal = new SignalKernels(accelerator);
        MaskedAttention = new MaskedAttentionKernels(accelerator); Sequence = new SequenceKernels(accelerator); PackedCode = new PackedCodeKernels(accelerator);
        Optimizer = new OptimizerKernels(accelerator); Trees = new TreeKernels(accelerator); BlockWeights = new BlockWeightKernels(accelerator); Contrib = new ContribKernels(accelerator); MediaPipe = new MediaPipeKernels(accelerator); PackedExperts = new PackedExpertKernels(accelerator); Hadamard = new FWHTKernel(accelerator); Streams = new StreamKernels(accelerator);
        ConvTranspose = new ConvTranspose2DKernel(accelerator);
        ConvTranspose1D = new Kernels.ConvTranspose1DKernel(accelerator); ConvTransposeND = new Kernels.ConvTransposeNDKernel(accelerator); ConvND = new Kernels.ConvNDKernel(accelerator);
        FusedDequant = new Kernels.FusedDequantMatMul(accelerator);
        FusedDequantGather = new Kernels.FusedDequantGather(accelerator);
        MoE = new Kernels.MoEKernels(accelerator);
        RoPE = new Kernels.RoPEKernel(accelerator);
        FusedAttention = new Kernels.FusedAttentionKernel(accelerator);
        Slice = new Kernels.SliceKernel(accelerator);
        Concat = new Kernels.ConcatKernel(accelerator);
        MissingElementWise = new Kernels.MissingElementWiseKernels(accelerator);
        IntConvert = new Kernels.IntConvertKernels(accelerator);
        QuantizeLinear = new QuantizeLinearKernels(accelerator);
        PrecisionAware = new Kernels.PrecisionAwareKernels(accelerator);

        // Register built-in operators
        RegisterBuiltins();
    }

    // Zero-bias cache for Conv ops without an explicit bias input.
    // Keyed by outC so any number of biasless convs with the same channel count
    // share a single GPU zero buffer. Lifetime is bound to the registry — buffers
    // are disposed in Dispose(). This avoids leaking one permanent buffer per
    // biasless-conv invocation through a multi-inference session.
    private readonly Dictionary<int, MemoryBuffer1D<float, Stride1D.Dense>> _zeroBiasCache = new();

    public ArrayView1D<float, Stride1D.Dense> GetOrCreateZeroBias(int outC)
    {
        if (!_zeroBiasCache.TryGetValue(outC, out var buf))
        {
            buf = _accelerator.Allocate1D(new float[outC]);
            _zeroBiasCache[outC] = buf;
        }
        return buf.View;
    }

    /// <summary>
    /// Convolutions with a BatchNormalization folded in (GraphOptimizer's "convbn" pass): the folded bias of each, keyed by its weight's buffer and offset. The weight itself is
    /// folded IN PLACE on the first run (the pass only fuses a weight no other node reads), so this entry is also the record that it was: a second fold would scale it twice.
    /// Lifetime is the registry's (disposed with it).
    /// </summary>
    internal readonly Dictionary<(MemoryBuffer Buffer, long Offset), MemoryBuffer1D<float, Stride1D.Dense>> FoldedConvBias = new();

    public void Register(IOnnxOperator op) => _ops[op.OpType] = op;

    public IOnnxOperator Resolve(string opType)
        => _ops.TryGetValue(opType, out var op) ? op
           : throw new NotSupportedException($"Unsupported ONNX operator: {opType}");

    public bool IsSupported(string opType) => _ops.ContainsKey(opType);

    public IReadOnlyList<string> SupportedOps => _ops.Keys.ToList();

    private void RegisterBuiltins()
    {
        // Tier 1: Essential ops
        Register(new MatMulOperator(this));
        Register(new ReluOperator(this));
        Register(new GeluOperator(this));
        Register(new AddOperator(this));
        Register(new MulOperator(this));
        Register(new SubOperator(this));
        Register(new ReshapeOperator(this));
        Register(new TransposeOperator(this));
        Register(new SoftmaxOperator(this));
        Register(new LayerNormOperator(this));
        Register(new UnsqueezeOperator(this));
        Register(new SqueezeOperator(this));
        Register(new FlattenOperator(this));
        Register(new ConcatOperator(this));
        Register(new GatherOperator(this));
        Register(new ScatterNDOperator(this));
        Register(new ClipOperator(this));

        // Tier 2: Common ops
        Register(new SigmoidOperator(this));
        Register(new TanhOperator(this));
        Register(new BatchNormOperator(this));
        Register(new GlobalAvgPoolOperator(this));
        Register(new ReduceMeanOperator(this));
        Register(new ReduceSumOperator(this));
        Register(new SqrtOperator(this));
        Register(new SinOperator(this));
        Register(new CosOperator(this));
        Register(new TanOperator(this));
        Register(new ExpOperator(this));
        Register(new NegOperator(this));
        Register(new DivOperator(this));
        Register(new AbsOperator(this));
        Register(new ErfOperator(this));
        Register(new PowOperator(this));
        Register(new WhereOperator(this));
        Register(new ReciprocalOperator(this));
        Register(new MaxPoolOperator(this));
        Register(new AveragePoolOperator(this));
        Register(new ResizeOperator(this));
        Register(new PadOperator(this));
        Register(new ConvTransposeOperator(this));
        Register(new ArgMaxOperator(this));
        Register(new GatherNDOperator(this));
        Register(new ConvOperator(this));
        Register(new SplitOperator(this));
        Register(new SliceOperator(this));
        Register(new DropoutOperator(this));
        Register(new GemmOperator(this));
        Register(new MoEOperator(this));
        Register(new InstanceNormOperator(this));
        Register(new GroupNormOperator(this));
        Register(new ConstantOperator());
        Register(new CeilOperator(this));
        Register(new LogOperator(this));
        Register(new MinOperator(this));
        Register(new MaxOnnxOperator(this));
        Register(new ReduceMaxOperator(this));
        Register(new ReduceMinOperator(this));
        Register(new CastOperator(this));
        Register(new FloorOperator(this));
        Register(new ResizeOperator(this, "Upsample"));
        Register(new ShapeOperator(this));
        Register(new SiLUOperator(this));
        Register(new SwiGLUOperator(this));
        Register(new GeGLUOperator(this));
        Register(new LeakyReluOperator(this));
        Register(new ExpandOperator(this));
        Register(new TileOperator(this));
        Register(new GatherElementsOperator(this));
        Register(new ModOperator(this));
        Register(new CumSumOperator(this));
        Register(new CumProdOperator(this));
        Register(new LogCumSumExpOperator(this));
        Register(new OneHotOperator(this));
        Register(new EqualOperator(this));
        Register(new GreaterOperator(this));
        Register(new LessOperator(this));
        Register(new LessOrEqualOperator(this));
        Register(new GreaterOrEqualOperator(this));
        Register(new AndOperator(this));
        Register(new OrOperator(this));
        Register(new XorOperator(this));
        Register(new IsNaNOperator(this));
        Register(new NotOperator(this));
        Register(new ConstantOfShapeOperator(this));
        Register(new RangeOperator(this));
        Register(new HardSigmoidOperator(this));
        Register(new HardSwishOperator(this));

        Register(new NonZeroOperator(this));

        // Operators from #2
        Register(new DepthToSpaceOperator(_accelerator));
        Register(new TopKOperator(_accelerator));
        Register(new SignOperator(_accelerator));

        // General tensor operations
        Register(new EinsumOperator(this));

        // Trig / hyperbolic
        Register(new AcosOperator(this));
        Register(new AcoshOperator(this));
        Register(new AsinOperator(this));
        Register(new AsinhOperator(this));
        Register(new AtanOperator(this));
        Register(new FusedAtan2Operator(this));
        Register(new FusedInstanceNormOperator(this));
        Register(new AtanhOperator(this));
        Register(new CoshOperator(this));
        Register(new SinhOperator(this));

        // Activations
        Register(new EluOperator(this));
        Register(new SwishOperator(this));
        Register(new Log1pOperator(this));
        Register(new Expm1Operator(this));
        Register(new BinarizerOperator(this));
        Register(new CeluOperator(this));
        Register(new SeluOperator(this));
        Register(new SoftplusOperator(this));
        Register(new SoftsignOperator(this));
        Register(new MishOperator(this));
        Register(new ThresholdedReluOperator(this));
        Register(new PReluOperator(this));
        Register(new LogSoftmaxOperator(this));
        Register(new HardmaxOperator(this));

        // Math / utility
        Register(new RoundOperator(this));
        Register(new IsInfOperator(this));
        Register(new ShrinkOperator(this));
        Register(new IdentityOperator(this));
        Register(new SizeOperator(this));
        Register(new ArgMinOperator(this));
        Register(new SumOperator(this));
        Register(new MeanOperator(this));

        // Reduce variants
        Register(new ReduceProdOperator(this));
        Register(new ReduceL1Operator(this));
        Register(new ReduceL2Operator(this));
        Register(new ReduceSumSquareOperator(this));
        Register(new ReduceLogSumOperator(this));
        Register(new ReduceLogSumExpOperator(this));

        // Pooling
        Register(new GlobalMaxPoolOperator(this));

        // Spatial
        Register(new SpaceToDepthOperator(this));
        Register(new TriluOperator(this));
        Register(new ScatterElementsOperator(this));
        Register(new NonMaxSuppressionOperator(this));

        // Bitwise
        Register(new BitwiseAndOperator(this));
        Register(new BitwiseOrOperator(this));
        Register(new BitwiseXorOperator(this));
        Register(new BitwiseNotOperator(this));
        Register(new BitShiftOperator(this));

        // Quantization
        Register(new DequantizeLinearOperator(this));
        Register(new QuantizeLinearOperator(this));
        Register(new DynamicQuantizeLinearOperator(this));

        // Utility
        Register(new CastLikeOperator(this));
        Register(new BitCastOperator(this));
        Register(new CompressOperator(this));
        Register(new EyeLikeOperator(this));
        Register(new LRNOperator(this));
        Register(new MeanVarianceNormalizationOperator(this));
        Register(new ReverseSequenceOperator(this));
        Register(new ScatterOperator(this));
        Register(new UniqueOperator(this));

        // Random
        Register(new RandomNormalOperator(this));
        Register(new RandomNormalLikeOperator(this));
        Register(new RandomUniformOperator(this));
        Register(new RandomUniformLikeOperator(this));
        Register(new MultinomialOperator(this));

        // Window functions
        Register(new HannWindowOperator(this));
        Register(new HammingWindowOperator(this));
        Register(new BlackmanWindowOperator(this));

        // Loss functions
        Register(new NegativeLogLikelihoodLossOperator(this));
        Register(new SoftmaxCrossEntropyLossOperator(this));

        // Remaining ONNX operators (batch 4 — full coverage)
        Register(new LpNormalizationOperator(this)); Register(new GlobalLpPoolOperator(this));
        Register(new LpPoolOperator(this)); Register(new DetOperator(this));
        Register(new BernoulliOperator(this)); Register(new CenterCropPadOperator(this));
        Register(new MaxRoiPoolOperator(this)); Register(new MaxUnpoolOperator(this));
        Register(new ImageDecoderOperator(this)); Register(new AffineGridOperator(this));
        Register(new GridSampleOperator(this)); Register(new Col2ImOperator(this));
        Register(new DeformConvOperator(this)); Register(new RoiAlignOperator(this));
        Register(new ConvIntegerOperator(this)); Register(new MatMulIntegerOperator(this)); Register(new MatMulIntegerToFloatOperator(this));
        Register(new AffineOperator(this));
        Register(new CDistOperator(this));
        Register(new CropAndResizeOperator(this));
        Register(new MaxpoolWithMaskOperator(this));
        Register(new PoolWithPlacesOperator(this, false)); Register(new PoolWithPlacesOperator(this, true)); Register(new TransformTensorBilinearOperator(this)); Register(new ResamplerOperator(this)); Register(new LandmarksToMatrixOperator(this));
        Register(new UnfoldTensorOperator(this));
        Register(new NGramRepeatBlockOperator(this));
        Register(new WordConvEmbeddingOperator(this));
        Register(new MRotaryEmbeddingOperator(this));
        Register(new GatedRMSNormOperator(this));
        Register(new BranchwiseRMSNormOperator(this));
        Register(new EngramGateOperator(this));
        Register(new HyperConnectionPreMixOperator(this));
        Register(new HyperConnectionPostMixOperator(this));
        Register(new MoEGroupRouterOperator(this));
        Register(new MatMulBnb4Operator(this));
        Register(new ConvTransposeWithDynamicPadsOperator(this));
        Register(new InverseOperator(this));
        Register(new DynamicTimeWarpingOperator(this));
        Register(new BifurcationDetectorOperator(this));
        Register(new ContribMoEOperator(this)); Register(new QMoEOperator(this)); Register(new ContribLinearAttentionOperator(this));
        Register(new ContribGatedDeltaNetOperator(this));
        Register(new ContribCausalConvWithStateOperator(this));
        Register(new VarlenCausalConvWithStateOperator(this));
        foreach (string op in Graph.QuantizedLowering.OpTypes) Register(new LoweredOperator(op));
        Register(new DFTOperatorImpl(this)); Register(new STFTOperatorImpl(this));
        Register(new MelWeightMatrixOperatorImpl(this));
        Register(new SequenceConstructOperator(this)); Register(new SequenceEmptyOperator(this));
        Register(new SequenceAtOperator(this)); Register(new SequenceInsertOperator(this));
        Register(new SequenceEraseOperator(this)); Register(new SequenceLengthOperator(this));
        Register(new SequenceMapOperator(this)); Register(new ConcatFromSequenceOperator(this));
        Register(new SplitToSequenceOperator(this));
        Register(new OptionalOperator(this)); Register(new OptionalGetElementOperator(this));
        Register(new OptionalHasElementOperator(this));
        Register(new StringConcatOperator(this)); Register(new StringNormalizerOperator(this));
        Register(new StringSplitOperator(this));
        Register(new IfOperator(this)); Register(new LoopOperator(this)); Register(new ScanOperator(this));
        Register(new RNNOperatorImpl(this)); Register(new LSTMOperatorImpl(this)); Register(new GRUOperatorImpl(this)); Register(new AttnLSTMOperator(this)); Register(new GatherPackedOperator(this)); Register(new MatMulPackedOperator(this)); Register(new MatMulFpQ4Operator(this));
        Register(new SkipAddOperator(this)); Register(new ComplexProductOperator(this, false)); Register(new ComplexProductOperator(this, true)); Register(new RelativePositionBiasOperator(this)); Register(new ContribSwiGLUOperator(this)); Register(new GemmaRotaryOperator(this));

        // Language models (opset 23 and later), packed codes, training steps, ai.onnx.ml
        Register(new OnnxAttentionOperator(this)); Register(new FlexAttentionOperator(this)); Register(new RotaryEmbeddingOperator(this)); Register(new LinearAttentionOperator(this));
        Register(new CausalConvWithStateOperator(this)); Register(new TensorScatterOperator(this)); Register(new GroupedMatMulOperator(this));
        Register(new PackOperator(this)); Register(new UnpackOperator(this)); Register(new DequantizePackedOperator(this));
        Register(new MomentumOperator(this)); Register(new AdagradOperator(this)); Register(new AdamOperator(this));
        Register(new ArrayFeatureExtractorOperator(this)); Register(new TreeEnsembleOperator(this)); Register(new TfIdfVectorizerOperator(this));

        // ONNX Runtime's own (com.microsoft); those that are several ONNX operators in one are rewritten before a graph runs
        foreach (string op in Graph.ContribLowering.OpTypes) Register(new LoweredOperator(op));
        Register(new ContribAttentionOperator(this)); Register(new MultiHeadAttentionOperator(this)); Register(new GroupQueryAttentionOperator(this)); Register(new MultiHeadLatentAttentionOperator(this)); Register(new DecoderMaskedMultiHeadAttentionOperator(this)); Register(new SparseAttentionOperator(this)); Register(new FastWalshHadamardOperator(this)); Register(new ContribRotaryEmbeddingOperator(this));
        Register(new QuickGeluOperator(this)); Register(new FusedMatMulOperator(this)); Register(new FusedMatMulOperator(this, "TransposeMatMul")); Register(new EmbedLayerNormalizationOperator(this));
        Register(new MatMulNBitsOperator(this)); Register(new GatherBlockQuantizedOperator(this));

        // Fused operators (created by GraphOptimizer)
        Register(new FusedLinearOperator(this));
        Register(new FusedScaledMatMulOperator(this));
        // gemma4 fused-attention layer (graph builder emits per-layer nodes)
        Register(new RoPEOperator(this));
        Register(new FusedAttentionOperator(this));
        Register(new ChunkedAttentionOperator(this));
        // True RMSNorm (every RMS decoder: llama/mistral/qwen/gemma). Distinct from the
        // mean-centered LayerNormalization — see RMSNormOperator.
        Register(new RMSNormOperator(this));
        // Training autograd gradient ops (Operators/TrainingOperators.cs)
        Register(new RMSNormGradOperator(this));
        Register(new SwiGLUGradOperator(this));
        Register(new RoPEGradOperator(this));
        Register(new SoftmaxCrossEntropyLossGradOperator(this));
        Register(new FusedAttentionGradOperator(this));
        Register(new MatMulGradInputOperator(this));
        Register(new HeadLossAndGradOperator(this));
        Register(new LoraLinearOperator(this));
        Register(new MatMulGroupOperator(this));
        Register(new GatedMatMulOperator(this));
        Register(new GateUpSwiGLUDownOperator(this));
        Register(new LoraLinearGradOperator(this));
        Register(new GatherRowsGradOperator(this));
        // ORT contrib alias of RMSNorm (Florence / Phi vision encoders, etc.).
        Register(new SimplifiedLayerNormalizationOperator(this));
        Register(new ShortConvOperator(this));
        Register(new GatedDeltaNetOperator(this));
        Register(new HCExpandOperator(this));
        Register(new HCNormOperator(this));
        Register(new HCGateOperator(this));
        Register(new HCMixOperator(this));
        Register(new HCCombineOperator(this));
        Register(new PLEEmbedOperator(this));
        Register(new PictureRowsOperator(this));
        Register(new BlockSelectOperator(this));
        Register(new PLEGateOperator(this));
        Register(new PLEConvOperator(this));
        Register(new Mamba2Operator(this)); Register(new CausalTapsOperator(this)); Register(new DepthMixOperator(this)); Register(new RowClipOperator(this)); Register(new HeadLinearOperator(this));
        Register(new AddRMSNormOperator(this));
        Register(new NormAddOperator(this));
        Register(new DenseGateOperator(this)); Register(new NormFirstHalfOperator(this)); Register(new GateSecondHalfOperator(this));
        Register(new RoPEPairOperator(this)); Register(new NormTurnPairOperator(this));
    }

    /// <summary>
    /// Compiled subgraph plans for control-flow bodies (If/Loop/Scan), reused across executions.
    /// </summary>
    /// <remarks>
    /// <para>
    /// ⚠️ Lives on the REGISTRY, which is per-session, so these die with the session that made them. A
    /// static cache would outlive the accelerator and hand a disposed device's buffers to the next one.
    /// </para>
    /// <para>
    /// Keyed by input-shape signature, and each entry also holds the subgraph REFERENCE so a lookup can
    /// confirm identity rather than trust a hash. Two different subgraphs with the same input shapes are
    /// ordinary; silently running one in place of the other would not be.
    /// </para>
    /// </remarks>
    internal readonly Dictionary<string, List<SubgraphPlan>> SubgraphPlans = new();

    /// <summary>One compiled control-flow body: its executor and the constants it owns.</summary>
    internal sealed class SubgraphPlan : IDisposable
    {
        public object Subgraph = null!;
        public Graph.GraphExecutor Executor = null!;
        /// <summary>Initializers and Constant-node tables, allocated ONCE instead of per execution.</summary>
        public Dictionary<string, Tensors.Tensor> Constants = null!;

        /// <summary>
        /// The pool <see cref="Constants"/> were allocated from. A plan whose pool has been disposed is
        /// DEAD and must be rebuilt - see the check in <c>SubgraphRunner.GetOrBuildPlan</c>.
        /// </summary>
        /// <remarks>
        /// 🔴 THIS CACHE OUTLIVES THE POOL IT BORROWED FROM. Plans are cached on the REGISTRY (session
        /// lifetime), while the constants come from <c>ctx.Pool</c> - the pool owned by whichever
        /// SHAPE-SPECIALISED executor happened to be running. <c>InferenceSession.ResolveExecutor</c>
        /// LRU-evicts and disposes those executors as input shapes change, so the constants are freed
        /// while the plan stays cached and reusable.
        /// <para>
        /// ⚠️ And the cache key makes it certain rather than unlikely: the signature is the SUBGRAPH's
        /// own input shapes, which for ZipVoice's relative-position <c>If</c> are <c>[1]</c> scalars -
        /// IDENTICAL for every utterance length. So a plan built while speaking one sentence is reused
        /// verbatim for the next, pointing at buffers that the shape change already freed. MEASURED
        /// 2026-09-04: a 250-character utterance bound a disposed 4-byte constant and died in
        /// <c>createBindGroup</c> with "Failed to convert value to 'GPUBuffer'".
        /// </para>
        /// </remarks>
        public Tensors.BufferPool? ConstantsPool;
        // See OperatorRegistry.Dispose: these are dropped rather than disposed, because a GraphExecutor
        // unloads kernel modules that the registry's own kernels share.
        public void Dispose() { }
    }

    private int _scratchPins;
    /// <summary>A captured graph binds the kernels' scratch from now on (+1) or no longer (-1).</summary>
    internal void PinScratch(int by) => Interlocked.Add(ref _scratchPins, by);
    /// <summary>Whether a captured graph binds the kernels' scratch.</summary>
    internal bool ScratchPinned => Volatile.Read(ref _scratchPins) > 0;

    /// <summary>Bytes of the convolutions' scratch that larger buffers replaced and <see cref="FreeRetiredScratch"/> would free: 0 while a captured graph exists, which may have been recorded with one of them. A pool's own pin
    /// (<see cref="Tensors.BufferPool.Pin"/>) does not tell: an executor compiled after the capture has another pool and the same kernels.</summary>
    internal long RetiredScratchBytes => ScratchPinned ? 0 : Conv2D.RetiredScratchBytes;

    /// <summary>Frees those buffers, under the same rules as <see cref="ReleaseScratch"/>; the scratch in use stays.</summary>
    internal long FreeRetiredScratch() => ScratchPinned ? 0 : Conv2D.FreeRetiredScratch();

    /// <summary>Frees the scratch the kernels keep between runs and allocate again when they need it: Winograd and split-K, channels-last copies, split keys and values, attention's partial results, the packed activations of quantized products. Only when every
    /// launch issued so far has finished. While a captured graph exists (<see cref="PinScratch"/>) nothing is freed: it replays its launches with these buffers. Returns the bytes freed.</summary>
    internal long ReleaseScratch()
    {
        if (ScratchPinned) return 0;
        long freed = Conv2D.ReleaseScratch() + ConvGemm.ReleaseScratch() + FusedAttention.ReleaseScratch() + FusedDequant.ReleaseScratch() + FusedDequantGather.ReleaseScratch() + Scatter.ReleaseScratch();
        foreach (var op in _ops.Values) freed += op switch { FusedAttentionOperator attention => attention.ReleaseScratch(), FusedLinearOperator linear => linear.ReleaseScratch(), _ => 0 };
        return freed;
    }

    public void Dispose()
    {
        // ⚠️ Cached subgraph executors are dropped, NOT disposed, and that is deliberate.
        //
        // GraphExecutor.Dispose tears down its ElementWise/Normalization/PrecisionAware kernels, and ILGPU
        // caches compiled kernels per ACCELERATOR - so unloading a module here pulls it out from under the
        // registry's own kernels, which are disposed a few lines below. MEASURED: 0xC0000005 inside
        // cuModuleUnload during teardown.
        //
        // Nothing regresses by not disposing them: before the plan cache existed, a control-flow body built
        // a BRAND NEW executor on every execution and disposed none of them. One executor per (subgraph,
        // input shape) is strictly less than one per call. Making these individually disposable is a real
        // improvement, but it is a change to kernel OWNERSHIP and belongs with that work, not smuggled in
        // behind a caching fix.
        SubgraphPlans.Clear();
        // Dispose operator instances that hold GPU param buffers.
        foreach (var op in _ops.Values)
            if (op is IDisposable d) try { d.Dispose(); } catch { }
        // Dispose kernel instances explicitly. Do NOT use reflection —
        // it catches the Accelerator property (IDisposable) which we don't own.
        // Disposing the shared Accelerator destroys the GPU device and causes
        // "obj null or undefined" on WebGPU for all subsequent operations.
        try { _opParams?.Dispose(); _opParams = null; } catch { }
        try { _opTables?.Dispose(); _opTables = null; } catch { }
        try { ConvGemm.Dispose(); } catch { }
        try { (MatMul as IDisposable)?.Dispose(); } catch { }
        try { (LayerNorm as IDisposable)?.Dispose(); } catch { }
        try { (Softmax as IDisposable)?.Dispose(); } catch { }
        try { (ElementWise as IDisposable)?.Dispose(); } catch { }
        try { (Conv2D as IDisposable)?.Dispose(); } catch { }
        try { (Conv1D as IDisposable)?.Dispose(); } catch { }
        try { (ConvTranspose1D as IDisposable)?.Dispose(); } catch { }
        try { ConvTransposeND.Dispose(); } catch { }
        try { ConvND.Dispose(); } catch { }
        try { Sampling.Dispose(); } catch { }
        try { Inkling.Dispose(); } catch { }
        try { Mamba2.Dispose(); } catch { }
        try { HyperConnection.Dispose(); } catch { }
        try { (ShortConv as IDisposable)?.Dispose(); } catch { }
        try { (GatedDeltaNetScan as IDisposable)?.Dispose(); } catch { }
        try { (GatedDeltaNetOps as IDisposable)?.Dispose(); } catch { }
        try { (Activations as IDisposable)?.Dispose(); } catch { }
        try { (Reductions as IDisposable)?.Dispose(); } catch { }
        try { (Pooling as IDisposable)?.Dispose(); } catch { }
        try { (Normalization as IDisposable)?.Dispose(); } catch { }
        try { (Transpose as IDisposable)?.Dispose(); } catch { }
        try { (Gather as IDisposable)?.Dispose(); } catch { }
        try { (Scatter as IDisposable)?.Dispose(); } catch { }
        try { (Pad as IDisposable)?.Dispose(); } catch { }
        try { Resample.Dispose(); } catch { }
        try { Signal.Dispose(); } catch { }
        try { MaskedAttention.Dispose(); Sequence.Dispose(); PackedCode.Dispose(); Optimizer.Dispose(); Trees.Dispose(); BlockWeights.Dispose(); Hadamard.Dispose(); PackedWeights?.Dispose(); } catch { }
        try { (ConvTranspose as IDisposable)?.Dispose(); } catch { }
        try { (FusedDequant as IDisposable)?.Dispose(); } catch { }
        try { (FusedDequantGather as IDisposable)?.Dispose(); } catch { }
        try { _pleRows?.Dispose(); } catch { }
        try { PleSource?.ReleaseTable(); } catch { }
        try { (RoPE as IDisposable)?.Dispose(); } catch { }
        try { (FusedAttention as IDisposable)?.Dispose(); } catch { }
        try { (Slice as IDisposable)?.Dispose(); } catch { }
        try { (Concat as IDisposable)?.Dispose(); } catch { }
        try { (MissingElementWise as IDisposable)?.Dispose(); } catch { }
        try { (PrecisionAware as IDisposable)?.Dispose(); } catch { }
        try { Backward.Dispose(); } catch { }

        // Dispose cached zero-bias buffers (one per distinct outC seen).
        foreach (var b in _zeroBiasCache.Values) try { b.Dispose(); } catch { }
        _zeroBiasCache.Clear();
        foreach (var b in FoldedConvBias.Values) try { b.Dispose(); } catch { }
        FoldedConvBias.Clear();
    }
}
