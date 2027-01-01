using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;
using IV = ArrayView1D<int, Stride1D.Dense>;

public sealed partial class FusedDequantMatMul
{
    /// <summary>
    /// A prompt's rows (9 and more) times Q4_K, Q5_K, Q6_K, Q8_0 or Q4_0 with 16-bit inputs on packed dot products of bytes (<see cref="Kernels.PromptDots"/>), for WebGPU above all: an instruction takes four weights times four inputs, two of them give the exact product with 16 bits, and
    /// inputs and weights take a third of the traffic of 32-bit values. null = on WebGPU where the chip gained by it (<see cref="PacksByItself"/>). Env GGUF_PROMPT_DOTS=0 / 1.
    /// MEASURED 2026-12-31 in Chrome on an RTX 4070, microseconds, <see cref="PromptTiles"/> (up to 32 rows the tiled kernel) -> this: Q4_K 2560 -> 9728, 32 rows 1,027 -> 400, 64 rows 697 -> 429, 256 rows 1,453 -> 991; 9728 -> 2560, 256 rows 1,741 -> 1,302;
    /// 2560 -> 1024, 256 rows 510 -> 269; Q6_K 2560 -> 9728, 64 rows 619 -> 440, 256 rows 1,531 -> 1,292; 9728 -> 2560, 512 rows 2,857 -> 2,921, the only one of 56 that did not gain. 2560 -> 9728, 256 rows: Q5_K 1,759 -> 1,109, Q4_0 1,211 -> 960; Q8_0G 2048 -> 6144 802 -> 593, but 1024 -> 3072 with 64 rows 303 -> 359.
    /// On an RTX 2060 88 of 91 gain or are even: Q4_K 2560 -> 9728, 32 rows 3,003 -> 646, 256 rows 4,297 -> 3,435; 9728 -> 2560, 256 rows 5,688 -> 3,896; slower are 9 rows of Q8_0 2048 -> 6144 1,117 -> 1,333, 64 of Q4_K 1536 -> 256 400 -> 484 and 512 of Q6_K 2560 -> 9728 7,575 -> 8,320.
    /// </summary>
    public static bool? PromptDots = Environment.GetEnvironmentVariable("GGUF_PROMPT_DOTS") switch { "1" => true, "0" => false, _ => null };
    /// <summary>Inputs of 8 bits for <see cref="PromptDots"/>, as llama.cpp rounds them: half the products and little more than half the inputs to load. MEASURED 2026-12-31 in Chrome, a prompt of 1,024 tokens, 16 bits -> 8, tokens a second: Gemma 4 E4B Q4_K_M 2,198 -> 3,250 on an RTX 4070, 664 -> 1,078 on an RTX 2060; E2B Q4_0 7,637 -> 10,018 and 2,819 -> 3,741. null = as <see cref="Rounding"/> says. Env GGUF_PROMPT_BYTES=0 / 1.</summary>
    /// <remarks>Matrices of fewer than <see cref="PromptBytesMinWeights"/> weights keep 16 bits, as they do for single tokens (<see cref="PackedMinWeights"/>): 8 bits would save 30 to 80 us a product there (Chrome, RTX 2060, 256 x 320 to 1024 x 256), which few models would notice, and a small model answers the same whether a prompt is read at once or token by token.</remarks>
    internal static bool? PromptBytes = Environment.GetEnvironmentVariable("GGUF_PROMPT_BYTES") switch { "1" => true, "0" => false, _ => null };
    internal const long PromptBytesMinWeights = 1 << 18;
    private MemoryBuffer1D<uint, Stride1D.Dense>? _promptWords;
    private Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, int, int, int>? _promptRound, _promptRoundBytes;
    private readonly Dictionary<(GGMLType, bool Bytes, int Piece), Action<KernelConfig, ArrayView<F4>, ArrayView<W16>, FV, int, int, int>> _promptDots = new();
    private readonly Dictionary<(GGMLType, bool Bytes, int Piece), Action<KernelConfig, ArrayView<F4>, ArrayView<int>, FV, int, int, int>> _promptDotsWords = new();

    /// <summary>The size of the pieces a prompt's product with 8-bit inputs is cut into: null = <see cref="PieceOf"/>, 0 the largest, 1, 2 the smallest. For tests and timings.</summary>
    internal static int? PromptPiece = null;
    /// <summary>
    /// A group computes 64 rows x 32 outputs (0), 32 x 24 (1) or 16 x 16 (2). The large pieces load least, but the groups of a short prompt are too few to keep a card busy: small ones as long as there are at most about 600 of them.
    /// The limits fit an RTX 4070 and an RTX 2060 in Chrome (gen_prompt_dots.py has the numbers): at 620 the larger card still gains 11 % and the smaller one loses nothing yet with 9,728 outputs. Between 65 and 160 rows the largest
    /// piece is also passed over where it would leave half of its last 64 rows empty, except for Q6_K, whose weights cost most to unpack.
    /// </summary>
    internal static int PieceOf(GGMLType type, int M, int N)
    {
        static long Groups(int M, int N, int rows, int outputs) => (long)((M + rows - 1) / rows) * ((N + outputs - 1) / outputs);
        if (Groups(M, N, 16, 16) <= 620) return 2;
        return Groups(M, N, 32, 24) <= (type == GGMLType.Q6_K ? 410 : 430) || type != GGMLType.Q6_K && M <= 160 && (M - 1) / 32 % 2 == 0 ? 1 : 0;
    }

    private bool TryPromptDots(FV input, IV weights, FV output, int M, int K, int N, GGMLType type)
    {
        if (!(PromptDots ?? PromptTiles == null && PackedRows != false && PacksByItself(_accelerator)) || type is not (GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q6_K or GGMLType.Q8_0 or GGMLType.Q8_0G or GGMLType.Q4_0) || M <= RowsMax || K % 256 != 0 || !EnableTiledGemm || ForceTiledGemm || ForceGenericRows
            || _accelerator.AcceleratorType is not (AcceleratorType.WebGPU or AcceleratorType.Cuda or AcceleratorType.OpenCL) || _accelerator.MaxGroupSize.X < 64 || (long)(M + 63) * N > int.MaxValue || (long)(M + 63) * K > int.MaxValue
            || (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) != 0 || (((IContiguousArrayView)weights.BaseView).IndexInBytes & 15) != 0) return false;
        bool bytes = PromptBytes ?? Rounding == ProductRounding.LikeLlamaCpp && (long)K * N >= PromptBytesMinWeights; int piece = bytes ? PromptPiece ?? PieceOf(type, M, N) : 0; var form = (type, bytes, piece); var (rows, outputs) = bytes ? Kernels.PromptDots.BytesGroupOf(type, piece) : Kernels.PromptDots.GroupOf(type);
        var (to, groups) = RoundPrompt(input, M, K, N, rows, outputs, bytes);
        if (type is GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q8_0G)
        {
            if (!_promptDots.TryGetValue(form, out var kernel)) _promptDots[form] = kernel = _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<W16>, FV, int, int, int>(form switch
            {
                (GGMLType.Q4_K, false, _) => Kernels.PromptDots.Q4_K, (GGMLType.Q5_K, false, _) => Kernels.PromptDots.Q5_K, (_, false, _) => Kernels.PromptDots.Q8_0G,
                (GGMLType.Q4_K, _, 2) => Kernels.PromptDots.Bytes_Q4_K_Least, (GGMLType.Q5_K, _, 2) => Kernels.PromptDots.Bytes_Q5_K_Least, (_, _, 2) => Kernels.PromptDots.Bytes_Q8_0G_Least,
                (GGMLType.Q4_K, _, 1) => Kernels.PromptDots.Bytes_Q4_K_Few, (GGMLType.Q5_K, _, 1) => Kernels.PromptDots.Bytes_Q5_K_Few, (_, _, 1) => Kernels.PromptDots.Bytes_Q8_0G_Few,
                (GGMLType.Q4_K, _, _) => Kernels.PromptDots.Bytes_Q4_K, (GGMLType.Q5_K, _, _) => Kernels.PromptDots.Bytes_Q5_K, _ => Kernels.PromptDots.Bytes_Q8_0G,
            });
            kernel(groups, to, weights.BaseView.Cast<W16>(), output, M, K, N);
        }
        else
        {
            if (!_promptDotsWords.TryGetValue(form, out var kernel)) _promptDotsWords[form] = kernel = _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<int>, FV, int, int, int>(form switch
            {
                (GGMLType.Q6_K, false, _) => Kernels.PromptDots.Q6_K, (GGMLType.Q8_0, false, _) => Kernels.PromptDots.Q8_0, (_, false, _) => Kernels.PromptDots.Q4_0,
                (GGMLType.Q6_K, _, 2) => Kernels.PromptDots.Bytes_Q6_K_Least, (GGMLType.Q8_0, _, 2) => Kernels.PromptDots.Bytes_Q8_0_Least, (_, _, 2) => Kernels.PromptDots.Bytes_Q4_0_Least,
                (GGMLType.Q6_K, _, 1) => Kernels.PromptDots.Bytes_Q6_K_Few, (GGMLType.Q8_0, _, 1) => Kernels.PromptDots.Bytes_Q8_0_Few, (_, _, 1) => Kernels.PromptDots.Bytes_Q4_0_Few,
                (GGMLType.Q6_K, _, _) => Kernels.PromptDots.Bytes_Q6_K, (GGMLType.Q8_0, _, _) => Kernels.PromptDots.Bytes_Q8_0, _ => Kernels.PromptDots.Bytes_Q4_0,
            });
            kernel(groups, to, weights.BaseView, output, M, K, N);
        }
        LastGemmKernel = bytes ? $"dots8-{type}{(piece == 0 ? "" : piece == 1 ? "-few" : "-least")}" : $"dots-{type}"; return true;
    }

    // the rows in words of four inputs for a kernel that takes `rows` rows and `outputs` outputs a group, and how many groups it needs
    private (ArrayView<F4> Words, KernelConfig Groups) RoundPrompt(FV input, int M, int K, int N, int rows, int outputs, bool bytes)
    {
        int fours = rows / 4, units = K >> 5, down = (M + rows - 1) / rows; long words = 4L * down * fours * units * (bytes ? 10 : 18);
        var x = input.SubView(0, (long)M * K).BaseView.Cast<F4>(); var to = GrowScratch(ref _promptWords, words).View.SubView(0, words).BaseView.Cast<F4>();
        var round = bytes ? _promptRoundBytes ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, int, int, int>(Kernels.PromptDots.RoundBytes) : _promptRound ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, int, int, int>(Kernels.PromptDots.Round);
        round(new KernelConfig((down * fours * units + 63) / 64, 64), x, to, M, K, fours); return (to, new KernelConfig(down * ((N + outputs - 1) / outputs), 32));
    }
}
