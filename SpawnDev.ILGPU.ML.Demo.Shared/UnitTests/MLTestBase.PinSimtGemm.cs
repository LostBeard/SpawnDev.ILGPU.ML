using SpawnDev.ILGPU.ML.Kernels;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Turns <see cref="FusedDequantMatMul.EnableMmaGemm"/> off until disposed: for tests of OTHER kernels or of path equivalence that the tensor-core GEMM
    /// (CUDA sm_75+, local.13+) would otherwise take over.
    /// </summary>
    /// <remarks>
    /// The tensor-core GEMM rounds activations and weights to f16 (about 5e-4 relative; llama.cpp's MMQ rounds activations to 8 bits): within the llama.cpp
    /// log-probability gate on real models, outside the tolerances of tests built for fp32 SIMT kernels. FOUND 2026-11-03 by the first full sweep after it
    /// (local.13 / local.14 shipped on focused gates): it took the M &gt; 1 rows of the RegBlocked / MultiRow / tiled-GEMM oracle tests (their kernels never
    /// ran), and the decode-vs-recompute tests compared an fp32 M = 1 GEMV with an f16 M &gt; 1 GEMM on synthetic weights with logits near 1e3 (an LFM2 argmax
    /// even flipped). Each of those tests is about something else (the named kernel, the KV / conv-state cache), so they pin the SIMT route; the tensor-core
    /// GEMM has its own oracle (Gemm_MmaKQuant_MatchesOracle_AndIsTaken) and the real-model llama.cpp gate.
    /// </remarks>
    protected static IDisposable PinSimtGemm() => new SimtGemmScope();

    private sealed class SimtGemmScope : IDisposable
    {
        private readonly bool _saved = FusedDequantMatMul.EnableMmaGemm;
        public SimtGemmScope() => FusedDequantMatMul.EnableMmaGemm = false;
        public void Dispose() => FusedDequantMatMul.EnableMmaGemm = _saved;
    }

    /// <summary>Turns <see cref="FusedDequantMatMul.Row16"/>, <see cref="FusedDequantMatMul.EvenRows"/> and <see cref="FusedDequantMatMul.PackedRows"/> off until disposed: for tests of the kernels before them for one row of Q4_K, with fp32 inputs
    /// (Gemv_Row16_MatchesFloat64 and Gemv_EvenRows_MatchesFloat64 have those three).</summary>
    protected static IDisposable PinFp32Rows() => new Fp32RowsScope();

    private sealed class Fp32RowsScope : IDisposable
    {
        private readonly int _saved = FusedDequantMatMul.Row16; private readonly bool? _even = FusedDequantMatMul.EvenRows, _packed = FusedDequantMatMul.PackedRows, _tokens = FusedDequantMatMul.TokenRows, _eight = FusedDequantMatMul.OneTokenIn8Bits;
        public Fp32RowsScope() { FusedDequantMatMul.Row16 = 0; FusedDequantMatMul.EvenRows = FusedDequantMatMul.PackedRows = FusedDequantMatMul.TokenRows = FusedDequantMatMul.OneTokenIn8Bits = false; }
        public void Dispose() { FusedDequantMatMul.Row16 = _saved; FusedDequantMatMul.EvenRows = _even; FusedDequantMatMul.PackedRows = _packed; FusedDequantMatMul.TokenRows = _tokens; FusedDequantMatMul.OneTokenIn8Bits = _eight; }
    }

    /// <summary>Turns <see cref="FusedAttentionKernel.FlashPrompts"/> off until disposed: for tests of the kernels a prompt's attention takes without tensor cores (FusedAttention_FlashPrompts_MatchFloat64 has those with them).</summary>
    protected static IDisposable PinNoFlashPrompts() => new NoFlashPromptsScope();

    private sealed class NoFlashPromptsScope : IDisposable
    {
        private readonly bool? _saved = FusedAttentionKernel.FlashPrompts;
        public NoFlashPromptsScope() => FusedAttentionKernel.FlashPrompts = false;
        public void Dispose() => FusedAttentionKernel.FlashPrompts = _saved;
    }

    /// <summary>Turns <see cref="FusedDequantMatMul.PromptTiles"/> off until disposed: for tests of the kernels that multiplied a prompt's rows before it, which still serve up to 32 rows and what it does not take.</summary>
    protected static IDisposable PinOldTiles() => new OldTilesScope();

    private sealed class OldTilesScope : IDisposable
    {
        private readonly int? _saved = FusedDequantMatMul.PromptTiles;
        public OldTilesScope() => FusedDequantMatMul.PromptTiles = 0;
        public void Dispose() => FusedDequantMatMul.PromptTiles = _saved;
    }
}
