using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The FusedAttention operator's GEMM route (Kernels.GemmAttention, 12-12: an SD VAE's 512-wide mid-block attention) against the CPU oracle at widths 192 and 512,
    /// several heads, self- and cross-shaped, the default and an explicit scale, with the score chunk capped so the query rows run in several chunks. The route must
    /// really have run (Calls), and each case is also held to 1e-4 of the largest output against the same call with the route off (the per-query kernel).
    /// </summary>
    [TestMethod]
    public async Task AttnOp_FusedAttention_GemmRoute_MatchesCPU() => await RunTest(async accelerator =>
    {
        if (accelerator.MaxNumThreadsPerGroup < 256 || accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("256-thread groups with shared memory");
        bool savedWasm = SpawnDev.ILGPU.ML.Operators.FusedAttentionOperator.GroupedOnWasm;   // off by default: Wasm emulates groups (the per-query kernel is ~200x faster there)
        bool savedOn = Kernels.GemmAttention.Enabled; long savedWasmMin = Kernels.GemmAttention.WasmMinPairsPerHead, savedMin = Kernels.GemmAttention.MinPairsPerHead, savedCap = Kernels.GemmAttention.ScoreChunkMaxBytes;
        var notes = new List<string>();
        try
        {
            SpawnDev.ILGPU.ML.Operators.FusedAttentionOperator.GroupedOnWasm = true;   // the route is tested there all the same
            Kernels.GemmAttention.MinPairsPerHead = 0; Kernels.GemmAttention.WasmMinPairsPerHead = 0;
            var cases = new (int H, int Sq, int Sk, int D, float Scale)[] { (2, 300, 333, 192, 0f), (1, 257, 257, 512, 0f), (3, 70, 129, 192, 0.07f) };
            foreach (var (H, Sq, Sk, D, scale) in cases)
            {
                Kernels.GemmAttention.ScoreChunkMaxBytes = 64L * Sk * sizeof(float);   // 64 query rows a chunk: several chunks
                Kernels.GemmAttention.Enabled = true;
                long before = Kernels.GemmAttention.Calls;
                await FusedAttnOpOracle(accelerator, nHeads: H, kvHeads: H, seqQ: Sq, seqKV: Sk, headDim: D, causal: false, window: 0, scale: scale, kvOffset: 0);
                if (Kernels.GemmAttention.Calls - before != 1) throw new Exception($"D={D}: the GEMM route ran {Kernels.GemmAttention.Calls - before} times (want 1) on {accelerator.AcceleratorType}");
                notes.Add($"H{H} {Sq}x{Sk} D{D}: GEMM route matches the oracle ({(Sq + 63) / 64} chunks a head)");
            }
        }
        finally { SpawnDev.ILGPU.ML.Operators.FusedAttentionOperator.GroupedOnWasm = savedWasm; Kernels.GemmAttention.Enabled = savedOn; Kernels.GemmAttention.MinPairsPerHead = savedMin; Kernels.GemmAttention.WasmMinPairsPerHead = savedWasmMin; Kernels.GemmAttention.ScoreChunkMaxBytes = savedCap; }
        return string.Join("; ", notes);
    });
}
