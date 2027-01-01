using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using System.Numerics;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Fused linear layer: Output = Activation(MatMul(Input, Weights) + Bias)
/// Combines matrix multiplication, bias addition, and activation into a single kernel dispatch.
/// Eliminates 2 out of 3 global memory write cycles compared to separate ops.
///
/// This is the single highest-impact optimization for transformer inference.
/// A 12-layer model saves ~24 memory round-trips by fusing linear layers.
///
/// Performance: for the large FFN sizes (e.g. GPT-2's 768→3072 / 3072→768) and any backend that can
/// launch a 256-thread group, <see cref="Forward"/> routes None / GELU to a REGISTER-BLOCKED
/// shared-memory GEMM (64×64 output tile, 4×4 per thread) with the bias + activation fused into the
/// register write-back — the same kernel shape as <c>RegisterBlockedMatMul</c>, so the MatMul runs at
/// full throughput, not the per-element rate. Small matrices, the WebGL / CPU group-cap backends, and the
/// activations without a register-blocked variant (ReLU/SiLU/Sigmoid/Tanh) use the per-element kernels
/// below. The register-blocked GELU is the erf approximation (A&amp;S 5-term) — bit-faithful to
/// <c>ElementWiseKernels.GELUImpl</c> and the per-element path here, so it preserves the ORT-matched logits.
/// </summary>
public partial class FusedLinearKernel : IDisposable
{
    // Register-blocked tile geometry — must match RegisterBlockedMatMul (BLOCK=16 → 256-thread group,
    // REG=4 per thread, 64×64 output tile). Kept in sync so the fused GEMM has identical launch shape.
    private const int RbBlock = 16;
    // Loaded with the group size it always dispatches with (12-11, Data / Lore's Chrome trace): an explicitly grouped kernel loaded without a KernelSpecialization
    // compiles @workgroup_size(64) and every 256-thread dispatch patches the WGSL into text nobody prebuilt, so its first dispatch built a pipeline inside the
    // queue (SD 1.5's first UNet call: nine GPU-process stalls, ~5.5 s) and the stored / precompiled shaders were never used. Specialized, the WGSL is
    // generated at 256 and the dispatch's patch is a no-op.
    private static readonly KernelSpecialization LargeSpec = new(RbBlock * RbBlock, null);
    private const int RbReg = 4;
    private const int RbTile = RbBlock * RbReg; // 64

    private readonly Accelerator _accelerator;

    // Register-blocked fused kernel (None + GELU): activation code 0 = linear (bias only), 2 = erf-GELU.
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int, int, int>? _fusedRegBlockedKernel;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int, int, int>? _fusedRegBlockedLargeKernel;

    /// <summary>
    /// The 128x128-tile grid at or above which the register-blocked fused linear runs on the 128x128 / 8x8 kernel (FusedRegBlockedLargeLinearActivation,
    /// tools/gen_linear_large.py: bit-identical, half the shared-memory loads per FMA); int.MaxValue = never. 12-08: the same change to the portable Conv2D took
    /// an SD 1.5 768 UNet call's convs 647 -> 445 ms in Chrome on an RTX 2060 (Lore); this kernel was 249 ms of that call. 16 in the browser (the conv's
    /// measured threshold), 64 on the desktop (unmeasured there). Settable.
    /// </summary>
    public static int LargeTileMinGroups = OperatingSystem.IsBrowser() ? 16 : 64;

    // One kernel per activation type to avoid branching inside the hot loop
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int>? _fusedLinearReluKernel;

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int>? _fusedLinearGeluKernel;

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int>? _fusedLinearSiluKernel;

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int>? _fusedLinearSigmoidKernel;

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int>? _fusedLinearTanhKernel;

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int>? _fusedLinearNoneKernel;

    public FusedLinearKernel(Accelerator accelerator) => _accelerator = accelerator;

    // ── Split-K ──────────────────────────────────────────────────────────────────────────────────────────
    /// <summary>
    /// Split the K reduction across groups when a GEMM has too few 64x64 output tiles to fill the GPU. Default on; false = A/B control.
    /// </summary>
    /// <remarks>
    /// MEASURED 2026-11-04 (CLAP HTSAT audio tower, RTX 4070 CUDA, per-op sync): FusedLinear was 51% of the forward, and its slowest node -
    /// layers.3 output dense, M=64 tokens, K=3072, N=768 - took 0.65 ms for 0.30 GFLOP (~0.46 TFLOPS): 12 output tiles = 12 groups of 256
    /// threads on a 46-SM card, each walking 192 K-tiles serially. Splitting K gives every SM work; a second pass sums the partials in a FIXED
    /// order (s = 0..S-1), so the result is deterministic and the same on every device (S depends only on M, K, N, never on the GPU).
    /// </remarks>
    public static bool SplitK { get; set; } = true;

    /// <summary>Engage split-K below this many output tiles (and only with K &gt;= <see cref="SplitKMinK"/>).</summary>
    public const int SplitKMaxTiles = 64;
    /// <summary>Minimum K for split-K: each split keeps at least 256 of it.</summary>
    public const int SplitKMinK = 512;
    private const int SplitKTargetGroups = 128;
    private const int SplitKMinKPerSplit = 256;

    /// <summary>The split count for a GEMM: 1 = no split. A function of the shape only (deterministic across devices).</summary>
    public static int SplitKCount(int M, int K, int N)
    {
        if (!SplitK || K < SplitKMinK) return 1;
        int tiles = ((M + RbTile - 1) / RbTile) * ((N + RbTile - 1) / RbTile);
        if (tiles >= SplitKMaxTiles) return 1;
        int s = Math.Min((SplitKTargetGroups + tiles - 1) / tiles, K / SplitKMinKPerSplit);
        if (s < 2) return 1;
        // Even K-tile ranges: recompute S from the per-split tile count so no split is empty.
        int numKTiles = (K + RbBlock - 1) / RbBlock;
        int perSplit = (numKTiles + s - 1) / s;
        return (numKTiles + perSplit - 1) / perSplit;
    }

    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int>? _splitKPartialKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _splitKReduceKernel;
    private MemoryBuffer1D<float, Stride1D.Dense>? _splitScratch;
    // A replaced scratch is kept until Dispose: a queued launch (WebGPU encoder, Wasm worker pool) may still reference it.
    private readonly List<MemoryBuffer1D<float, Stride1D.Dense>> _retiredSplitScratch = new();

    /// <summary>Calls that took the split-K path (diagnostic).</summary>
    public long SplitKCalls { get; private set; }

    /// <inheritdoc/>
    public void Dispose() => ReleaseScratch();

    /// <summary>Frees the split-K scratch; the next call that needs it allocates it again. Only when every launch issued so far has finished. Returns the bytes freed.</summary>
    internal long ReleaseScratch()
    {
        long freed = 0; if (_splitScratch != null) _retiredSplitScratch.Add(_splitScratch);
        _splitScratch = null;
        foreach (var b in _retiredSplitScratch) { freed += b.LengthInBytes; try { b.Dispose(); } catch { } }
        _retiredSplitScratch.Clear();
        return freed;
    }

    private bool TryForwardSplitK(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> weights,
        ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, int activationCode)
    {
        int S = SplitKCount(M, K, N);
        if (S < 2) return false;
        long need = (long)S * M * N;
        if (need > int.MaxValue) return false;
        if (_splitScratch == null || _splitScratch.Length < need)
        {
            // A device allocation inside a capture window is fatal (cuMemAlloc on CUDA, a hung device on WebGPU). Capture records a WARM
            // forward, so the scratch is already sized; if it is not, this call takes the unsplit path instead.
            if (Graph.GraphExecutor.SuppressDrains) return false;
            if (_splitScratch != null) _retiredSplitScratch.Add(_splitScratch);
            _splitScratch = _accelerator.Allocate1D<float>(Math.Max(need, 1 << 16));
        }
        _splitKPartialKernel ??= _accelerator.LoadStreamKernel<
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int>(SplitKPartialImpl);
        _splitKReduceKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(SplitKReduceImpl);
        int numTilesM = (M + RbTile - 1) / RbTile;
        int numTilesN = (N + RbTile - 1) / RbTile;
        int numKTiles = (K + RbBlock - 1) / RbBlock;
        int kTilesPerSplit = (numKTiles + S - 1) / S;
        var partial = _splitScratch.View.SubView(0, need);
        _splitKPartialKernel(new KernelConfig(new Index1D(numTilesM * numTilesN * S), new Index1D(RbBlock * RbBlock)),
            input, weights, partial, M, K, N, numTilesN, numTilesM * numTilesN, kTilesPerSplit);
        _splitKReduceKernel(M * N, partial, bias, output, M * N, N, S, activationCode);
        SplitKCalls++;
        return true;
    }

    // The register-blocked tile of FusedRegBlockedLinearActivation over ONE K range: group g = s * tiles + tile handles K-tiles
    // [s * kTilesPerSplit, (s + 1) * kTilesPerSplit) and writes its raw partial sums (no bias, no activation) to P[s * M * N + row * N + col].
    private static void SplitKPartialImpl(
        ArrayView1D<float, Stride1D.Dense> X,
        ArrayView1D<float, Stride1D.Dense> W,
        ArrayView1D<float, Stride1D.Dense> P,
        int M, int K, int N, int numTilesN, int tiles, int kTilesPerSplit)
    {
        const int BLOCK = 16;
        const int REG = 4;
        const int TILE = BLOCK * REG; // 64
        var aTile = SharedMemory.Allocate<float>(TILE * BLOCK);
        var bTile = SharedMemory.Allocate<float>(BLOCK * TILE);

        int split = Grid.IdxX / tiles;
        int tileIdx = Grid.IdxX - split * tiles;
        int tileRow = tileIdx / numTilesN;
        int tileCol = tileIdx % numTilesN;

        int localIdx = Group.IdxX;
        int threadRow = localIdx / BLOCK;
        int threadCol = localIdx % BLOCK;

        float c00 = 0, c01 = 0, c02 = 0, c03 = 0;
        float c10 = 0, c11 = 0, c12 = 0, c13 = 0;
        float c20 = 0, c21 = 0, c22 = 0, c23 = 0;
        float c30 = 0, c31 = 0, c32 = 0, c33 = 0;

        int numKTiles = (K + BLOCK - 1) / BLOCK;
        int tBegin = split * kTilesPerSplit;
        int tEnd = tBegin + kTilesPerSplit;
        if (tEnd > numKTiles) tEnd = numKTiles;
        for (int t = tBegin; t < tEnd; t++)
        {
            for (int r = 0; r < REG; r++)
            {
                int aRow = tileRow * TILE + threadRow * REG + r;
                int aCol = t * BLOCK + threadCol;
                int sIdx = (threadRow * REG + r) * BLOCK + threadCol;
                aTile[sIdx] = (aRow < M && aCol < K) ? X[aRow * K + aCol] : 0f;
            }
            for (int r = 0; r < REG; r++)
            {
                int bRow = t * BLOCK + threadRow;
                int bCol = tileCol * TILE + threadCol * REG + r;
                int sIdx = threadRow * TILE + threadCol * REG + r;
                bTile[sIdx] = (bRow < K && bCol < N) ? W[bRow * N + bCol] : 0f;
            }
            Group.Barrier();

            for (int k = 0; k < BLOCK; k++)
            {
                float a0 = aTile[(threadRow * REG + 0) * BLOCK + k];
                float a1 = aTile[(threadRow * REG + 1) * BLOCK + k];
                float a2 = aTile[(threadRow * REG + 2) * BLOCK + k];
                float a3 = aTile[(threadRow * REG + 3) * BLOCK + k];
                float b0 = bTile[k * TILE + threadCol * REG + 0];
                float b1 = bTile[k * TILE + threadCol * REG + 1];
                float b2 = bTile[k * TILE + threadCol * REG + 2];
                float b3 = bTile[k * TILE + threadCol * REG + 3];
                c00 = float.MultiplyAddEstimate(a0, b0, c00); c01 = float.MultiplyAddEstimate(a0, b1, c01); c02 = float.MultiplyAddEstimate(a0, b2, c02); c03 = float.MultiplyAddEstimate(a0, b3, c03);
                c10 = float.MultiplyAddEstimate(a1, b0, c10); c11 = float.MultiplyAddEstimate(a1, b1, c11); c12 = float.MultiplyAddEstimate(a1, b2, c12); c13 = float.MultiplyAddEstimate(a1, b3, c13);
                c20 = float.MultiplyAddEstimate(a2, b0, c20); c21 = float.MultiplyAddEstimate(a2, b1, c21); c22 = float.MultiplyAddEstimate(a2, b2, c22); c23 = float.MultiplyAddEstimate(a2, b3, c23);
                c30 = float.MultiplyAddEstimate(a3, b0, c30); c31 = float.MultiplyAddEstimate(a3, b1, c31); c32 = float.MultiplyAddEstimate(a3, b2, c32); c33 = float.MultiplyAddEstimate(a3, b3, c33);
            }
            Group.Barrier();
        }

        int baseRow = tileRow * TILE + threadRow * REG;
        int baseCol = tileCol * TILE + threadCol * REG;
        int off = split * M * N;
        if (baseRow + 0 < M)
        {
            if (baseCol + 0 < N) P[off + (baseRow + 0) * N + baseCol + 0] = c00;
            if (baseCol + 1 < N) P[off + (baseRow + 0) * N + baseCol + 1] = c01;
            if (baseCol + 2 < N) P[off + (baseRow + 0) * N + baseCol + 2] = c02;
            if (baseCol + 3 < N) P[off + (baseRow + 0) * N + baseCol + 3] = c03;
        }
        if (baseRow + 1 < M)
        {
            if (baseCol + 0 < N) P[off + (baseRow + 1) * N + baseCol + 0] = c10;
            if (baseCol + 1 < N) P[off + (baseRow + 1) * N + baseCol + 1] = c11;
            if (baseCol + 2 < N) P[off + (baseRow + 1) * N + baseCol + 2] = c12;
            if (baseCol + 3 < N) P[off + (baseRow + 1) * N + baseCol + 3] = c13;
        }
        if (baseRow + 2 < M)
        {
            if (baseCol + 0 < N) P[off + (baseRow + 2) * N + baseCol + 0] = c20;
            if (baseCol + 1 < N) P[off + (baseRow + 2) * N + baseCol + 1] = c21;
            if (baseCol + 2 < N) P[off + (baseRow + 2) * N + baseCol + 2] = c22;
            if (baseCol + 3 < N) P[off + (baseRow + 2) * N + baseCol + 3] = c23;
        }
        if (baseRow + 3 < M)
        {
            if (baseCol + 0 < N) P[off + (baseRow + 3) * N + baseCol + 0] = c30;
            if (baseCol + 1 < N) P[off + (baseRow + 3) * N + baseCol + 1] = c31;
            if (baseCol + 2 < N) P[off + (baseRow + 3) * N + baseCol + 2] = c32;
            if (baseCol + 3 < N) P[off + (baseRow + 3) * N + baseCol + 3] = c33;
        }
    }

    // Sum the S partials of one output element in a fixed order, then bias + activation (the write-back of the unsplit kernel).
    private static void SplitKReduceImpl(Index1D i,
        ArrayView1D<float, Stride1D.Dense> P,
        ArrayView1D<float, Stride1D.Dense> Bias,
        ArrayView1D<float, Stride1D.Dense> Y,
        int mn, int N, int S, int activation)
    {
        float acc = P[i];
        for (int s = 1; s < S; s++) acc += P[s * mn + i];
        Y[i] = FusedActivate(acc, Bias[i % N], activation);
    }


    private WasmGemm? _wasm;

    /// <summary>
    /// Fused linear: output = activation(input @ weights + bias)
    /// Input: [M, K], Weights: [K, N], Bias: [N], Output: [M, N]
    /// </summary>
    public void Forward(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weights,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int M, int K, int N,
        FusedActivation activation = FusedActivation.None)
    {
        if (WasmGemm.Applies(_accelerator) && activation is (FusedActivation.None or FusedActivation.ReLU or FusedActivation.GELU or FusedActivation.SiLU))
        {
            (_wasm ??= new(_accelerator)).Linear(input, weights, bias, output, M, K, N, activation switch { FusedActivation.ReLU => 1, FusedActivation.GELU => 2, FusedActivation.SiLU => 5, _ => 0 });
            return;
        }

        // ── Fast path: register-blocked shared-memory GEMM with fused bias + activation ──
        // None / ReLU / GELU / SiLU have a register-blocked variant (the decoder-FFN + SD-ResNet/FFN lever).
        // Routes exactly like RegisterBlockedMatMul: large enough to fill a 64×64 tile AND the backend can launch
        // a 256-thread group (rules out WebGL / the CPU 64-thread cap → they fall through to the per-element path).
        if ((activation == FusedActivation.None || activation == FusedActivation.ReLU
                || activation == FusedActivation.GELU || activation == FusedActivation.SiLU)
            && M >= RbTile && N >= RbTile
            && _accelerator.MaxNumThreadsPerGroup >= RbBlock * RbBlock)
        {
            int activationCode = activation switch // matches the per-element path + FusedActivate
            {
                FusedActivation.ReLU => 1,
                FusedActivation.GELU => 2,
                FusedActivation.SiLU => 5,
                _ => 0,
            };
            if (TryForwardSplitK(input, weights, bias, output, M, K, N, activationCode)) return;
            int lgM = (M + LgTile - 1) / LgTile, lgN = (N + LgTile - 1) / LgTile;
            if ((long)lgM * lgN >= LargeTileMinGroups)
            {
                _fusedRegBlockedLargeKernel ??= _accelerator.LoadStreamKernel<
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    int, int, int, int, int>(FusedRegBlockedLargeLinearActivation, LargeSpec);
                _fusedRegBlockedLargeKernel(new KernelConfig(new Index1D(lgM * lgN), new Index1D(RbBlock * RbBlock)), input, weights, bias, output, M, K, N, lgN, activationCode);
                return;
            }
            _fusedRegBlockedKernel ??= _accelerator.LoadStreamKernel<
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                int, int, int, int, int>(FusedRegBlockedLinearActivation);

            int numTilesM = (M + RbTile - 1) / RbTile;
            int numTilesN = (N + RbTile - 1) / RbTile;
            var config = new KernelConfig(new Index1D(numTilesM * numTilesN), new Index1D(RbBlock * RbBlock));
            _fusedRegBlockedKernel(config, input, weights, bias, output, M, K, N, numTilesN, activationCode);
            return;
        }

        switch (activation)
        {
            case FusedActivation.ReLU:
                _fusedLinearReluKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    int, int, int>(FusedLinearReluImpl);
                _fusedLinearReluKernel(M * N, input, weights, bias, output, M, K, N);
                break;

            case FusedActivation.GELU:
                _fusedLinearGeluKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    int, int, int>(FusedLinearGeluImpl);
                _fusedLinearGeluKernel(M * N, input, weights, bias, output, M, K, N);
                break;

            case FusedActivation.SiLU:
                _fusedLinearSiluKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    int, int, int>(FusedLinearSiluImpl);
                _fusedLinearSiluKernel(M * N, input, weights, bias, output, M, K, N);
                break;

            // 🔴 SIGMOID AND TANH USED TO FALL INTO `default` AND BE DROPPED IN SILENCE. FusedActivation
            // declares them, FusedLinearOperator maps the strings to them, and GraphOptimizer happily
            // fuses MatMul -> Add -> Sigmoid into a node carrying activation="Sigmoid" - and then this
            // switch applied NO activation and returned the raw linear output. Nothing threw; the model
            // simply computed something else.
            //
            // MEASURED on Kokoro, where it lands on the duration predictor: the "sigmoid" output ranged
            // +38 to -38 instead of (0,1), the ReduceSum over it gave ~-1200 per token, Round produced
            // -1200 and Clip(min=1) turned EVERY duration into 1. Every token got one frame, so 35 tokens
            // produced 35 frames instead of 182 - a third of a second of audio instead of two seconds,
            // with no error anywhere. A fused activation that is declared, mapped, and then ignored is the
            // worst shape this bug can take.
            case FusedActivation.Sigmoid:
                _fusedLinearSigmoidKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    int, int, int>(FusedLinearSigmoidImpl);
                _fusedLinearSigmoidKernel(M * N, input, weights, bias, output, M, K, N);
                break;

            case FusedActivation.Tanh:
                _fusedLinearTanhKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    int, int, int>(FusedLinearTanhImpl);
                _fusedLinearTanhKernel(M * N, input, weights, bias, output, M, K, N);
                break;

            case FusedActivation.None:
                _fusedLinearNoneKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    int, int, int>(FusedLinearNoneImpl);
                _fusedLinearNoneKernel(M * N, input, weights, bias, output, M, K, N);
                break;

            // ⚠️ NOT `default: // None`. Treating an unknown activation as "no activation" is what made
            // the above silent: a new FusedActivation member would be fused in by the optimizer and then
            // quietly discarded here. An activation this kernel cannot perform must refuse to run.
            default:
                throw new NotSupportedException(
                    $"FusedLinear cannot apply activation '{activation}'. GraphOptimizer only fuses an "
                    + "activation this kernel implements, so reaching here means the two have drifted - "
                    + "add the kernel rather than letting the activation be dropped.");
        }
    }

    // ── Kernel implementations ──
    // Each output element: sum(input[row] * weights[col]) + bias[col] + activation
    // One thread per output element. Sequential over K (dot product).

    private static void FusedLinearNoneImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weights,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int M, int K, int N)
    {
        int row = idx / N;
        int col = idx % N;

        float sum = 0f;
        for (int k = 0; k < K; k++)
            sum = float.MultiplyAddEstimate(input[row * K + k], weights[k * N + col], sum);

        output[idx] = sum + bias[col];
    }

    private static void FusedLinearReluImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weights,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int M, int K, int N)
    {
        int row = idx / N;
        int col = idx % N;

        float sum = 0f;
        for (int k = 0; k < K; k++)
            sum = float.MultiplyAddEstimate(input[row * K + k], weights[k * N + col], sum);

        float val = sum + bias[col];
        output[idx] = val > 0f ? val : 0f;
    }

    private static void FusedLinearGeluImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weights,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int M, int K, int N)
    {
        int row = idx / N;
        int col = idx % N;

        float sum = 0f;
        for (int k = 0; k < K; k++)
            sum = float.MultiplyAddEstimate(input[row * K + k], weights[k * N + col], sum);

        float x = sum + bias[col];
        // GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2))) — must match ElementWiseKernels.GELUImpl
        if (x > 10f) { output[idx] = x; return; }
        if (x < -10f) { output[idx] = 0f; return; }
        const float INV_SQRT2 = 0.7071067811865475f;
        float z = x * INV_SQRT2;
        float az = z < 0f ? -z : z;
        const float p = 0.3275911f;
        const float a1 = 0.254829592f;
        const float a2 = -0.284496736f;
        const float a3 = 1.421413741f;
        const float a4 = -1.453152027f;
        const float a5 = 1.061405429f;
        float t = 1f / (1f + p * az);
        float t2 = t * t;
        float t3 = t2 * t;
        float t4 = t3 * t;
        float t5 = t4 * t;
        float erfAbs = 1f - (a1 * t + a2 * t2 + a3 * t3 + a4 * t4 + a5 * t5) * MathF.Exp(-az * az);
        float erf = z < 0f ? -erfAbs : erfAbs;
        output[idx] = 0.5f * x * (1f + erf);
    }

    private static void FusedLinearSiluImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weights,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int M, int K, int N)
    {
        int row = idx / N;
        int col = idx % N;

        float sum = 0f;
        for (int k = 0; k < K; k++)
            sum = float.MultiplyAddEstimate(input[row * K + k], weights[k * N + col], sum);

        float x = sum + bias[col];
        // SiLU = x * sigmoid(x)
        output[idx] = x / (1f + MathF.Exp(-x));
    }

    private static void FusedLinearSigmoidImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weights,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int M, int K, int N)
    {
        int row = idx / N;
        int col = idx % N;

        float sum = 0f;
        for (int k = 0; k < K; k++)
            sum = float.MultiplyAddEstimate(input[row * K + k], weights[k * N + col], sum);

        float x = sum + bias[col];
        // ⚠️ CLAMPED. exp(-x) overflows to +inf for x below about -88 in fp32, giving 1/inf = 0 - which is
        // the right ANSWER here, but the same expression at large +x underflows the other way and some
        // backends return NaN rather than 0 from inf arithmetic. The saturating branches are exact to
        // fp32 well inside these bounds, so clamping costs nothing and removes the backend dependence.
        // (Same reasoning as the GELU clamp this file's header documents.)
        output[idx] = x >= 30f ? 1f : x <= -30f ? 0f : 1f / (1f + MathF.Exp(-x));
    }

    private static void FusedLinearTanhImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> weights,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int M, int K, int N)
    {
        int row = idx / N;
        int col = idx % N;

        float sum = 0f;
        for (int k = 0; k < K; k++)
            sum = float.MultiplyAddEstimate(input[row * K + k], weights[k * N + col], sum);

        float x = sum + bias[col];
        // tanh saturates to +-1 well before fp32 range problems; clamped for the same reason as above.
        output[idx] = x >= 20f ? 1f : x <= -20f ? -1f : MathF.Tanh(x);
    }

    // ── Native low-precision weight path (bf16 / fp16 / FP8) ──
    // A weight loaded NATIVE low-p (no f32 upcast — gpt-oss attn/output projections, any bf16/fp16 linear)
    // carries its data in the typed low-p view; its float Data view is EMPTY. The float kernels above would
    // read out of bounds, so this generic path reads the weight in its native type and converts to float
    // in-register (PrecisionConvert) with fused bias + activation — no f32 weight temp (Rule 4 no-upcast).
    // Mirrors MatMulKernel.MatMulLowPWeight<T>. Weight layout is [K,N] (FuseLinearLayers excludes transB),
    // identical to the float per-element kernels. One thread per output element; fp32 accumulate.
    private readonly Dictionary<Type, object> _fusedLinearLowPKernels = new();
    // Register-blocked counterpart (large M,N on a 256-thread backend) — one compiled kernel per concrete T.
    private readonly Dictionary<Type, object> _fusedRegBlockedLowPKernels = new();

    /// <summary>Fused linear with a NATIVE low-precision weight (ILGPU.Half / BFloat16 / Float8E4M3 / Float8E5M2):
    /// Output = Activation(Input·W + Bias), W read native and converted to float in-register (no f32 weight temp).
    /// None, ReLU, GELU and SiLU; any other activation is refused, the caller applies it afterwards.</summary>
    public void ForwardLowP<T>(
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<T, Stride1D.Dense> weights,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int M, int K, int N, FusedActivation activation)
        where T : unmanaged, INumber<T>
    {
        int actCode = activation switch
        {
            FusedActivation.ReLU => 1,
            FusedActivation.GELU => 2,
            FusedActivation.SiLU => 5,
            FusedActivation.None => 0,
            _ => throw new NotSupportedException($"FusedLinear with a low-precision weight has no activation '{activation}'"),
        };

        // Large matrices on a 256-thread backend: register-blocked low-p path — the same 64×64-tile / 4×4-register
        // GEMM as the fp32 reg-blocked FusedLinear, with the weight decoded to float ONCE on the shared-mem load
        // (PrecisionConvert) and bias+activation fused into the write-back (16 results/thread vs 1). This is the
        // tiled throughput SD's fused fp16 linears forfeited on the per-element kernel. One to three rows, narrow / CPU / WebGL
        // fall through to the per-element kernel (rows as in MatMulKernel.LowPBlockedRows: a tile may stay partly empty).
        if (M >= MatMulKernel.LowPBlockedRows && N >= RbTile && _accelerator.MaxNumThreadsPerGroup >= RbBlock * RbBlock)
        {
            if (!_fusedRegBlockedLowPKernels.TryGetValue(typeof(T), out var rk))
                _fusedRegBlockedLowPKernels[typeof(T)] = rk = _accelerator.LoadStreamKernel<
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    int, int, int, int, int>(FusedRegBlockedLowPActivation<T>);
            int numTilesM = (M + RbTile - 1) / RbTile;
            int numTilesN = (N + RbTile - 1) / RbTile;
            var rbConfig = new KernelConfig(new Index1D(numTilesM * numTilesN), new Index1D(RbBlock * RbBlock));
            ((Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                int, int, int, int, int>)rk)(rbConfig, input, weights, bias, output, M, K, N, numTilesN, actCode);
            return;
        }

        if (!_fusedLinearLowPKernels.TryGetValue(typeof(T), out var k))
            _fusedLinearLowPKernels[typeof(T)] = k = _accelerator.LoadAutoGroupedStreamKernel<Index1D,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                int, int, int, int>(FusedLinearLowPImpl<T>);
        ((Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            int, int, int, int>)k)(M * N, input, weights, bias, output, M, K, N, actCode);
    }

    private static void FusedLinearLowPImpl<T>(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<T, Stride1D.Dense> weights,
        ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> output,
        int M, int K, int N, int activation)
        where T : unmanaged, INumber<T>
    {
        int row = idx / N;
        int col = idx % N;
        if (row >= M) return;

        float sum = 0f;
        for (int k = 0; k < K; k++)
            sum = float.MultiplyAddEstimate(input[row * K + k], PrecisionConvert.ConvertToSingle(weights[k * N + col]), sum);

        float x = sum + bias[col];
        if (activation == 1) { output[idx] = x > 0f ? x : 0f; return; }          // ReLU
        if (activation == 2) { output[idx] = GeluErf(x); return; }                // GELU (erf approx)
        if (activation == 5) { output[idx] = x / (1f + MathF.Exp(-x)); return; }  // SiLU
        output[idx] = x;                                                          // None
    }

    /// <summary>GELU erf approximation (A&amp;S 5-term), bit-faithful to <see cref="FusedLinearGeluImpl"/> /
    /// ElementWiseKernels.GELUImpl (clamp tails: x&gt;10 → x, x&lt;-10 → 0). Shared by the native low-p fused path.</summary>
    private static float GeluErf(float x)
    {
        if (x > 10f) return x;
        if (x < -10f) return 0f;
        const float INV_SQRT2 = 0.7071067811865475f;
        float z = x * INV_SQRT2;
        float az = z < 0f ? -z : z;
        const float p = 0.3275911f;
        const float a1 = 0.254829592f, a2 = -0.284496736f,
                    a3 = 1.421413741f, a4 = -1.453152027f, a5 = 1.061405429f;
        float t = 1f / (1f + p * az);
        float t2 = t * t, t3 = t2 * t, t4 = t3 * t, t5 = t4 * t;
        float erfAbs = 1f - (a1 * t + a2 * t2 + a3 * t3 + a4 * t4 + a5 * t5) * MathF.Exp(-az * az);
        float erf = z < 0f ? -erfAbs : erfAbs;
        return 0.5f * x * (1f + erf);
    }

    // ── Register-blocked fused GEMM (the performant None/GELU path) ──
    // Mirrors RegisterBlockedMatMul.RegBlockedImpl (BLOCK=16, REG=4, 64×64 tile, each of 256 threads
    // computes a 4×4 register block) and fuses bias-Add + activation into the write-back. Verified
    // bit-equivalent to the per-element path against a CPU reference on WebGPU/Wasm/CUDA/OpenCL
    // (SpawnDev.ILGPU FusedFFN_RegBlocked* tests); CPU + WebGL are routed away from it in Forward.

    // Fused bias-add + activation. Codes match the per-element kernels
    // (FusedLinearLowPImpl): 0 = linear (bias only), 1 = ReLU, 2 = GELU (A&S 5-term erf), 5 = SiLU (x·sigmoid).
    private static float FusedActivate(float acc, float bias, int activation) => FusedActivateSum(acc + bias, activation);

    /// <summary>The activation of a sum that already has its bias. Call it once, in a loop: every call site is inlined into the shader.</summary>
    internal static float FusedActivateSum(float v, int activation)
    {
        if (activation == 1) return v > 0f ? v : 0f;            // ReLU
        if (activation == 5) return v / (1f + XMath.Exp(-v));   // SiLU = x·sigmoid(x)
        if (activation == 2)
        {
            // GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2))) — matches ElementWiseKernels.GELUImpl + the
            // per-element FusedLinearGeluImpl above (clamp tails: x>10 → x, x<-10 → 0).
            float x = v;
            if (x > 10f) return x;
            if (x < -10f) return 0f;
            const float INV_SQRT2 = 0.7071067811865475f;
            float z = x * INV_SQRT2;
            float az = z < 0f ? -z : z;
            const float p = 0.3275911f;
            const float a1 = 0.254829592f, a2 = -0.284496736f,
                        a3 = 1.421413741f, a4 = -1.453152027f, a5 = 1.061405429f;
            float t = 1f / (1f + p * az);
            float t2 = t * t, t3 = t2 * t, t4 = t3 * t, t5 = t4 * t;
            float erfAbs = 1f - (a1 * t + a2 * t2 + a3 * t3 + a4 * t4 + a5 * t5) * XMath.Exp(-az * az);
            float erf = z < 0f ? -erfAbs : erfAbs;
            return 0.5f * x * (1f + erf);
        }
        return v; // activation == 0: linear (bias only)
    }

    private static void FusedRegBlockedLinearActivation(
        ArrayView1D<float, Stride1D.Dense> X,
        ArrayView1D<float, Stride1D.Dense> W,
        ArrayView1D<float, Stride1D.Dense> Bias,
        ArrayView1D<float, Stride1D.Dense> Y,
        int M, int K, int N, int numTilesN, int activation)
    {
        const int BLOCK = 16;
        const int REG = 4;
        const int TILE = BLOCK * REG; // 64
        var aTile = SharedMemory.Allocate<float>(TILE * BLOCK); // 64×16
        var bTile = SharedMemory.Allocate<float>(BLOCK * TILE); // 16×64

        int tileIdx = Grid.IdxX;
        int tileRow = tileIdx / numTilesN;
        int tileCol = tileIdx % numTilesN;

        int localIdx = Group.IdxX;
        int threadRow = localIdx / BLOCK; // 0..15
        int threadCol = localIdx % BLOCK; // 0..15

        float c00 = 0, c01 = 0, c02 = 0, c03 = 0;
        float c10 = 0, c11 = 0, c12 = 0, c13 = 0;
        float c20 = 0, c21 = 0, c22 = 0, c23 = 0;
        float c30 = 0, c31 = 0, c32 = 0, c33 = 0;

        int numKTiles = (K + BLOCK - 1) / BLOCK;
        for (int t = 0; t < numKTiles; t++)
        {
            for (int r = 0; r < REG; r++)
            {
                int aRow = tileRow * TILE + threadRow * REG + r;
                int aCol = t * BLOCK + threadCol;
                int sIdx = (threadRow * REG + r) * BLOCK + threadCol;
                aTile[sIdx] = (aRow < M && aCol < K) ? X[aRow * K + aCol] : 0f;
            }
            for (int r = 0; r < REG; r++)
            {
                int bRow = t * BLOCK + threadRow;
                int bCol = tileCol * TILE + threadCol * REG + r;
                int sIdx = threadRow * TILE + threadCol * REG + r;
                bTile[sIdx] = (bRow < K && bCol < N) ? W[bRow * N + bCol] : 0f;
            }
            Group.Barrier();

            for (int k = 0; k < BLOCK; k++)
            {
                float a0 = aTile[(threadRow * REG + 0) * BLOCK + k];
                float a1 = aTile[(threadRow * REG + 1) * BLOCK + k];
                float a2 = aTile[(threadRow * REG + 2) * BLOCK + k];
                float a3 = aTile[(threadRow * REG + 3) * BLOCK + k];
                float b0 = bTile[k * TILE + threadCol * REG + 0];
                float b1 = bTile[k * TILE + threadCol * REG + 1];
                float b2 = bTile[k * TILE + threadCol * REG + 2];
                float b3 = bTile[k * TILE + threadCol * REG + 3];
                c00 = float.MultiplyAddEstimate(a0, b0, c00); c01 = float.MultiplyAddEstimate(a0, b1, c01); c02 = float.MultiplyAddEstimate(a0, b2, c02); c03 = float.MultiplyAddEstimate(a0, b3, c03);
                c10 = float.MultiplyAddEstimate(a1, b0, c10); c11 = float.MultiplyAddEstimate(a1, b1, c11); c12 = float.MultiplyAddEstimate(a1, b2, c12); c13 = float.MultiplyAddEstimate(a1, b3, c13);
                c20 = float.MultiplyAddEstimate(a2, b0, c20); c21 = float.MultiplyAddEstimate(a2, b1, c21); c22 = float.MultiplyAddEstimate(a2, b2, c22); c23 = float.MultiplyAddEstimate(a2, b3, c23);
                c30 = float.MultiplyAddEstimate(a3, b0, c30); c31 = float.MultiplyAddEstimate(a3, b1, c31); c32 = float.MultiplyAddEstimate(a3, b2, c32); c33 = float.MultiplyAddEstimate(a3, b3, c33);
            }
            Group.Barrier();
        }

        int baseRow = tileRow * TILE + threadRow * REG;
        int baseCol = tileCol * TILE + threadCol * REG;

        // Fused bias-Add + activation in the write-back (bias indexed by output column).
        if (baseRow + 0 < M)
        {
            if (baseCol + 0 < N) Y[(baseRow + 0) * N + baseCol + 0] = c00 + Bias[baseCol + 0];
            if (baseCol + 1 < N) Y[(baseRow + 0) * N + baseCol + 1] = c01 + Bias[baseCol + 1];
            if (baseCol + 2 < N) Y[(baseRow + 0) * N + baseCol + 2] = c02 + Bias[baseCol + 2];
            if (baseCol + 3 < N) Y[(baseRow + 0) * N + baseCol + 3] = c03 + Bias[baseCol + 3];
        }
        if (baseRow + 1 < M)
        {
            if (baseCol + 0 < N) Y[(baseRow + 1) * N + baseCol + 0] = c10 + Bias[baseCol + 0];
            if (baseCol + 1 < N) Y[(baseRow + 1) * N + baseCol + 1] = c11 + Bias[baseCol + 1];
            if (baseCol + 2 < N) Y[(baseRow + 1) * N + baseCol + 2] = c12 + Bias[baseCol + 2];
            if (baseCol + 3 < N) Y[(baseRow + 1) * N + baseCol + 3] = c13 + Bias[baseCol + 3];
        }
        if (baseRow + 2 < M)
        {
            if (baseCol + 0 < N) Y[(baseRow + 2) * N + baseCol + 0] = c20 + Bias[baseCol + 0];
            if (baseCol + 1 < N) Y[(baseRow + 2) * N + baseCol + 1] = c21 + Bias[baseCol + 1];
            if (baseCol + 2 < N) Y[(baseRow + 2) * N + baseCol + 2] = c22 + Bias[baseCol + 2];
            if (baseCol + 3 < N) Y[(baseRow + 2) * N + baseCol + 3] = c23 + Bias[baseCol + 3];
        }
        if (baseRow + 3 < M)
        {
            if (baseCol + 0 < N) Y[(baseRow + 3) * N + baseCol + 0] = c30 + Bias[baseCol + 0];
            if (baseCol + 1 < N) Y[(baseRow + 3) * N + baseCol + 1] = c31 + Bias[baseCol + 1];
            if (baseCol + 2 < N) Y[(baseRow + 3) * N + baseCol + 2] = c32 + Bias[baseCol + 2];
            if (baseCol + 3 < N) Y[(baseRow + 3) * N + baseCol + 3] = c33 + Bias[baseCol + 3];
        }
        // one loop, one copy of the activation's code: at each store it stood in the shader 16 times (a browser's pipeline build pays for every copy)
        if (activation != 0)
            for (int i = 0; i < 16; i++)
            {
                int row = baseRow + (i >> 2), col = baseCol + (i & 3);
                if (row < M && col < N) Y[row * N + col] = FusedActivateSum(Y[row * N + col], activation);
            }
    }

    // Register-blocked fused linear with a NATIVE low-p weight W. Identical to FusedRegBlockedLinearActivation
    // except W is read as T and decoded to float ONCE as it enters the (float) shared tile — the one line that
    // differs — so the decode is amortized over the 4× register reuse and the hot math is byte-identical.
    private static void FusedRegBlockedLowPActivation<T>(
        ArrayView1D<float, Stride1D.Dense> X,
        ArrayView1D<T, Stride1D.Dense> W,
        ArrayView1D<float, Stride1D.Dense> Bias,
        ArrayView1D<float, Stride1D.Dense> Y,
        int M, int K, int N, int numTilesN, int activation)
        where T : unmanaged, INumber<T>
    {
        const int BLOCK = 16;
        const int REG = 4;
        const int TILE = BLOCK * REG; // 64
        var aTile = SharedMemory.Allocate<float>(TILE * BLOCK);
        var bTile = SharedMemory.Allocate<float>(BLOCK * TILE);

        int tileIdx = Grid.IdxX;
        int tileRow = tileIdx / numTilesN;
        int tileCol = tileIdx % numTilesN;
        int localIdx = Group.IdxX;
        int threadRow = localIdx / BLOCK;
        int threadCol = localIdx % BLOCK;

        float c00 = 0, c01 = 0, c02 = 0, c03 = 0;
        float c10 = 0, c11 = 0, c12 = 0, c13 = 0;
        float c20 = 0, c21 = 0, c22 = 0, c23 = 0;
        float c30 = 0, c31 = 0, c32 = 0, c33 = 0;

        int numKTiles = (K + BLOCK - 1) / BLOCK;
        for (int t = 0; t < numKTiles; t++)
        {
            for (int r = 0; r < REG; r++)
            {
                int aRow = tileRow * TILE + threadRow * REG + r;
                int aCol = t * BLOCK + threadCol;
                int sIdx = (threadRow * REG + r) * BLOCK + threadCol;
                aTile[sIdx] = (aRow < M && aCol < K) ? X[aRow * K + aCol] : 0f;
            }
            for (int r = 0; r < REG; r++)
            {
                int bRow = t * BLOCK + threadRow;
                int bCol = tileCol * TILE + threadCol * REG + r;
                int sIdx = threadRow * TILE + threadCol * REG + r;
                bTile[sIdx] = (bRow < K && bCol < N) ? PrecisionConvert.ConvertToSingle(W[bRow * N + bCol]) : 0f;
            }
            Group.Barrier();

            for (int k = 0; k < BLOCK; k++)
            {
                float a0 = aTile[(threadRow * REG + 0) * BLOCK + k];
                float a1 = aTile[(threadRow * REG + 1) * BLOCK + k];
                float a2 = aTile[(threadRow * REG + 2) * BLOCK + k];
                float a3 = aTile[(threadRow * REG + 3) * BLOCK + k];
                float b0 = bTile[k * TILE + threadCol * REG + 0];
                float b1 = bTile[k * TILE + threadCol * REG + 1];
                float b2 = bTile[k * TILE + threadCol * REG + 2];
                float b3 = bTile[k * TILE + threadCol * REG + 3];
                c00 = float.MultiplyAddEstimate(a0, b0, c00); c01 = float.MultiplyAddEstimate(a0, b1, c01); c02 = float.MultiplyAddEstimate(a0, b2, c02); c03 = float.MultiplyAddEstimate(a0, b3, c03);
                c10 = float.MultiplyAddEstimate(a1, b0, c10); c11 = float.MultiplyAddEstimate(a1, b1, c11); c12 = float.MultiplyAddEstimate(a1, b2, c12); c13 = float.MultiplyAddEstimate(a1, b3, c13);
                c20 = float.MultiplyAddEstimate(a2, b0, c20); c21 = float.MultiplyAddEstimate(a2, b1, c21); c22 = float.MultiplyAddEstimate(a2, b2, c22); c23 = float.MultiplyAddEstimate(a2, b3, c23);
                c30 = float.MultiplyAddEstimate(a3, b0, c30); c31 = float.MultiplyAddEstimate(a3, b1, c31); c32 = float.MultiplyAddEstimate(a3, b2, c32); c33 = float.MultiplyAddEstimate(a3, b3, c33);
            }
            Group.Barrier();
        }

        int baseRow = tileRow * TILE + threadRow * REG;
        int baseCol = tileCol * TILE + threadCol * REG;
        if (baseRow + 0 < M)
        {
            if (baseCol + 0 < N) Y[(baseRow + 0) * N + baseCol + 0] = c00 + Bias[baseCol + 0];
            if (baseCol + 1 < N) Y[(baseRow + 0) * N + baseCol + 1] = c01 + Bias[baseCol + 1];
            if (baseCol + 2 < N) Y[(baseRow + 0) * N + baseCol + 2] = c02 + Bias[baseCol + 2];
            if (baseCol + 3 < N) Y[(baseRow + 0) * N + baseCol + 3] = c03 + Bias[baseCol + 3];
        }
        if (baseRow + 1 < M)
        {
            if (baseCol + 0 < N) Y[(baseRow + 1) * N + baseCol + 0] = c10 + Bias[baseCol + 0];
            if (baseCol + 1 < N) Y[(baseRow + 1) * N + baseCol + 1] = c11 + Bias[baseCol + 1];
            if (baseCol + 2 < N) Y[(baseRow + 1) * N + baseCol + 2] = c12 + Bias[baseCol + 2];
            if (baseCol + 3 < N) Y[(baseRow + 1) * N + baseCol + 3] = c13 + Bias[baseCol + 3];
        }
        if (baseRow + 2 < M)
        {
            if (baseCol + 0 < N) Y[(baseRow + 2) * N + baseCol + 0] = c20 + Bias[baseCol + 0];
            if (baseCol + 1 < N) Y[(baseRow + 2) * N + baseCol + 1] = c21 + Bias[baseCol + 1];
            if (baseCol + 2 < N) Y[(baseRow + 2) * N + baseCol + 2] = c22 + Bias[baseCol + 2];
            if (baseCol + 3 < N) Y[(baseRow + 2) * N + baseCol + 3] = c23 + Bias[baseCol + 3];
        }
        if (baseRow + 3 < M)
        {
            if (baseCol + 0 < N) Y[(baseRow + 3) * N + baseCol + 0] = c30 + Bias[baseCol + 0];
            if (baseCol + 1 < N) Y[(baseRow + 3) * N + baseCol + 1] = c31 + Bias[baseCol + 1];
            if (baseCol + 2 < N) Y[(baseRow + 3) * N + baseCol + 2] = c32 + Bias[baseCol + 2];
            if (baseCol + 3 < N) Y[(baseRow + 3) * N + baseCol + 3] = c33 + Bias[baseCol + 3];
        }
        // one loop, one copy of the activation's code: at each store it stood in the shader 16 times (a browser's pipeline build pays for every copy)
        if (activation != 0)
            for (int i = 0; i < 16; i++)
            {
                int row = baseRow + (i >> 2), col = baseCol + (i & 3);
                if (row < M && col < N) Y[row * N + col] = FusedActivateSum(Y[row * N + col], activation);
            }
    }
}

/// <summary>
/// Fused Scaled MatMul: Output = MatMul(A, B^T) * scale
/// Used in attention: scores = (Q * K^T) / sqrt(d_k)
/// Fuses the transpose, MatMul, and scaling into one kernel dispatch.
/// Eliminates 2 dispatches (transpose + scale) from the attention hot path.
/// </summary>
public class FusedScaledMatMulKernel
{
    private readonly Accelerator _accelerator;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, int, int, int, float>? _kernel;

    public FusedScaledMatMulKernel(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>
    /// Compute output[i,j] = sum_k(A[i,k] * B[j,k]) * scale
    /// Note: B is accessed as transposed (B[j,k] not B[k,j]).
    /// A: [M, K], B: [N, K] (stored row-major, accessed as B^T), Output: [M, N]
    /// </summary>
    public void Forward(
        ArrayView1D<float, Stride1D.Dense> A,
        ArrayView1D<float, Stride1D.Dense> B,
        ArrayView1D<float, Stride1D.Dense> output,
        int M, int K, int N, float scale)
    {
        _kernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, int, int, int, float>(ScaledMatMulTransBImpl);
        _kernel(M * N, A, B, output, M, K, N, scale);
    }

    private static void ScaledMatMulTransBImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> A,
        ArrayView1D<float, Stride1D.Dense> B,
        ArrayView1D<float, Stride1D.Dense> output,
        int M, int K, int N, float scale)
    {
        int row = idx / N;
        int col = idx % N;

        float sum = 0f;
        for (int k = 0; k < K; k++)
            sum = float.MultiplyAddEstimate(A[row * K + k], B[col * K + k], sum); // B transposed: B[col, k]

        output[idx] = sum * scale;
    }
}

/// <summary>
/// Activation function for fused linear layers.
/// </summary>
public enum FusedActivation
{
    None,
    ReLU,
    GELU,
    SiLU,
    Sigmoid,
    Tanh,
}
