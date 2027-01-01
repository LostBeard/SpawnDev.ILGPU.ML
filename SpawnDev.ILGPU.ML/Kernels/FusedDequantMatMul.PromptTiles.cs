using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using F4 = SpawnDev.ILGPU.ML.Kernels.Vec4LoadMatMul.F4;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;
using IV = ArrayView1D<int, Stride1D.Dense>;

public sealed partial class FusedDequantMatMul
{
    /// <summary>
    /// A prompt's rows without tensor cores (WebGPU above all): how many rows a thread sums, 4 or 8, each times 8 outputs; 0 = the tiled kernel before it. null = by the number of rows on WebGPU and OpenCL (<see cref="PromptTileRows"/>), 0 elsewhere. Env GGUF_PROMPT_TILES=0 / 4 / 8.
    /// The kernel before it (TiledGemmImpl) does 16 multiply-adds for 8 values read from shared memory, decodes one weight at a time and asks for each which type it is. Here it is 32 for 12 or 64 for 16, four values a load,
    /// four weights a decode, and the type is known when the kernel is made. The same sums in the same order: the same bits. MEASURED before it (Data, 2026-12-29, Chrome, RTX 4070): Qwen3 4B reads 400 to 444 tokens a second, a tenth of what the card can multiply.
    /// MEASURED (RTX 4070, matrices of 25 M weights and Q8_0's of 12.6 M): 256 and 512 rows, WebGPU 1.45 to 2.6 times as fast as the kernel before (Q4_K 2.4 to 2.6), OpenCL 1.7 to 2.6; 64 rows 1.1 to 1.2 and 0.9 to 1.6, Q6_K on OpenCL 0.8: that one stays.
    /// </summary>
    public static int? PromptTiles = Environment.GetEnvironmentVariable("GGUF_PROMPT_TILES") switch { "0" => 0, "4" => 4, "8" => 8, _ => null };
    // up to 64 rows fill one tile of the narrower kernel and half of one of the wider; from 65 on the wider takes no more tiles
    internal static int PromptTileRows(int M) => M <= 64 ? 4 : 8;
    private const int PtK = 16, PtN = 128;
    private readonly Dictionary<(GGMLType, int Rows), Action<KernelConfig, ArrayView<F4>, IV, IV, FV, int, int, int>> _promptTiles = new();

    private bool TryPromptTiles(FV input, IV weights, FV output, int M, int K, int N, GGMLType type)
    {
        if (TryPromptDots(input, weights, output, M, K, N, type)) return true;
        int rows = PromptTiles ?? (_accelerator.AcceleratorType == AcceleratorType.WebGPU || _accelerator.AcceleratorType == AcceleratorType.OpenCL && (M > 64 || type != GGMLType.Q6_K) ? PromptTileRows(M) : 0);
        if (rows == 0 || M <= 32 || K % 16 != 0 || !EnableTiledGemm || ForceTiledGemm || ForceGenericRows || _accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm || _accelerator.MaxGroupSize.X < 256 || (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) != 0) return false;
        if (!_promptTiles.TryGetValue((type, rows), out var kernel))
        {
            if (TilesOf(type) is not { } of) return false;
            _promptTiles[(type, rows)] = kernel = _accelerator.LoadStreamKernel(rows == 4 ? of.By4 : of.By8);
        }
        kernel(new KernelConfig((M + 16 * rows - 1) / (16 * rows) * ((N + PtN - 1) / PtN), 256), input.SubView(0, (long)M * K).BaseView.Cast<F4>(), weights, HasParts(type) ? IQTable(type) : IQTable(GGMLType.IQ4_XS), output, M, K, N);
        LastGemmKernel = $"tiles-{rows}x8"; return true;
    }

    /// <summary>These kernels for one weight type, as methods.</summary>
    private sealed record QuadTiles(Action<ArrayView<F4>, IV, IV, FV, int, int, int> By4, Action<ArrayView<F4>, IV, IV, FV, int, int, int> By8, Action<ArrayView<F4>, IV, IV, FV, IV, int, int, int, int> Experts)
    {
        public static QuadTiles Of<T>() where T : struct, IQuads => new(PromptTiles4Impl<T>, PromptTiles8Impl<T>, ExpertTiles4Impl<T>);
    }
    private static QuadTiles? TilesOf(GGMLType type) => type switch { GGMLType.Q4_K => QuadTiles.Of<Q4KQuads>(), GGMLType.Q5_K => QuadTiles.Of<Q5KQuads>(), GGMLType.Q6_K => QuadTiles.Of<Q6KQuads>(),
        GGMLType.Q8_0G => QuadTiles.Of<Q8GQuads>(), GGMLType.F16 => QuadTiles.Of<F16Quads>(), GGMLType.BF16 => QuadTiles.Of<BF16Quads>(), _ => HasParts(type) ? MethodsOf(type).Tiles : null };

    private readonly Dictionary<GGMLType, Action<KernelConfig, ArrayView<F4>, IV, IV, FV, IV, int, int, int, int>> _expertTiles = new();
    /// <summary>A prompt's experts (<see cref="ForwardExpertRows"/>) without tensor cores: the tile of 64 rows as before, and 128 outputs in place of 64. False, and nothing launched, where the kernels before it stay.</summary>
    private bool TryExpertTiles(FV input, IV weights, FV output, IV plan, int posAt, int tiles, int K, int N, GGMLType type)
    {
        bool on = PromptTiles is { } asked ? asked != 0 : _accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.OpenCL;
        if (!on || K % 16 != 0 || (((IContiguousArrayView)input.BaseView).IndexInBytes & 15) != 0) return false;
        if (!_expertTiles.TryGetValue(type, out var kernel)) { if (TilesOf(type) is not { } of) return false; _expertTiles[type] = kernel = _accelerator.LoadStreamKernel(of.Experts); }
        kernel(new KernelConfig(tiles * ((N + PtN - 1) / PtN), 256), input.SubView(0, input.Length & ~3L).BaseView.Cast<F4>(), weights, HasParts(type) ? IQTable(type) : IQTable(GGMLType.IQ4_XS), output, plan, posAt, tiles, K, N);
        LastGemmKernel = $"experts-tiles-{type}"; return true;
    }

    internal struct Q4KQuads : IQuads
    {
        public static int RowBytes(int K) => (K >> 8) * 144;
        public static F4 Quad(IV w, IV t, int row, int q) { DecodeQ4KRun4(w, row, 4 * q, out float a, out float b, out float c, out float d); return new() { A = a, B = b, C = c, D = d }; }
    }
    internal struct Q6KQuads : IQuads
    {
        public static int RowBytes(int K) => (K >> 8) * 210;
        public static F4 Quad(IV w, IV t, int row, int q) { DecodeQ6KRun4(w, row, 4 * q, out float a, out float b, out float c, out float d); return new() { A = a, B = b, C = c, D = d }; }
    }
    internal struct Q5KQuads : IQuads
    {
        public static int RowBytes(int K) => (K >> 8) * 176;
        public static F4 Quad(IV w, IV t, int row, int q) => new() { A = DecodeQ5KElement(w, row, 4 * q), B = DecodeQ5KElement(w, row, 4 * q + 1), C = DecodeQ5KElement(w, row, 4 * q + 2), D = DecodeQ5KElement(w, row, 4 * q + 3) };
    }

    // Q8_0 as the batch decoder keeps it (RepackQ8_0Grouped). Without this one Qwen3 0.6B read no faster in Chrome than before these kernels (Data, 2026-12-29).
    internal struct Q8GQuads : IQuads
    {
        public static int RowBytes(int K) => (K >> 8) * 272;
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int g = (row + (q >> 6) * 272) >> 2, part = (q >> 3) & 7, x = w[g + 4 + (q & 63)]; float d = HalfToFloatFinite((w[g + (part >> 1)] >> ((part & 1) << 4)) & 0xFFFF);
            return new() { A = ((x << 24) >> 24) * d, B = ((x << 16) >> 24) * d, C = ((x << 8) >> 24) * d, D = (x >> 24) * d };
        }
    }
    // the matrices such files keep in 16 bits
    internal struct F16Quads : IQuads
    {
        public static int RowBytes(int K) => K * 2;
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int at = (row >> 2) + 2 * q, x = w[at], y = w[at + 1];
            return new() { A = HalfBits(x & 0xFFFF), B = HalfBits((x >> 16) & 0xFFFF), C = HalfBits(y & 0xFFFF), D = HalfBits((y >> 16) & 0xFFFF) };
        }
    }
    internal struct BF16Quads : IQuads
    {
        public static int RowBytes(int K) => K * 2;
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int at = (row >> 2) + 2 * q, x = w[at], y = w[at + 1];
            return new() { A = Interop.IntAsFloat((uint)(x << 16)), B = Interop.IntAsFloat((uint)(x & Highest)), C = Interop.IntAsFloat((uint)(y << 16)), D = Interop.IntAsFloat((uint)(y & Highest)) };
        }
        private const int Highest = unchecked((int)0xFFFF0000);
    }

    private static F4 Mad(float x, F4 w, F4 sum) => new() { A = float.MultiplyAddEstimate(x, w.A, sum.A), B = float.MultiplyAddEstimate(x, w.B, sum.B), C = float.MultiplyAddEstimate(x, w.C, sum.C), D = float.MultiplyAddEstimate(x, w.D, sum.D) };
    // four lines of four k each -> four entries, one for each k, a line of the shared tile apart
    private static void Turned(ArrayView<F4> to, int at, int line, F4 a, F4 b, F4 c, F4 d)
    {
        to[at] = new F4 { A = a.A, B = b.A, C = c.A, D = d.A }; to[at + line] = new F4 { A = a.B, B = b.B, C = c.B, D = d.B };
        to[at + 2 * line] = new F4 { A = a.C, B = b.C, C = c.C, D = d.C }; to[at + 3 * line] = new F4 { A = a.D, B = b.D, C = c.D, D = d.D };
    }

    // 64 rows x 128 outputs a group, 12 KB of shared memory
    private static void PromptTiles4Impl<T>(ArrayView<F4> input, IV weights, IV t, FV output, int M, int K, int N) where T : struct, IQuads
    {
        int g = Grid.IdxX, tid = Group.IdxX, tilesN = (N + PtN - 1) / PtN, m0 = g / tilesN * 64, n0 = g % tilesN * PtN, rm = tid / 16, cn = tid % 16;
        var As = SharedMemory.Allocate<F4>(PtK * 16); var Ws = SharedMemory.Allocate<F4>(PtK * 32);          // [k][four rows], [k][four outputs]
        int rowB = T.RowBytes(K), K4 = K >> 2, s = tid < 64 ? tid : tid - 64, four = s >> 2, quad = s & 3, m = m0 + 4 * four, n = n0 + 4 * four;
        F4 c0a = default, c0b = default, c1a = default, c1b = default, c2a = default, c2b = default, c3a = default, c3b = default;
        for (int k0 = 0; k0 < K; k0 += PtK)
        {
            // a thread brings four rows x four k, and turns them so that a load of the sums takes four rows of one k
            if (tid < 64)
            {
                F4 a = default, b = default, c = default, d = default; int q = (k0 >> 2) + quad, at = 4 * quad * 16 + four;
                if (m < M) a = input.AsAligned16()[m * K4 + q]; if (m + 1 < M) b = input.AsAligned16()[(m + 1) * K4 + q]; if (m + 2 < M) c = input.AsAligned16()[(m + 2) * K4 + q]; if (m + 3 < M) d = input.AsAligned16()[(m + 3) * K4 + q];
                Turned(As, at, 16, a, b, c, d);
            }
            else if (s < 128)
            {
                F4 a = default, b = default, c = default, d = default; int q = (k0 >> 2) + quad, at = 4 * quad * 32 + four;
                if (n < N) a = T.Quad(weights, t, n * rowB, q); if (n + 1 < N) b = T.Quad(weights, t, (n + 1) * rowB, q); if (n + 2 < N) c = T.Quad(weights, t, (n + 2) * rowB, q); if (n + 3 < N) d = T.Quad(weights, t, (n + 3) * rowB, q);
                Turned(Ws, at, 32, a, b, c, d);
            }
            Group.Barrier();
            for (int kk = 0; kk < PtK; kk++)
            {
                F4 x = As[kk * 16 + rm], u = Ws[kk * 32 + 2 * cn], v = Ws[kk * 32 + 2 * cn + 1];
                c0a = Mad(x.A, u, c0a); c0b = Mad(x.A, v, c0b);
                c1a = Mad(x.B, u, c1a); c1b = Mad(x.B, v, c1b);
                c2a = Mad(x.C, u, c2a); c2b = Mad(x.C, v, c2b);
                c3a = Mad(x.D, u, c3a); c3b = Mad(x.D, v, c3b);
            }
            Group.Barrier();
        }
        StoreTile(output, M, N, m0 + 4 * rm + 0, n0 + 8 * cn, c0a.A, c0a.B, c0a.C, c0a.D); StoreTile(output, M, N, m0 + 4 * rm + 0, n0 + 8 * cn + 4, c0b.A, c0b.B, c0b.C, c0b.D);
        StoreTile(output, M, N, m0 + 4 * rm + 1, n0 + 8 * cn, c1a.A, c1a.B, c1a.C, c1a.D); StoreTile(output, M, N, m0 + 4 * rm + 1, n0 + 8 * cn + 4, c1b.A, c1b.B, c1b.C, c1b.D);
        StoreTile(output, M, N, m0 + 4 * rm + 2, n0 + 8 * cn, c2a.A, c2a.B, c2a.C, c2a.D); StoreTile(output, M, N, m0 + 4 * rm + 2, n0 + 8 * cn + 4, c2b.A, c2b.B, c2b.C, c2b.D);
        StoreTile(output, M, N, m0 + 4 * rm + 3, n0 + 8 * cn, c3a.A, c3a.B, c3a.C, c3a.D); StoreTile(output, M, N, m0 + 4 * rm + 3, n0 + 8 * cn + 4, c3b.A, c3b.B, c3b.C, c3b.D);
    }

    // the same with the tile's matrix and rows [m0, M) taken from a plan (ForwardExpertRows): the experts of a prompt
    private static void ExpertTiles4Impl<T>(ArrayView<F4> input, IV pool, IV t, FV output, IV plan, int posAt, int tiles, int K, int N) where T : struct, IQuads
    {
        int g = Grid.IdxX, tid = Group.IdxX, column = g / tiles, tile = g - column * tiles, n0 = column * PtN, m0 = plan[ExpertTileInts * tile + 3], M = m0 + plan[ExpertTileInts * tile + 4], rm = tid / 16, cn = tid % 16;
        var weights = MatrixAt<T>(pool, plan[ExpertTileInts * tile + posAt], K, N);
        var As = SharedMemory.Allocate<F4>(PtK * 16); var Ws = SharedMemory.Allocate<F4>(PtK * 32);          // [k][four rows], [k][four outputs]
        int rowB = T.RowBytes(K), K4 = K >> 2, s = tid < 64 ? tid : tid - 64, four = s >> 2, quad = s & 3, m = m0 + 4 * four, n = n0 + 4 * four;
        F4 c0a = default, c0b = default, c1a = default, c1b = default, c2a = default, c2b = default, c3a = default, c3b = default;
        for (int k0 = 0; k0 < K; k0 += PtK)
        {
            // a thread brings four rows x four k, and turns them so that a load of the sums takes four rows of one k
            if (tid < 64)
            {
                F4 a = default, b = default, c = default, d = default; int q = (k0 >> 2) + quad, at = 4 * quad * 16 + four;
                if (m < M) a = input.AsAligned16()[m * K4 + q]; if (m + 1 < M) b = input.AsAligned16()[(m + 1) * K4 + q]; if (m + 2 < M) c = input.AsAligned16()[(m + 2) * K4 + q]; if (m + 3 < M) d = input.AsAligned16()[(m + 3) * K4 + q];
                Turned(As, at, 16, a, b, c, d);
            }
            else if (s < 128)
            {
                F4 a = default, b = default, c = default, d = default; int q = (k0 >> 2) + quad, at = 4 * quad * 32 + four;
                if (n < N) a = T.Quad(weights, t, n * rowB, q); if (n + 1 < N) b = T.Quad(weights, t, (n + 1) * rowB, q); if (n + 2 < N) c = T.Quad(weights, t, (n + 2) * rowB, q); if (n + 3 < N) d = T.Quad(weights, t, (n + 3) * rowB, q);
                Turned(Ws, at, 32, a, b, c, d);
            }
            Group.Barrier();
            for (int kk = 0; kk < PtK; kk++)
            {
                F4 x = As[kk * 16 + rm], u = Ws[kk * 32 + 2 * cn], v = Ws[kk * 32 + 2 * cn + 1];
                c0a = Mad(x.A, u, c0a); c0b = Mad(x.A, v, c0b);
                c1a = Mad(x.B, u, c1a); c1b = Mad(x.B, v, c1b);
                c2a = Mad(x.C, u, c2a); c2b = Mad(x.C, v, c2b);
                c3a = Mad(x.D, u, c3a); c3b = Mad(x.D, v, c3b);
            }
            Group.Barrier();
        }
        StoreTile(output, M, N, m0 + 4 * rm + 0, n0 + 8 * cn, c0a.A, c0a.B, c0a.C, c0a.D); StoreTile(output, M, N, m0 + 4 * rm + 0, n0 + 8 * cn + 4, c0b.A, c0b.B, c0b.C, c0b.D);
        StoreTile(output, M, N, m0 + 4 * rm + 1, n0 + 8 * cn, c1a.A, c1a.B, c1a.C, c1a.D); StoreTile(output, M, N, m0 + 4 * rm + 1, n0 + 8 * cn + 4, c1b.A, c1b.B, c1b.C, c1b.D);
        StoreTile(output, M, N, m0 + 4 * rm + 2, n0 + 8 * cn, c2a.A, c2a.B, c2a.C, c2a.D); StoreTile(output, M, N, m0 + 4 * rm + 2, n0 + 8 * cn + 4, c2b.A, c2b.B, c2b.C, c2b.D);
        StoreTile(output, M, N, m0 + 4 * rm + 3, n0 + 8 * cn, c3a.A, c3a.B, c3a.C, c3a.D); StoreTile(output, M, N, m0 + 4 * rm + 3, n0 + 8 * cn + 4, c3b.A, c3b.B, c3b.C, c3b.D);
    }

    // 128 rows x 128 outputs a group, 16 KB of shared memory: all that WebGPU promises
    private static void PromptTiles8Impl<T>(ArrayView<F4> input, IV weights, IV t, FV output, int M, int K, int N) where T : struct, IQuads
    {
        int g = Grid.IdxX, tid = Group.IdxX, tilesN = (N + PtN - 1) / PtN, m0 = g / tilesN * 128, n0 = g % tilesN * PtN, rm = tid / 16, cn = tid % 16;
        var As = SharedMemory.Allocate<F4>(PtK * 32); var Ws = SharedMemory.Allocate<F4>(PtK * 32);          // [k][four rows], [k][four outputs]
        int rowB = T.RowBytes(K), K4 = K >> 2, s = tid < 128 ? tid : tid - 128, four = s >> 2, quad = s & 3, m = m0 + 4 * four, n = n0 + 4 * four;
        F4 c0a = default, c0b = default, c1a = default, c1b = default, c2a = default, c2b = default, c3a = default, c3b = default, c4a = default, c4b = default, c5a = default, c5b = default, c6a = default, c6b = default, c7a = default, c7b = default;
        for (int k0 = 0; k0 < K; k0 += PtK)
        {
            // a thread brings four rows x four k, and turns them so that a load of the sums takes four rows of one k
            if (tid < 128)
            {
                F4 a = default, b = default, c = default, d = default; int q = (k0 >> 2) + quad, at = 4 * quad * 32 + four;
                if (m < M) a = input.AsAligned16()[m * K4 + q]; if (m + 1 < M) b = input.AsAligned16()[(m + 1) * K4 + q]; if (m + 2 < M) c = input.AsAligned16()[(m + 2) * K4 + q]; if (m + 3 < M) d = input.AsAligned16()[(m + 3) * K4 + q];
                Turned(As, at, 32, a, b, c, d);
            }
            else if (s < 128)
            {
                F4 a = default, b = default, c = default, d = default; int q = (k0 >> 2) + quad, at = 4 * quad * 32 + four;
                if (n < N) a = T.Quad(weights, t, n * rowB, q); if (n + 1 < N) b = T.Quad(weights, t, (n + 1) * rowB, q); if (n + 2 < N) c = T.Quad(weights, t, (n + 2) * rowB, q); if (n + 3 < N) d = T.Quad(weights, t, (n + 3) * rowB, q);
                Turned(Ws, at, 32, a, b, c, d);
            }
            Group.Barrier();
            for (int kk = 0; kk < PtK; kk++)
            {
                F4 x = As[kk * 32 + 2 * rm], y = As[kk * 32 + 2 * rm + 1], u = Ws[kk * 32 + 2 * cn], v = Ws[kk * 32 + 2 * cn + 1];
                c0a = Mad(x.A, u, c0a); c0b = Mad(x.A, v, c0b);
                c1a = Mad(x.B, u, c1a); c1b = Mad(x.B, v, c1b);
                c2a = Mad(x.C, u, c2a); c2b = Mad(x.C, v, c2b);
                c3a = Mad(x.D, u, c3a); c3b = Mad(x.D, v, c3b);
                c4a = Mad(y.A, u, c4a); c4b = Mad(y.A, v, c4b);
                c5a = Mad(y.B, u, c5a); c5b = Mad(y.B, v, c5b);
                c6a = Mad(y.C, u, c6a); c6b = Mad(y.C, v, c6b);
                c7a = Mad(y.D, u, c7a); c7b = Mad(y.D, v, c7b);
            }
            Group.Barrier();
        }
        StoreTile(output, M, N, m0 + 8 * rm + 0, n0 + 8 * cn, c0a.A, c0a.B, c0a.C, c0a.D); StoreTile(output, M, N, m0 + 8 * rm + 0, n0 + 8 * cn + 4, c0b.A, c0b.B, c0b.C, c0b.D);
        StoreTile(output, M, N, m0 + 8 * rm + 1, n0 + 8 * cn, c1a.A, c1a.B, c1a.C, c1a.D); StoreTile(output, M, N, m0 + 8 * rm + 1, n0 + 8 * cn + 4, c1b.A, c1b.B, c1b.C, c1b.D);
        StoreTile(output, M, N, m0 + 8 * rm + 2, n0 + 8 * cn, c2a.A, c2a.B, c2a.C, c2a.D); StoreTile(output, M, N, m0 + 8 * rm + 2, n0 + 8 * cn + 4, c2b.A, c2b.B, c2b.C, c2b.D);
        StoreTile(output, M, N, m0 + 8 * rm + 3, n0 + 8 * cn, c3a.A, c3a.B, c3a.C, c3a.D); StoreTile(output, M, N, m0 + 8 * rm + 3, n0 + 8 * cn + 4, c3b.A, c3b.B, c3b.C, c3b.D);
        StoreTile(output, M, N, m0 + 8 * rm + 4, n0 + 8 * cn, c4a.A, c4a.B, c4a.C, c4a.D); StoreTile(output, M, N, m0 + 8 * rm + 4, n0 + 8 * cn + 4, c4b.A, c4b.B, c4b.C, c4b.D);
        StoreTile(output, M, N, m0 + 8 * rm + 5, n0 + 8 * cn, c5a.A, c5a.B, c5a.C, c5a.D); StoreTile(output, M, N, m0 + 8 * rm + 5, n0 + 8 * cn + 4, c5b.A, c5b.B, c5b.C, c5b.D);
        StoreTile(output, M, N, m0 + 8 * rm + 6, n0 + 8 * cn, c6a.A, c6a.B, c6a.C, c6a.D); StoreTile(output, M, N, m0 + 8 * rm + 6, n0 + 8 * cn + 4, c6b.A, c6b.B, c6b.C, c6b.D);
        StoreTile(output, M, N, m0 + 8 * rm + 7, n0 + 8 * cn, c7a.A, c7a.B, c7a.C, c7a.D); StoreTile(output, M, N, m0 + 8 * rm + 7, n0 + 8 * cn + 4, c7b.A, c7b.B, c7b.C, c7b.D);
    }
}
