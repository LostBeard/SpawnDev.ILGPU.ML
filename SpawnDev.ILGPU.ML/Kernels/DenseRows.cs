using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// One row times a dense fp32 matrix [K, N] whose rows are the inputs (a MatMul's right side): output[n] = sum over k of x[k] * w[k, n]. The kernel before has one thread an output, which adds up all K values one after another: a matrix of
/// few outputs keeps a few hundred threads busy and the rest of the card waits. MEASURED (Lore, 2026-12-29, RTX 2060, Gemma 4 E4B, 2560 -> 256 and 256 -> 2560, 84 of them a token): 113 to 172 us each, 15 to 23 GB/s.
/// Here a thread takes four outputs with one 16-byte load a row of w, and the K rows are shared out among up to 32 threads (64 on CUDA) whose sums are added at the end.
/// </summary>
internal sealed partial class DenseRows(Accelerator accelerator)
{
    /// <summary>A/B: null = on CUDA, OpenCL and WebGPU (there Gemma 4 E4B's 42 projections down to 256 values took 181 us each on an RTX 4070, a quarter of a token: Data, 2026-12-29). Env GGUF_DENSE_ROWS=1 / 0.</summary>
    internal static bool? Enabled = Environment.GetEnvironmentVariable("GGUF_DENSE_ROWS") switch { "1" => true, "0" => false, _ => null };
    private const int Threads = 128, Wanted = 16384;                                      // a group; threads that keep a card busy
    /// <summary>The most threads that share an output, a power of two up to 128; null: <see cref="MostOf"/>. Env GGUF_DENSE_PARTS, for measurements.</summary>
    internal static int? MostParts = int.TryParse(Environment.GetEnvironmentVariable("GGUF_DENSE_PARTS"), out int most) ? most : null;
    /// <summary>64 on CUDA: 2560 -> 256 keeps 4,096 threads busy then. MEASURED (RTX 2060, E4B's recorded step, 42 of them): 8 threads 35.2 us each, 16 19.6, 32 12.2, 64 9.2, 128 10.2. 64 on WebGPU too, MEASURED in Chrome (RTX 4070, Data, 2026-12-30) with 32 / 64 / 128: 15.6 / 10.2 / 12.0 us. Elsewhere 32 (more NOT MEASURED).</summary>
    internal static int MostOf(AcceleratorType type) => MostParts ?? (type is AcceleratorType.Cuda or AcceleratorType.WebGPU ? 64 : 32);
    private int Parts(int K, int N) => PartsOf(K, N, MostOf(accelerator.AcceleratorType));
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _kernel;

    /// <summary>How many threads share the K rows for the same outputs: a power of two, so that about <see cref="Wanted"/> threads run and each has 8 rows or more.</summary>
    internal static int PartsOf(int K, int N, int most) { int parts = 1; while (parts < most && (long)N / 4 * parts < Wanted && K / (2 * parts) >= 8) parts *= 2; return parts; }

    /// <summary>output [M, N] = x [M, K] times w [K, N], each row with the bits it has alone; 2 to 8 rows read the matrix once for all of them. False, and nothing launched, where the kernel does not serve.</summary>
    internal bool TryRun(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N)
    {
        bool on = Enabled ?? accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU;
        if (!on || accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm || accelerator.MaxGroupSize.X < Threads || (long)K * N > int.MaxValue) return false;
        if (N <= Few)
        {
            _few ??= accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(FewKernel);
            for (int m = 0; m < M; m++) _few(new KernelConfig(N, Threads), x.SubView((long)m * K, K), w.SubView(0, (long)K * N), output.SubView((long)m * N, N), K, N);
            return true;
        }
        if (N % 4 != 0 || (((IContiguousArrayView)w.BaseView).IndexInBytes & 15) != 0) return false;
        _kernel ??= accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(Kernel<Vec4LoadMatMul.F4, Quads32>);
        int parts = Parts(K, N), quads = Threads / parts; var w4 = w.SubView(0, (long)K * N).BaseView.Cast<Vec4LoadMatMul.F4>();
        if (M is > 1 and <= Most)
        {
            _several ??= accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(SeveralKernel<Vec4LoadMatMul.F4, Quads32>);
            _several(new KernelConfig((N / 4 + quads - 1) / quads, Threads), x.SubView(0, (long)M * K), w4, output.SubView(0, (long)M * N), M, K, N / 4, parts, quads); return true;
        }
        for (int m = 0; m < M; m++) _kernel(new KernelConfig((N / 4 + quads - 1) / quads, Threads), x.SubView((long)m * K, K), w4, output.SubView((long)m * N, N), K, N / 4, parts, quads);
        return true;
    }

    /// <summary>
    /// <see cref="TryRun(ArrayView1D{float, Stride1D.Dense}, ArrayView1D{float, Stride1D.Dense}, ArrayView1D{float, Stride1D.Dense}, int, int, int)"/> for an fp16 matrix, which is half as much to read: the same sums in the same order, so the bits of
    /// the fp32 matrix with these values (on WebGPU to a rounding). Up to 15 rows, eight at a time: the tensor cores begin at 16.
    /// </summary>
    internal bool TryRun(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<global::ILGPU.Half, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N)
    {
        if (!Takes16(w, K, N)) return false;
        if (accelerator.AcceleratorType == AcceleratorType.WebGPU) Run(x, w.SubView(0, (long)K * N).BaseView.Cast<Words2>(), output, M, K, N, _half2); else Run(x, w.SubView(0, (long)K * N).BaseView.Cast<ulong>(), output, M, K, N, _half);
        return true;
    }

    /// <summary>The same for a bf16 matrix (Gemma 4 E4B's 2560 -> 10752 in Unsloth's files: 0.94 ms a token in Chrome with a thread for each output, RTX 4070).</summary>
    internal bool TryRun(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<BFloat16, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N)
    {
        if (!Takes16(w, K, N)) return false;
        if (accelerator.AcceleratorType == AcceleratorType.WebGPU) Run(x, w.SubView(0, (long)K * N).BaseView.Cast<Words2>(), output, M, K, N, _brain2); else Run(x, w.SubView(0, (long)K * N).BaseView.Cast<ulong>(), output, M, K, N, _brain);
        return true;
    }

    private bool Takes16<T>(ArrayView1D<T, Stride1D.Dense> w, int K, int N) where T : unmanaged
        => Enabled != false && accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU && accelerator.MaxGroupSize.X >= Threads && (long)K * N <= int.MaxValue && N >= 8 && N % 4 == 0 && (((IContiguousArrayView)w.BaseView).IndexInBytes & 7) == 0;

    private void Run<TW, TRead>(ArrayView1D<float, Stride1D.Dense> x, ArrayView<TW> w4, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, Loaded<TW, TRead> kernels) where TW : unmanaged where TRead : unmanaged, IQuads<TW>
    {
        int parts = Parts(K, N), quads = Threads / parts; var groups = new KernelConfig((N / 4 + quads - 1) / quads, Threads);
        for (int m = 0; m < M; m += Most)
        {
            int rows = Math.Min(Most, M - m); var from = x.SubView((long)m * K, (long)rows * K); var to = output.SubView((long)m * N, (long)rows * N);
            if (rows == 1) (kernels.One ??= accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView<TW>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(Kernel<TW, TRead>))(groups, from, w4, to, K, N / 4, parts, quads);
            else (kernels.Several ??= accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView<TW>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(SeveralKernel<TW, TRead>))(groups, from, w4, to, rows, K, N / 4, parts, quads);
        }
    }
    private sealed class Loaded<TW, TRead> where TW : unmanaged where TRead : unmanaged, IQuads<TW>
    {
        public Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView<TW>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? One;
        public Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView<TW>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>? Several;
    }
    private readonly Loaded<ulong, Quads16> _half = new(); private readonly Loaded<Words2, Quads16Words> _half2 = new(); private readonly Loaded<ulong, QuadsBrain> _brain = new(); private readonly Loaded<Words2, QuadsBrainWords> _brain2 = new();

    /// <summary>The most rows of a product with an fp16 matrix that come here.</summary>
    internal const int MostRows16 = 15;

    // four neighbouring values of a row of the matrix, in one load
    private interface IQuads<TW> where TW : unmanaged { Vec4LoadMatMul.F4 At(ArrayView<TW> w, int i); }
    private struct Quads32 : IQuads<Vec4LoadMatMul.F4> { public Vec4LoadMatMul.F4 At(ArrayView<Vec4LoadMatMul.F4> w, int i) => w.AsAligned16()[i]; }
    private struct Quads16 : IQuads<ulong>
    {
        public Vec4LoadMatMul.F4 At(ArrayView<ulong> w, int i)
        {
            ulong u = w[i]; int low = (int)(uint)u, high = (int)(uint)(u >> 32);
            return new Vec4LoadMatMul.F4 { A = InterleavedRows.Scale(low & 0xffff), B = InterleavedRows.Scale((low >> 16) & 0xffff), C = InterleavedRows.Scale(high & 0xffff), D = InterleavedRows.Scale((high >> 16) & 0xffff) };
        }
    }

    /// <summary>Eight bytes for WGSL, which has no integers of 64 bits. The values by <see cref="FusedDequantMatMul.HalfBits"/>: <see cref="InterleavedRows.Scale"/> goes through subnormal fp32 numbers, which are zero there.</summary>
    internal struct Words2 { public int Low, High; }
    private struct Quads16Words : IQuads<Words2>
    {
        public Vec4LoadMatMul.F4 At(ArrayView<Words2> w, int i)
        {
            var u = w[i];
            return new Vec4LoadMatMul.F4 { A = FusedDequantMatMul.HalfBits(u.Low & 0xffff), B = FusedDequantMatMul.HalfBits((u.Low >> 16) & 0xffff), C = FusedDequantMatMul.HalfBits(u.High & 0xffff), D = FusedDequantMatMul.HalfBits((u.High >> 16) & 0xffff) };
        }
    }

    // bf16: the upper half of an fp32 number
    private static Vec4LoadMatMul.F4 Brain(int low, int high) => new() { A = Interop.IntAsFloat((uint)low << 16), B = Interop.IntAsFloat((uint)low & 0xffff0000u), C = Interop.IntAsFloat((uint)high << 16), D = Interop.IntAsFloat((uint)high & 0xffff0000u) };
    private struct QuadsBrain : IQuads<ulong> { public Vec4LoadMatMul.F4 At(ArrayView<ulong> w, int i) { ulong u = w[i]; return Brain((int)(uint)u, (int)(uint)(u >> 32)); } }
    private struct QuadsBrainWords : IQuads<Words2> { public Vec4LoadMatMul.F4 At(ArrayView<Words2> w, int i) { var u = w[i]; return Brain(u.Low, u.High); } }

    // at most this many outputs: a group for each. Qwen4 has a gate of 2,048 values for ONE output in each of its 40 blocks (87 us each on one thread, Lore, 2026-12-29)
    private const int Few = 8;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _few;
    private static void FewKernel(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int K, int N)
    {
        var sums = SharedMemory.Allocate<float>(Threads);
        int tid = Group.IdxX, n = Grid.IdxX; float s = 0f;
        for (int k = tid; k < K; k += Threads) s += x[k] * w[k * N + n];
        sums[tid] = s;
        Group.Barrier();
        if (tid < 16) { float t = 0f; for (int p = tid; p < Threads; p += 16) t += sums[p]; s = t; }
        Group.Barrier();
        if (tid < 16) sums[tid] = s;
        Group.Barrier();
        if (tid == 0) { float t = 0f; for (int p = 0; p < 16; p++) t += sums[p]; output[n] = t; }
    }

    private const int Most = 8;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>? _several;
    // four outputs of eight rows: Kernel's sums, in its order
    private struct Sums { public Vec4LoadMatMul.F4 R0, R1, R2, R3, R4, R5, R6, R7; }
    private static void Add(ref Vec4LoadMatMul.F4 s, float v, Vec4LoadMatMul.F4 u) { s.A += v * u.A; s.B += v * u.B; s.C += v * u.C; s.D += v * u.D; }
    private static void AddRow(ref Sums s, ArrayView1D<float, Stride1D.Dense> x, int M, int K, int k, Vec4LoadMatMul.F4 u)
    {
        // rows that are not there repeat the first one, and nobody reads their sums
        Add(ref s.R0, x[k], u); Add(ref s.R1, x[K + k], u); Add(ref s.R2, x[(M > 2 ? 2 * K : 0) + k], u); Add(ref s.R3, x[(M > 3 ? 3 * K : 0) + k], u);
        Add(ref s.R4, x[(M > 4 ? 4 * K : 0) + k], u); Add(ref s.R5, x[(M > 5 ? 5 * K : 0) + k], u); Add(ref s.R6, x[(M > 6 ? 6 * K : 0) + k], u); Add(ref s.R7, x[(M > 7 ? 7 * K : 0) + k], u);
    }
    private static void SeveralKernel<TW, TRead>(ArrayView1D<float, Stride1D.Dense> x, ArrayView<TW> w, ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N4, int parts, int quads) where TW : unmanaged where TRead : unmanaged, IQuads<TW>
    {
        var sums = SharedMemory.Allocate<float>(Threads * 4);
        int tid = Group.IdxX, part = tid / quads, q = Grid.IdxX * quads + tid - part * quads; var s = new Sums();
        if (q < N4)
        {
            int k = part;
            for (; k + 3 * parts < K; k += 4 * parts)
            {
                var u0 = default(TRead).At(w, k * N4 + q); var u1 = default(TRead).At(w, (k + parts) * N4 + q); var u2 = default(TRead).At(w, (k + 2 * parts) * N4 + q); var u3 = default(TRead).At(w, (k + 3 * parts) * N4 + q);
                AddRow(ref s, x, M, K, k, u0); AddRow(ref s, x, M, K, k + parts, u1); AddRow(ref s, x, M, K, k + 2 * parts, u2); AddRow(ref s, x, M, K, k + 3 * parts, u3);
            }
            for (; k < K; k += parts) AddRow(ref s, x, M, K, k, default(TRead).At(w, k * N4 + q));
        }
        for (int m = 0; m < M; m++)
        {
            var r = m == 0 ? s.R0 : m == 1 ? s.R1 : m == 2 ? s.R2 : m == 3 ? s.R3 : m == 4 ? s.R4 : m == 5 ? s.R5 : m == 6 ? s.R6 : s.R7;
            sums[4 * tid] = r.A; sums[4 * tid + 1] = r.B; sums[4 * tid + 2] = r.C; sums[4 * tid + 3] = r.D;
            Group.Barrier();
            for (int i = tid; i < 4 * quads; i += Threads)
            {
                int n = Grid.IdxX * quads * 4 + i;
                if (n < 4 * N4) { float o = 0f; for (int p = 0; p < parts; p++) o += sums[4 * p * quads + i]; output[m * 4 * N4 + n] = o; }
            }
            Group.Barrier();
        }
    }

    // a thread's share of four outputs: the rows part, part + parts, ...
    private static Vec4LoadMatMul.F4 SumOf<TW, TRead>(ArrayView1D<float, Stride1D.Dense> x, ArrayView<TW> w, int K, int N4, int part, int parts, int q) where TW : unmanaged where TRead : unmanaged, IQuads<TW>
    {
        float a = 0f, b = 0f, c = 0f, d = 0f;
        // Four rows asked for at once, then added in their order: the same bits as one by one, with a quarter of the waits. 2560 -> 256 keeps 2,048 threads busy, and 80 waits one after another were its 29 us on an RTX 4070 (calculated; NOT MEASURED yet)
        int k = part;
        for (; k + 3 * parts < K; k += 4 * parts)
        {
            float v0 = x[k], v1 = x[k + parts], v2 = x[k + 2 * parts], v3 = x[k + 3 * parts];
            var u0 = default(TRead).At(w, k * N4 + q); var u1 = default(TRead).At(w, (k + parts) * N4 + q); var u2 = default(TRead).At(w, (k + 2 * parts) * N4 + q); var u3 = default(TRead).At(w, (k + 3 * parts) * N4 + q);
            a += v0 * u0.A; b += v0 * u0.B; c += v0 * u0.C; d += v0 * u0.D;
            a += v1 * u1.A; b += v1 * u1.B; c += v1 * u1.C; d += v1 * u1.D;
            a += v2 * u2.A; b += v2 * u2.B; c += v2 * u2.C; d += v2 * u2.D;
            a += v3 * u3.A; b += v3 * u3.B; c += v3 * u3.C; d += v3 * u3.D;
        }
        for (; k < K; k += parts)
        {
            float v = x[k]; var u = default(TRead).At(w, k * N4 + q);
            a += v * u.A; b += v * u.B; c += v * u.C; d += v * u.D;
        }
        return new Vec4LoadMatMul.F4 { A = a, B = b, C = c, D = d };
    }

    private static void Kernel<TW, TRead>(ArrayView1D<float, Stride1D.Dense> x, ArrayView<TW> w, ArrayView1D<float, Stride1D.Dense> output, int K, int N4, int parts, int quads) where TW : unmanaged where TRead : unmanaged, IQuads<TW>
    {
        var sums = SharedMemory.Allocate<float>(Threads * 4);
        int tid = Group.IdxX, part = tid / quads, q = Grid.IdxX * quads + tid - part * quads;       // threads side by side read neighbouring outputs of the same row
        var s = new Vec4LoadMatMul.F4();
        if (q < N4) s = SumOf<TW, TRead>(x, w, K, N4, part, parts, q);
        sums[4 * tid] = s.A; sums[4 * tid + 1] = s.B; sums[4 * tid + 2] = s.C; sums[4 * tid + 3] = s.D;
        Group.Barrier();
        // a group has 4 x quads outputs: more than it has threads when fewer than four of them share a sum
        for (int i = tid; i < 4 * quads; i += Threads)
        {
            int n = Grid.IdxX * quads * 4 + i;
            if (n >= 4 * N4) break;
            float o = 0f;
            for (int p = 0; p < parts; p++) o += sums[4 * p * quads + i];
            output[n] = o;
        }
    }
}
